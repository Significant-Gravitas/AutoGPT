import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import prisma.models
import pytest

from backend.api.features.experts import experts_db, scheduling
from backend.api.features.experts.errors import ExpertScheduleCleanupError
from backend.util.exceptions import ConflictError, NotFoundError


def _schedule(schedule_id: str, graph_id: str = "graph-1", **fields):
    values = {
        "id": schedule_id,
        "kind": "graph",
        "expert_id": "expert-1",
        "graph_id": graph_id,
        "name": schedule_id,
        "cron": "0 9 * * *",
        "next_run_time": "next fire time",
        "paused_by_expert_archive": False,
    }
    values.update(fields)
    return SimpleNamespace(**values)


class _Removal:
    """The database and scheduler around ``remove_workflow``, recording the
    order of what reaches them. Only the boundaries are fakes: the sweep, the
    unlink and the undo are the real code."""

    def __init__(self, mocker, *, schedule_id="install", graph_id="graph-1"):
        self.events: list[str] = []
        self.stopped_ids: list[str] = []
        self.receipts: dict[str, str] = {}
        self.unlinked = False
        self.row = SimpleNamespace(
            id="workflow-1",
            expertId="expert-1",
            scheduleId=schedule_id,
            LibraryAgent=(SimpleNamespace(agentGraphId=graph_id) if graph_id else None),
        )
        self.current_rows: list[list[dict]] = []
        self.unlink_error: Exception | None = None
        self.lock = MagicMock()
        self.lock.refresh = AsyncMock(return_value=True)
        self.lease = mocker.patch.object(experts_db, "workflow_trigger_lock")
        self.lease.return_value.__aenter__.return_value = self.lock
        self.lease.return_value.__aexit__.side_effect = self._released
        self.schedules = [
            _schedule("install"),
            _schedule("self-made", name="Daily wire transfer"),
            _schedule("other-graph", graph_id="graph-2"),
        ]
        self.scheduler = SimpleNamespace(
            get_execution_schedules=AsyncMock(side_effect=self._listing),
            pause_schedule=AsyncMock(side_effect=self._pause),
            resume_schedule=AsyncMock(side_effect=self._resume),
            delete_schedule=AsyncMock(side_effect=self._delete),
        )
        mocker.patch.object(
            scheduling, "get_scheduler_client", return_value=self.scheduler
        )
        mocker.patch.object(experts_db, "transaction", self._transaction)
        mocker.patch.object(
            prisma.models.Expert,
            "prisma",
            return_value=SimpleNamespace(find_first=AsyncMock(return_value=object())),
        )
        mocker.patch.object(
            prisma.models.ExpertWorkflow,
            "prisma",
            return_value=SimpleNamespace(find_first=AsyncMock(side_effect=self._row)),
        )

    async def _row(self, **kwargs):
        self.events.append("read")
        return self.row

    async def _released(self, *exc):
        self.events.append("lease released")

    async def _listing(self, **kwargs):
        assert kwargs["include_paused"] is True
        self.events.append("list")
        return self.schedules

    async def _pause(self, schedule_id, *, user_id, removal_id):
        self.events.append(f"pause {schedule_id}")
        schedule = next(s for s in self.schedules if s.id == schedule_id)
        running = bool(schedule.next_run_time)
        if running:
            self.receipts[schedule_id] = removal_id
            self.stopped_ids.append(schedule_id)
        schedule.next_run_time = ""
        schedule.paused_by_expert_archive = False
        return running

    async def _resume(self, schedule_id, *, user_id, undo_removal):
        if self.receipts.get(schedule_id) != undo_removal:
            return False
        self.events.append(f"resume {schedule_id}")
        return True

    async def _delete(self, schedule_id, *, user_id):
        self.events.append(f"delete {schedule_id}")

    @asynccontextmanager
    async def _transaction(self):
        self.events.append("begin")
        writes: list[str] = []

        async def query_raw(sql, *args, **kwargs):
            if "FOR UPDATE" in sql:
                writes.append("lock row")
                return self.current_rows.pop(0) if self.current_rows else [{"id": 1}]
            writes.append("disable webhooks")
            return [{"name": "Inbox webhook"}]

        async def execute_raw(sql, *args):
            writes.append("clear re-hire marks")
            return 1

        async def unlink(**kwargs):
            if self.unlink_error:
                raise self.unlink_error
            writes.append("unlink")

        try:
            yield SimpleNamespace(
                query_raw=query_raw,
                execute_raw=execute_raw,
                expertworkflow=SimpleNamespace(delete=unlink),
            )
        except BaseException:
            self.events.append("rollback")
            raise
        self.events.extend(writes)
        self.events.append("commit")
        self.unlinked = self.unlinked or "unlink" in writes

    async def remove(self):
        return await experts_db.remove_workflow("owner-1", "expert-1", "workflow-1")


@pytest.mark.asyncio
async def test_removal_pauses_then_unlinks_and_deletes_the_cadence_after_commit(
    mocker,
):
    removal = _Removal(mocker)

    stopped = await removal.remove()

    assert removal.events == [
        "read",
        # Waits for a create or resume already writing under a lapsed lease.
        "begin",
        "lock row",
        "commit",
        # No scheduler call runs inside a transaction.
        "pause install",
        "list",
        "pause self-made",
        "begin",
        "lock row",
        "disable webhooks",
        "clear re-hire marks",
        "unlink",
        "commit",
        "lease released",
        # Deleted only once the unlink has committed: a failed unlink cannot
        # leave an installed workflow without its cadence.
        "delete install",
    ]
    # The install-time schedule is deleted, not reported; another graph's
    # schedule is left alone.
    assert stopped == ["Inbox webhook", "Daily wire transfer"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        "unlink",
        "replaced",
        "lost-before-unlink",
        "pause",
        "slow",
        "cancel",
        "cancel-unlink",
        "reply-lost",
    ],
)
async def test_a_removal_that_does_not_commit_undoes_its_pauses(mocker, failure):
    removal = _Removal(mocker)
    expected: type[BaseException] = ConflictError
    if failure == "unlink":
        removal.unlink_error = RuntimeError("database went away")
        expected = RuntimeError
    elif failure == "replaced":
        # The installation changed between the sweep and the unlink.
        removal.current_rows = [[{"id": 1}], []]
    elif failure == "lost-before-unlink":
        removal.lock.refresh.side_effect = [True, True, True, False, False]
    elif failure == "cancel-unlink":
        original_lock = experts_db._lock_installation

        async def cancelled_lock(tx, row):
            if removal.stopped_ids:
                raise asyncio.CancelledError
            await original_lock(tx, row)

        mocker.patch.object(experts_db, "_lock_installation", cancelled_lock)
        expected = asyncio.CancelledError
    elif failure == "reply-lost":

        async def lost_reply(schedule_id, **kwargs):
            await removal._pause(schedule_id, **kwargs)
            raise TimeoutError

        removal.scheduler.pause_schedule.side_effect = lost_reply
        expected = ExpertScheduleCleanupError
    elif failure == "cancel":
        removal.scheduler.get_execution_schedules.side_effect = asyncio.CancelledError
        expected = asyncio.CancelledError
    elif failure == "pause":
        original = removal.scheduler.pause_schedule.side_effect

        async def fail_second(schedule_id, **kwargs):
            if schedule_id == "self-made":
                raise RuntimeError("scheduler down")
            return await original(schedule_id, **kwargs)

        removal.scheduler.pause_schedule.side_effect = fail_second
        expected = ExpertScheduleCleanupError
    else:
        mocker.patch.object(
            experts_db, "_REMOVAL_SWEEP_BUDGET", timedelta(seconds=0.05)
        )

        async def slow_listing(**kwargs):
            await asyncio.sleep(1)

        removal.scheduler.get_execution_schedules.side_effect = slow_listing
        expected = ExpertScheduleCleanupError

    with pytest.raises(expected):
        await removal.remove()

    assert not removal.unlinked
    removal.scheduler.delete_schedule.assert_not_awaited()
    if failure == "lost-before-unlink":
        # A successor could already have removed the workflow.
        removal.scheduler.resume_schedule.assert_not_awaited()
        assert "rollback" in removal.events
        return
    # Only the jobs this removal stopped run again.
    assert removal.stopped_ids == (
        ["install"]
        if failure in ("pause", "slow", "cancel", "reply-lost")
        else ["install", "self-made"]
    )
    assert [e for e in removal.events if e.startswith("resume")] == [
        f"resume {schedule_id}" for schedule_id in removal.stopped_ids
    ]
    assert removal.events[-1] == "lease released"


@pytest.mark.asyncio
async def test_removal_clears_the_rehire_mark_of_a_paused_schedule(mocker):
    """A re-hire running alongside must not restart a schedule of the removed
    workflow after the sweep: losing the mark keeps it paused."""
    removal = _Removal(mocker, schedule_id=None)
    removal.schedules = [
        _schedule("archived", next_run_time="", paused_by_expert_archive=True),
        _schedule("paused-by-owner", next_run_time=""),
    ]

    stopped = await removal.remove()

    assert removal.events.count("pause archived") == 1
    assert "pause paused-by-owner" not in removal.events
    assert not removal.scheduler.resume_schedule.await_count
    # It was not running, so it is not reported as stopped.
    assert stopped == ["Inbox webhook"]


@pytest.mark.asyncio
async def test_a_lost_lease_before_the_sweep_pauses_nothing(mocker):
    removal = _Removal(mocker)
    removal.lock.refresh.side_effect = [False]

    with pytest.raises(ConflictError):
        await removal.remove()

    removal.scheduler.pause_schedule.assert_not_awaited()
    assert not removal.unlinked


@pytest.mark.asyncio
async def test_the_cadence_of_a_workflow_without_its_library_entry_is_still_stopped(
    mocker,
):
    removal = _Removal(mocker, graph_id=None)

    assert await removal.remove() == []

    removal.scheduler.get_execution_schedules.assert_not_awaited()
    assert removal.events.index("pause install") < removal.events.index("unlink")
    assert removal.events[-1] == "delete install"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcomes",
    [
        [RuntimeError("unavailable"), RuntimeError("unavailable")],
        [RuntimeError("transient"), None],
        [NotFoundError("already deleted")],
    ],
)
async def test_a_failed_cadence_delete_after_the_unlink_still_reports_removal(
    mocker, outcomes
):
    """The workflow is gone by then and its cadence is already paused, so a
    delete that fails leaves a paused schedule, logged by id, not an error."""
    removal = _Removal(mocker)
    removal.scheduler.delete_schedule.side_effect = outcomes

    await removal.remove()

    assert removal.unlinked
    assert removal.scheduler.delete_schedule.await_count == len(outcomes)
    removal.scheduler.delete_schedule.assert_awaited_with("install", user_id="owner-1")


@pytest.mark.asyncio
async def test_a_nameless_schedule_is_reported_by_id_not_as_none(mocker):
    """A one-shot has neither name nor cron, and the caller joins this list
    into its message — appending None raised TypeError there."""
    removal = _Removal(mocker, schedule_id=None)
    removal.schedules = [_schedule("one-shot", name=None, cron=None)]

    stopped = await removal.remove()

    assert stopped == ["Inbox webhook", "one-shot"]


@pytest.mark.asyncio
async def test_delayed_removal_reads_under_lease_before_pausing_reinstalled_graph(
    mocker,
):
    removal = _Removal(mocker)
    removal.row = None

    with pytest.raises(NotFoundError):
        await removal.remove()

    assert removal.events == ["read", "lease released"]
    removal.lease.assert_called_once_with("owner-1", "expert-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("was_running", [True, False])
async def test_removal_deadline_during_pause_only_restores_a_running_job(
    mocker, was_running
):
    removal = _Removal(mocker)
    if not was_running:
        removal.schedules[0].next_run_time = ""
    mocker.patch.object(experts_db, "_REMOVAL_SWEEP_BUDGET", timedelta(seconds=0.05))

    async def delayed_reply(schedule_id, **kwargs):
        changed = await removal._pause(schedule_id, **kwargs)
        # The scheduler finished the write before our deadline, but its
        # acknowledgement arrives after the sweep runs out of time.
        await asyncio.sleep(0.1)
        return changed

    removal.scheduler.pause_schedule.side_effect = delayed_reply
    with pytest.raises(ExpertScheduleCleanupError):
        await removal.remove()

    assert not removal.unlinked
    removal.scheduler.delete_schedule.assert_not_awaited()
    removal.scheduler.resume_schedule.assert_awaited_once_with(
        "install",
        user_id="owner-1",
        undo_removal=removal.scheduler.pause_schedule.await_args.kwargs["removal_id"],
    )
    assert ("resume install" in removal.events) is was_running
