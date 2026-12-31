import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import prisma.models
import pytest

from backend.api.features.experts import experts_db, scheduling
from backend.api.features.experts.errors import ExpertScheduleCleanupError
from backend.executor.scheduler_models import GraphExecutionJobInfo
from backend.util.exceptions import ConflictError, NotFoundError
from backend.util.testing import cancel_left_running


@pytest.fixture
def deadline(mocker) -> asyncio.Event:
    """The removal sweep's deadline, fired only once the test sets the event,
    so a test never depends on how long its fakes take."""
    due = asyncio.Event()

    @asynccontextmanager
    async def sweep_deadline():
        async with asyncio.timeout(None) as timeout:

            async def fire() -> None:
                await due.wait()
                timeout.reschedule(asyncio.get_running_loop().time())

            watcher = asyncio.create_task(fire())
            try:
                yield timeout
            finally:
                watcher.cancel()

    mocker.patch.object(experts_db, "_sweep_deadline", sweep_deadline)
    return due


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
        "generation": f"gen-{schedule_id}",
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
        # The removal id and installation of the receipt on each job.
        self.receipts: dict[str, tuple[str, str | None]] = {}
        self.cancelled: dict[str, set[str]] = {}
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
            get_execution_schedule=AsyncMock(side_effect=self._lookup),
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

    async def _lookup(self, schedule_id, *, user_id):
        # The Scheduler answers with the job's own model.
        schedule = next(s for s in self.schedules if s.id == schedule_id)
        return GraphExecutionJobInfo.model_construct(**vars(schedule))

    async def _pause(
        self,
        schedule_id,
        *,
        user_id,
        removal_id,
        generation,
        removing_install=False,
        removal_workflow=None,
    ):
        """The Scheduler's pause: a removal whose undo came first changes
        nothing, and one finding an earlier attempt's pause on the same
        installation takes it over."""
        schedule = next(s for s in self.schedules if s.id == schedule_id)
        assert generation == schedule.generation
        assert removing_install is (schedule_id == self.row.scheduleId)
        if removal_id in self.cancelled.get(schedule_id, set()):
            self.events.append(f"pause {schedule_id} ignored")
            return False
        self.events.append(f"pause {schedule_id}")
        running = bool(schedule.next_run_time)
        held = self.receipts.get(schedule_id)
        took_over = (
            not running
            and held is not None
            and removal_workflow is not None
            and held[1] == removal_workflow
        )
        if running or took_over:
            self.receipts[schedule_id] = (removal_id, removal_workflow)
        if running:
            self.stopped_ids.append(schedule_id)
        schedule.next_run_time = ""
        schedule.paused_by_expert_archive = False
        return running or took_over

    async def _resume(self, schedule_id, *, user_id, undo_removal):
        held = self.receipts.get(schedule_id)
        if held is None or held[0] != undo_removal:
            self.cancelled.setdefault(schedule_id, set()).add(undo_removal)
            return False
        del self.receipts[schedule_id]
        next(s for s in self.schedules if s.id == schedule_id).next_run_time = "next"
        self.events.append(f"resume {schedule_id}")
        return True

    async def _delete(
        self, schedule_id, *, user_id, paused_by_removal, graph_id, generation
    ):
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
async def test_a_removal_that_does_not_commit_undoes_its_pauses(
    mocker, deadline, failure
):
    removal = _Removal(mocker)
    expected: type[BaseException] = ConflictError
    if failure == "unlink":
        removal.unlink_error = RuntimeError("database went away")
        expected = RuntimeError
    elif failure == "replaced":
        # The installation changed between the sweep and the unlink.
        removal.current_rows = [[{"id": 1}], []]
    elif failure == "lost-before-unlink":

        def held_until_the_sweep_is_done() -> bool:
            # The lease lapses once the sweep has listed and paused the
            # schedules and the unlink transaction has begun, however many
            # refreshes it took to get there.
            events = removal.events
            return not ("list" in events and "begin" in events[events.index("list") :])

        removal.lock.refresh.side_effect = held_until_the_sweep_is_done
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

        async def slow_listing(**kwargs):
            # The listing is under way when the sweep runs out of time.
            deadline.set()
            await asyncio.Event().wait()

        removal.scheduler.get_execution_schedules.side_effect = slow_listing
        expected = ExpertScheduleCleanupError

    with pytest.raises(expected):
        await removal.remove()

    assert not removal.unlinked
    removal.scheduler.delete_schedule.assert_not_awaited()
    if failure == "lost-before-unlink":
        # Lost after the whole sweep, in the unlink: a successor could
        # already have removed the workflow.
        assert removal.stopped_ids == ["install", "self-made"]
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
    # The pause cleared the schedule's re-hire mark, and the unlink cleared
    # its presets' in the same transaction.
    assert removal.schedules[0].paused_by_expert_archive is False
    [archived] = [
        call
        for call in removal.scheduler.pause_schedule.await_args_list
        if call.args[0] == "archived"
    ]
    assert "for_expert_archive" not in archived.kwargs
    marks = removal.events.index("clear re-hire marks")
    assert removal.events[marks : marks + 3] == [
        "clear re-hire marks",
        "unlink",
        "commit",
    ]
    # Sent, but a job someone else paused stays theirs: no receipt to undo.
    assert "paused-by-owner" not in removal.receipts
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
    # Only the job this removal paused, not a newer one under the same id.
    removal.scheduler.delete_schedule.assert_awaited_with(
        "install",
        user_id="owner-1",
        paused_by_removal=removal.receipts["install"][0],
        graph_id="graph-1",
        generation="gen-install",
    )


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
    # Marked as a removal's lease, which a create gives up on at once.
    removal.lease.assert_called_once_with("owner-1", "expert-1", removal=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("was_running", [True, False])
async def test_removal_deadline_during_pause_only_restores_a_running_job(
    mocker, deadline, was_running
):
    removal = _Removal(mocker)
    if not was_running:
        removal.schedules[0].next_run_time = ""

    async def delayed_reply(schedule_id, **kwargs):
        await removal._pause(schedule_id, **kwargs)
        # The scheduler finished the write before our deadline, but its
        # acknowledgement never arrives before the sweep runs out of time.
        deadline.set()
        await asyncio.Event().wait()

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


@pytest.mark.asyncio
async def test_a_pause_written_after_the_rollback_undo_leaves_the_job_running(
    mocker, deadline
):
    """The deadline bounds the wait for the pause's reply, not the Scheduler's
    write. Here the write itself is held until the rollback's undo has
    reached the Scheduler; the failed removal must still leave the installed
    workflow's job running."""
    removal = _Removal(mocker)
    mocker.patch.object(scheduling, "_PAUSE_SETTLE_SECONDS", 0.05)
    undone = asyncio.Event()
    original_resume = removal.scheduler.resume_schedule.side_effect

    async def resume(schedule_id, **kwargs):
        try:
            return await original_resume(schedule_id, **kwargs)
        finally:
            undone.set()

    removal.scheduler.resume_schedule.side_effect = resume
    writes: list[asyncio.Task] = []

    async def write_after_the_undo(schedule_id, kwargs):
        await undone.wait()
        return await removal._pause(schedule_id, **kwargs)

    async def delayed_write(schedule_id, **kwargs):
        # The Scheduler's own work, which the caller giving up does not stop.
        write = asyncio.ensure_future(write_after_the_undo(schedule_id, kwargs))
        writes.append(write)
        # The pause is on its way when the sweep runs out of time.
        deadline.set()
        return await asyncio.shield(write)

    removal.scheduler.pause_schedule.side_effect = delayed_write
    try:
        with pytest.raises(ExpertScheduleCleanupError):
            await removal.remove()
        await asyncio.wait_for(asyncio.shield(writes[0]), timeout=5)
    finally:
        await cancel_left_running(*writes)

    assert not removal.unlinked
    assert "pause install ignored" in removal.events
    assert removal.schedules[0].next_run_time
    removal.scheduler.delete_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_retry_after_a_failed_attempt_keeps_its_late_undo_from_restarting(
    mocker,
):
    """The first attempt paused a job and its undo never landed in time. The
    retry pauses it again, taking the receipt over, so the old undo arriving
    after the retry commits leaves the removed workflow's job paused."""
    removal = _Removal(mocker, schedule_id=None)
    removal.schedules = [_schedule("self-made", name="Daily wire transfer")]
    await removal._pause(
        "self-made",
        user_id="owner-1",
        removal_id="first",
        generation="gen-self-made",
        removal_workflow="workflow-1",
    )

    stopped = await removal.remove()

    assert removal.unlinked
    assert stopped == ["Inbox webhook", "Daily wire transfer"]
    assert not await removal._resume(
        "self-made", user_id="owner-1", undo_removal="first"
    )
    assert not removal.schedules[0].next_run_time


@pytest.mark.asyncio
async def test_a_failed_removal_never_restarts_a_job_another_removal_stopped(
    mocker,
):
    """A committed removal of another installation of the graph stopped this
    job and left its receipt on it. This removal fails, and its undo must
    leave the job paused: it was never this removal's pause."""
    removal = _Removal(mocker, schedule_id=None)
    removal.schedules = [_schedule("self-made", name="Daily wire transfer")]
    await removal._pause(
        "self-made",
        user_id="owner-1",
        removal_id="committed",
        generation="gen-self-made",
        removal_workflow="workflow-0",
    )
    removal.unlink_error = RuntimeError("unlink failed")

    with pytest.raises(RuntimeError):
        await removal.remove()

    assert not removal.unlinked
    assert removal.receipts["self-made"] == ("committed", "workflow-0")
    assert not removal.schedules[0].next_run_time
    assert "resume self-made" not in removal.events


@pytest.mark.asyncio
async def test_a_newer_job_under_the_install_id_is_neither_paused_nor_deleted(
    mocker,
):
    """The id now names a job the removal never listed: the Scheduler
    refuses the generation-bound pause, so cleanup has nothing to delete."""
    removal = _Removal(mocker)
    original = removal.scheduler.pause_schedule.side_effect

    async def replaced(schedule_id, **kwargs):
        if schedule_id == "install":
            raise NotFoundError("changed")
        return await original(schedule_id, **kwargs)

    removal.scheduler.pause_schedule.side_effect = replaced

    await removal.remove()

    assert removal.unlinked
    removal.scheduler.delete_schedule.assert_not_awaited()
