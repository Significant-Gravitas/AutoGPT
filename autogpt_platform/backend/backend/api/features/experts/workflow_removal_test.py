import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import prisma.models
import pytest

from backend.api.features.experts import experts_db, scheduling
from backend.api.features.experts.errors import ExpertScheduleCleanupError
from backend.util.exceptions import ConflictError, NotFoundError


@pytest.fixture(autouse=True)
def trigger_lock(mocker):
    @asynccontextmanager
    async def transaction(*, timeout):
        context.timeout = timeout
        yield SimpleNamespace(
            query_raw=context.query_raw,
            expertworkflow=prisma.models.ExpertWorkflow.prisma(),
        )

    mocker.patch.object(experts_db, "transaction", transaction)
    context = MagicMock()
    context.query_raw = AsyncMock(return_value=[{"id": "workflow-1"}])
    context.__aenter__.return_value.refresh = AsyncMock(return_value=True)
    return mocker.patch.object(
        experts_db, "workflow_trigger_lock", return_value=context
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "outcomes,deleted",
    [
        ([RuntimeError("unavailable"), RuntimeError("unavailable")], False),
        ([RuntimeError("transient"), None], True),
        ([NotFoundError("already deleted")], True),
        ([None], True),
    ],
)
async def test_remove_workflow_preserves_row_until_schedule_is_deleted(
    outcomes, deleted, trigger_lock
):
    expert_client = SimpleNamespace(find_first=AsyncMock(return_value=object()))
    workflow_client = SimpleNamespace(
        find_first=AsyncMock(
            return_value=SimpleNamespace(
                id="workflow-1", scheduleId="schedule-1", LibraryAgent=None
            )
        ),
        delete=AsyncMock(),
    )
    scheduler = SimpleNamespace(delete_schedule=AsyncMock(side_effect=outcomes))
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=expert_client),
        patch.object(
            prisma.models.ExpertWorkflow, "prisma", return_value=workflow_client
        ),
        patch.object(scheduling, "get_scheduler_client", return_value=scheduler),
    ):
        if deleted:
            await experts_db.remove_workflow("owner-1", "expert-1", "workflow-1")
        else:
            with pytest.raises(ExpertScheduleCleanupError, match="schedule"):
                await experts_db.remove_workflow("owner-1", "expert-1", "workflow-1")

    assert trigger_lock.return_value.timeout.total_seconds() > 600
    assert (
        expert_client.find_first.await_args.kwargs["where"]["ownerUserId"] == "owner-1"
    )
    workflow_client.find_first.assert_awaited_once_with(
        where={"id": "workflow-1", "expertId": "expert-1"},
        include={"LibraryAgent": True},
    )
    assert scheduler.delete_schedule.await_count == len(outcomes)
    scheduler.delete_schedule.assert_awaited_with("schedule-1", user_id="owner-1")
    if deleted:
        workflow_client.delete.assert_awaited_once_with(where={"id": "workflow-1"})
    else:
        workflow_client.delete.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        None,
        "list",
        "pause",
        "lost-lock",
        "lost-before-pause",
        "lost-before-unlink",
        "replaced",
    ],
)
async def test_remove_workflow_stops_the_triggers_the_expert_made_itself(
    failure, trigger_lock
):
    """ExpertWorkflow.scheduleId records only the install-time schedule, so a
    cron the expert made through run_agent used to keep firing — and spending —
    after the tool reported the workflow removed."""
    expert_client = SimpleNamespace(find_first=AsyncMock(return_value=object()))
    workflow_client = SimpleNamespace(
        find_first=AsyncMock(
            return_value=SimpleNamespace(
                id="workflow-1",
                scheduleId="install-schedule",
                LibraryAgent=SimpleNamespace(agentGraphId="graph-1"),
            )
        ),
        delete=AsyncMock(),
    )
    queries = trigger_lock.return_value.query_raw
    queries.side_effect = [
        [] if failure == "replaced" else [{"id": "workflow-1"}],
        [{"name": "Inbox webhook"}],
    ]
    scheduler = SimpleNamespace(
        delete_schedule=AsyncMock(return_value=None),
        pause_schedule=AsyncMock(),
        get_execution_schedules=AsyncMock(
            return_value=[
                SimpleNamespace(
                    id="self-made",
                    kind="graph",
                    expert_id="expert-1",
                    graph_id="graph-1",
                    name="Daily wire transfer",
                    cron="0 9 * * *",
                ),
                SimpleNamespace(
                    id="install-schedule",
                    kind="graph",
                    expert_id="expert-1",
                    graph_id="graph-1",
                    name="Install cadence",
                    cron="0 8 * * *",
                ),
                SimpleNamespace(
                    id="other-graph",
                    kind="graph",
                    expert_id="expert-1",
                    graph_id="graph-2",
                    name="Unrelated",
                    cron="0 7 * * *",
                ),
            ]
        ),
    )
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=expert_client),
        patch.object(
            prisma.models.ExpertWorkflow, "prisma", return_value=workflow_client
        ),
        patch.object(scheduling, "get_scheduler_client", return_value=scheduler),
    ):
        if failure in (
            "lost-lock",
            "lost-before-pause",
            "lost-before-unlink",
            "replaced",
        ):
            guard = trigger_lock.return_value.__aenter__.return_value
            guard.refresh.side_effect = {
                "lost-lock": [False],
                "lost-before-pause": [True, True, False],
                "lost-before-unlink": [True, True, True, False],
                "replaced": [True, True, True],
            }[failure]
            with pytest.raises(ConflictError):
                await experts_db.remove_workflow("owner-1", "expert-1", "workflow-1")
            scheduler.delete_schedule.assert_not_awaited()
            assert queries.await_count <= 1
            if failure in ("lost-lock", "lost-before-pause", "replaced"):
                scheduler.pause_schedule.assert_not_awaited()
            else:
                scheduler.pause_schedule.assert_awaited_once_with(
                    "self-made", user_id="owner-1"
                )
            workflow_client.delete.assert_not_awaited()
            return
        if failure:
            operation = (
                scheduler.get_execution_schedules
                if failure == "list"
                else scheduler.pause_schedule
            )
            operation.side_effect = RuntimeError("scheduler down")
            with pytest.raises(ExpertScheduleCleanupError):
                await experts_db.remove_workflow("owner-1", "expert-1", "workflow-1")
            scheduler.delete_schedule.assert_not_awaited()
            queries.assert_awaited_once()
            assert "FOR UPDATE" in queries.await_args.args[0]
            workflow_client.delete.assert_not_awaited()
            return
        stopped = await experts_db.remove_workflow("owner-1", "expert-1", "workflow-1")
        trigger_lock.assert_called_once_with("owner-1", "expert-1")

    # The install-time schedule is deleted, not paused; the expert's own one is
    # paused; another graph's is left alone.
    scheduler.pause_schedule.assert_awaited_once_with("self-made", user_id="owner-1")
    assert stopped == ["Inbox webhook", "Daily wire transfer"]


@pytest.mark.asyncio
async def test_a_nameless_schedule_is_reported_by_id_not_as_none(trigger_lock):
    """A one-shot has neither name nor cron, and the caller joins this list
    into its message — appending None raised TypeError there."""
    expert_client = SimpleNamespace(find_first=AsyncMock(return_value=object()))
    workflow_client = SimpleNamespace(
        find_first=AsyncMock(
            return_value=SimpleNamespace(
                id="workflow-1",
                scheduleId=None,
                LibraryAgent=SimpleNamespace(agentGraphId="graph-1"),
            )
        ),
        delete=AsyncMock(),
    )
    trigger_lock.return_value.query_raw.side_effect = [[{"id": "workflow-1"}], []]
    scheduler = SimpleNamespace(
        pause_schedule=AsyncMock(),
        get_execution_schedules=AsyncMock(
            return_value=[
                SimpleNamespace(
                    id="one-shot",
                    kind="graph",
                    expert_id="expert-1",
                    graph_id="graph-1",
                    name=None,
                    cron=None,
                )
            ]
        ),
    )
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=expert_client),
        patch.object(
            prisma.models.ExpertWorkflow, "prisma", return_value=workflow_client
        ),
        patch.object(scheduling, "get_scheduler_client", return_value=scheduler),
    ):
        stopped = await experts_db.remove_workflow("owner-1", "expert-1", "workflow-1")

    assert stopped == ["one-shot"]
    assert ", ".join(stopped) == "one-shot"


@pytest.mark.asyncio
async def test_delayed_removal_reads_under_lease_before_pausing_reinstalled_graph(
    trigger_lock,
):
    acquired = False

    @asynccontextmanager
    async def lease(*args):
        nonlocal acquired
        acquired = True
        yield trigger_lock.return_value

    async def current(**kwargs):
        assert acquired
        return None

    trigger_lock.side_effect = lease
    with (
        patch.object(
            prisma.models.Expert,
            "prisma",
            return_value=SimpleNamespace(find_first=AsyncMock(return_value=object())),
        ),
        patch.object(
            prisma.models.ExpertWorkflow,
            "prisma",
            return_value=SimpleNamespace(find_first=current),
        ),
        patch.object(scheduling, "suspend_workflow_triggers") as sweep,
    ):
        with pytest.raises(NotFoundError):
            await experts_db.remove_workflow("owner", "expert", "removed")
    sweep.assert_not_awaited()


@pytest.mark.asyncio
async def test_failed_cadence_deletion_rolls_back_webhook_change(trigger_lock, mocker):
    active = True

    @asynccontextmanager
    async def transaction(*, timeout):
        nonlocal active

        async def query(sql, *args, **kwargs):
            nonlocal active
            if "AgentPreset" in sql:
                active = False
                return [{"name": "hook"}]
            return [{"id": "workflow-1"}]

        try:
            yield SimpleNamespace(
                query_raw=query, expertworkflow=SimpleNamespace(delete=AsyncMock())
            )
        except ExpertScheduleCleanupError:
            active = True
            raise

    async def fail(*args):
        assert not active
        raise ExpertScheduleCleanupError("offline")

    mocker.patch.object(experts_db, "transaction", transaction)
    mocker.patch.object(
        prisma.models.Expert,
        "prisma",
        return_value=SimpleNamespace(find_first=AsyncMock(return_value=object())),
    )
    row = SimpleNamespace(
        id="workflow-1",
        scheduleId="cadence",
        LibraryAgent=SimpleNamespace(agentGraphId="graph"),
    )
    mocker.patch.object(
        prisma.models.ExpertWorkflow,
        "prisma",
        return_value=SimpleNamespace(find_first=AsyncMock(return_value=row)),
    )
    mocker.patch.object(scheduling, "suspend_workflow_triggers", return_value=[])
    mocker.patch.object(scheduling, "delete_workflow_schedule", fail)
    with pytest.raises(ExpertScheduleCleanupError):
        await experts_db.remove_workflow("owner", "expert", "workflow-1")
    assert active


@pytest.mark.asyncio
async def test_slow_sweep_stops_at_its_deadline_and_keeps_the_installation(
    trigger_lock, mocker
):
    """One listing plus a pause per schedule run in sequence, so the sweep as a
    whole is bounded, not each RPC. A sweep that outruns its deadline stops
    with a retryable error before the unlink, while the transaction (which
    outlives the deadline by the database margin) is still open."""
    mocker.patch.object(experts_db, "_REMOVAL_SWEEP_BUDGET", timedelta(seconds=0.2))
    mocker.patch.object(experts_db, "_REMOVAL_DB_MARGIN", timedelta(seconds=30))
    mocker.patch.object(
        prisma.models.Expert,
        "prisma",
        return_value=SimpleNamespace(find_first=AsyncMock(return_value=object())),
    )
    workflow_client = SimpleNamespace(
        find_first=AsyncMock(
            return_value=SimpleNamespace(
                id="workflow-1",
                scheduleId=None,
                LibraryAgent=SimpleNamespace(agentGraphId="graph"),
            )
        ),
        delete=AsyncMock(),
    )
    mocker.patch.object(
        prisma.models.ExpertWorkflow, "prisma", return_value=workflow_client
    )
    schedules = [
        SimpleNamespace(id=f"s{i}", graph_id="graph", name=f"s{i}", cron=None)
        for i in range(3)
    ]
    mocker.patch.object(
        scheduling, "_get_expert_schedules", AsyncMock(return_value=schedules)
    )

    async def slow_pause(schedule_id, *, user_id):
        await asyncio.sleep(0.15)

    scheduler = SimpleNamespace(pause_schedule=AsyncMock(side_effect=slow_pause))
    mocker.patch.object(scheduling, "get_scheduler_client", return_value=scheduler)

    with pytest.raises(ExpertScheduleCleanupError, match="Retry removal"):
        await experts_db.remove_workflow("owner", "expert", "workflow-1")

    assert trigger_lock.return_value.timeout == timedelta(seconds=30.2)
    assert 0 < scheduler.pause_schedule.await_count < len(schedules)
    workflow_client.delete.assert_not_awaited()
