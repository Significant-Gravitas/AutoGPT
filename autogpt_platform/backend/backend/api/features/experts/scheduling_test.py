from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import prisma.models
import pytest
from prisma.enums import ResourceVisibility

from backend.api.features.experts import scheduling
from backend.util.exceptions import (
    NotAuthorizedError,
    ScheduleCreatorAccessRevoked,
)


@pytest.fixture(autouse=True)
def attachment_boundary(mocker):
    @asynccontextmanager
    async def barrier(_graph_id):
        yield

    mocker.patch.object(scheduling, "agent_graph_attachment_barrier", barrier)


@pytest.mark.asyncio
async def test_workflow_credentials_use_saved_expert_org(mocker) -> None:
    data = mocker.MagicMock()
    data.resolve_private_expert_tenancy = AsyncMock(return_value=("denton", "home"))
    mocker.patch.object(scheduling, "expert_data", return_value=data)
    match = mocker.patch(
        "backend.copilot.tools.utils.match_user_credentials_to_graph",
        AsyncMock(return_value=({}, [])),
    )
    graph = mocker.MagicMock()
    assert (
        await scheduling._resolve_workflow_credentials("owner", "expert", graph) == {}
    )
    match.assert_awaited_once_with("owner", graph, "expert", organization_id="denton")


@pytest.mark.asyncio
async def test_reattach_rehomes_presets_to_current_personal_tenancy(mocker) -> None:
    resolve_tenancy = mocker.patch(
        "backend.api.features.experts.experts_db.resolve_private_expert_tenancy",
        new=AsyncMock(return_value=("current-personal-org", "current-personal-team")),
    )
    preset_client = mocker.MagicMock()
    preset_client.update_many = AsyncMock(return_value=1)
    workflow_client = mocker.MagicMock()
    workflow_client.find_many = AsyncMock(return_value=[])
    mocker.patch.object(
        scheduling.prisma.models.AgentPreset,
        "prisma",
        return_value=preset_client,
    )
    mocker.patch.object(
        scheduling.prisma.models.ExpertWorkflow,
        "prisma",
        return_value=workflow_client,
    )
    scheduler_client = mocker.MagicMock()
    scheduler_client.get_execution_schedules = AsyncMock(return_value=[])
    scheduler_client.resume_schedule = AsyncMock()
    mocker.patch.object(
        scheduling, "get_scheduler_client", return_value=scheduler_client
    )
    # Re-hire also resumes the routines archiving paused, which reads its own
    # rows. This test is about where presets land, so the routine pass is
    # stubbed rather than given a database.
    resume_routines = mocker.patch.object(
        scheduling.routine_jobs, "resume_routines_after_revive", new=AsyncMock()
    )

    await scheduling.reattach_expert_triggers("owner", "expert-1")

    resume_routines.assert_awaited_once_with("owner", "expert-1")
    resolve_tenancy.assert_awaited_once_with("owner", "expert-1")
    preset_client.update_many.assert_awaited_once_with(
        where={
            "expertId": "expert-1",
            "userId": "owner",
            "isDeleted": False,
            "deactivatedByExpertArchive": True,
        },
        data={
            "isActive": True,
            "deactivatedByExpertArchive": False,
            "organizationId": "current-personal-org",
            "teamId": "current-personal-team",
        },
    )


@pytest.mark.asyncio
async def test_reattach_fails_before_preset_update_when_expert_is_unavailable(
    mocker,
) -> None:
    resolve_tenancy = mocker.patch(
        "backend.api.features.experts.experts_db.resolve_private_expert_tenancy",
        new=AsyncMock(side_effect=ValueError("expert unavailable")),
    )
    preset_client = mocker.MagicMock()
    preset_client.update_many = AsyncMock()
    mocker.patch.object(
        scheduling.prisma.models.AgentPreset,
        "prisma",
        return_value=preset_client,
    )

    with pytest.raises(ValueError, match="expert unavailable"):
        await scheduling.reattach_expert_triggers("attacker", "victim-expert")

    resolve_tenancy.assert_awaited_once_with("attacker", "victim-expert")
    preset_client.update_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_pause_only_mutates_private_expert(mocker) -> None:
    expert_client = mocker.MagicMock()
    expert_client.update_many = AsyncMock(return_value=0)
    pause_event_client = mocker.MagicMock()
    pause_event_client.create = AsyncMock()
    mocker.patch.object(prisma.models.Expert, "prisma", return_value=expert_client)
    mocker.patch.object(
        prisma.models.ExpertPauseEvent,
        "prisma",
        return_value=pause_event_client,
    )

    assert not await scheduling.pause_expert_schedules("owner", "shared-expert", "test")

    where = expert_client.update_many.call_args.kwargs["where"]
    assert where["ownerUserId"] == "owner"
    assert where["visibility"] == ResourceVisibility.PRIVATE
    # Archived rows are refused: the rest of the API 404s them, so a pause
    # must not silently mutate one (archive_expert pauses BEFORE archiving).
    assert where["isArchived"] is False
    pause_event_client.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_resume_only_mutates_private_expert(mocker) -> None:
    expert_client = mocker.MagicMock()
    expert_client.find_first = AsyncMock(return_value=None)
    expert_client.update_many = AsyncMock(return_value=0)
    reset_spend = mocker.patch.object(scheduling, "reset_weekly_spend", new=AsyncMock())
    mocker.patch.object(prisma.models.Expert, "prisma", return_value=expert_client)

    assert not await scheduling.resume_expert_schedules("owner", "shared-expert")

    where = expert_client.find_first.call_args.kwargs["where"]
    assert where["ownerUserId"] == "owner"
    assert where["visibility"] == ResourceVisibility.PRIVATE
    # An archived expert must not be resumable: without this filter the
    # resume route would un-pause its schedules and THEN report 404.
    assert where["isArchived"] is False
    # Nor are the counters of an expert the user doesn't own reset.
    reset_spend.assert_not_awaited()
    expert_client.update_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_pausing_an_expert_pauses_its_memory_crons(mocker) -> None:
    expert_client = mocker.MagicMock()
    expert_client.update_many = AsyncMock(return_value=1)
    pause_event_client = mocker.MagicMock()
    pause_event_client.create = AsyncMock()
    mocker.patch.object(prisma.models.Expert, "prisma", return_value=expert_client)
    mocker.patch.object(
        prisma.models.ExpertPauseEvent, "prisma", return_value=pause_event_client
    )
    sync = mocker.patch.object(scheduling, "sync_expert_scope", new=AsyncMock())

    assert await scheduling.pause_expert_schedules("owner", "expert-1", "budget")

    sync.assert_awaited_once_with("owner", "expert-1", active=False)


@pytest.mark.asyncio
async def test_a_refused_pause_leaves_the_memory_crons_alone(mocker) -> None:
    expert_client = mocker.MagicMock()
    expert_client.update_many = AsyncMock(return_value=0)
    mocker.patch.object(prisma.models.Expert, "prisma", return_value=expert_client)
    sync = mocker.patch.object(scheduling, "sync_expert_scope", new=AsyncMock())

    assert not await scheduling.pause_expert_schedules("owner", "expert-1", "x")

    sync.assert_not_awaited()


@pytest.mark.asyncio
async def test_resuming_an_expert_resumes_its_memory_crons(mocker) -> None:
    expert_client = mocker.MagicMock()
    expert_client.find_first = AsyncMock(return_value=SimpleNamespace(id="expert-1"))
    expert_client.update_many = AsyncMock(return_value=1)
    pause_event_client = mocker.MagicMock()
    pause_event_client.update_many = AsyncMock()
    mocker.patch.object(prisma.models.Expert, "prisma", return_value=expert_client)
    mocker.patch.object(
        prisma.models.ExpertPauseEvent, "prisma", return_value=pause_event_client
    )
    mocker.patch.object(scheduling, "reset_weekly_spend", new=AsyncMock())
    sync = mocker.patch.object(scheduling, "sync_expert_scope", new=AsyncMock())

    assert await scheduling.resume_expert_schedules("owner", "expert-1")

    sync.assert_awaited_once_with("owner", "expert-1", active=True)


@pytest.mark.asyncio
async def test_resume_can_keep_the_counters_the_caller_already_handled(
    mocker,
) -> None:
    expert_client = mocker.MagicMock()
    expert_client.update_many = AsyncMock(return_value=1)
    pause_event_client = mocker.MagicMock()
    pause_event_client.update_many = AsyncMock()
    mocker.patch.object(prisma.models.Expert, "prisma", return_value=expert_client)
    mocker.patch.object(
        prisma.models.ExpertPauseEvent, "prisma", return_value=pause_event_client
    )
    reset = mocker.patch.object(scheduling, "reset_weekly_spend", new=AsyncMock())
    mocker.patch.object(scheduling, "sync_expert_scope", new=AsyncMock())

    assert await scheduling.resume_expert_schedules(
        "owner", "expert-1", reset_all_windows=False
    )

    reset.assert_not_awaited()
    pause_event_client.update_many.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("Weekly credit budget reached (500/400)", True),
        ("Paused by owner", False),
        (None, False),
    ],
)
async def test_only_a_weekly_budget_pause_counts_as_one(
    mocker, reason, expected
) -> None:
    event_client = mocker.MagicMock()
    event_client.find_first = AsyncMock(
        return_value=None if reason is None else mocker.MagicMock(reason=reason)
    )
    mocker.patch.object(
        prisma.models.ExpertPauseEvent, "prisma", return_value=event_client
    )

    assert await scheduling.has_open_weekly_budget_pause("expert-1") is expected


@pytest.mark.asyncio
async def test_create_workflow_schedule_fills_credentials_from_the_allow_list(
    mocker,
) -> None:
    """The scheduler validates credential inputs, so an empty map fails every
    graph that needs one; the expert's reachable credentials must be passed."""
    from backend.data.model import CredentialsMetaInput

    meta = CredentialsMetaInput(
        id="cred-notion", provider="notion", type="api_key", title="Notion"
    )
    mocker.patch.object(
        scheduling, "_load_workflow_graph", new=AsyncMock(return_value=_graph([]))
    )
    mocker.patch.object(
        scheduling,
        "_resolve_workflow_credentials",
        new=AsyncMock(return_value={"notion_credentials": meta}),
    )
    scheduler_client = mocker.MagicMock()
    scheduler_client.add_execution_schedule = AsyncMock(
        return_value=SimpleNamespace(id="sched-1")
    )
    mocker.patch.object(
        scheduling, "get_scheduler_client", return_value=scheduler_client
    )
    workflow_client = mocker.MagicMock()
    workflow_client.update_many = AsyncMock(return_value=1)
    mocker.patch.object(
        scheduling.prisma.models.ExpertWorkflow,
        "prisma",
        return_value=workflow_client,
    )

    created = await scheduling.create_workflow_schedule(
        workflow_row_id="wf-1",
        expert_id="expert-1",
        user_id="owner",
        cron="0 9 * * 1",
        graph_id="g1",
        graph_version=1,
        name="SEO Audit",
        user_timezone="UTC",
    )

    assert created is True
    assert scheduler_client.add_execution_schedule.await_args.kwargs[
        "input_credentials"
    ] == {"notion_credentials": meta}


def _schedule_steps(mocker, *, scheduler) -> dict[str, bool]:
    """Stand-ins for the steps of `create_workflow_schedule`, each saying
    whether the workflow's attachment lock was held when it ran; *scheduler*
    stands in for the scheduler's call."""
    held = [False]

    @asynccontextmanager
    async def barrier(_graph_id):
        held[0] = True
        try:
            yield
        finally:
            held[0] = False

    seen: dict[str, bool] = {}

    def step(name: str, answer=None, error: Exception | None = None):
        async def run(*_args, **_kwargs):
            seen[name] = held[0]
            if error is not None:
                raise error
            return answer

        return AsyncMock(side_effect=run)

    mocker.patch.object(scheduling, "agent_graph_attachment_barrier", barrier)
    mocker.patch.object(
        scheduling, "_load_workflow_graph", new=step("graph read", _graph([]))
    )
    mocker.patch.object(
        scheduling, "_resolve_workflow_credentials", new=step("credentials read", {})
    )
    scheduler_client = mocker.MagicMock()
    scheduler_client.add_execution_schedule = step("scheduler", **scheduler)
    mocker.patch.object(
        scheduling, "get_scheduler_client", return_value=scheduler_client
    )
    workflow_client = mocker.MagicMock()
    workflow_client.update_many = step("recorded", 1)
    mocker.patch.object(
        scheduling.prisma.models.ExpertWorkflow, "prisma", return_value=workflow_client
    )
    return seen


async def _create_schedule() -> bool:
    return await scheduling.create_workflow_schedule(
        workflow_row_id="wf-1",
        expert_id="expert-1",
        user_id="owner",
        cron="0 9 * * 1",
        graph_id="g1",
        graph_version=1,
        name="SEO Audit",
        user_timezone="UTC",
    )


@pytest.mark.asyncio
async def test_the_workflows_lock_is_held_for_its_reads_and_record_not_the_scheduler(
    mocker,
) -> None:
    """The workflow's attachment lock is held while its graph and credentials
    are read and while the schedule is recorded, and let go across the call
    to the scheduler, which checks the owner's access itself."""
    seen = _schedule_steps(mocker, scheduler={"answer": SimpleNamespace(id="sched-1")})

    assert await _create_schedule() is True
    assert seen == {
        "graph read": True,
        "credentials read": True,
        "scheduler": False,
        "recorded": True,
    }


@pytest.mark.asyncio
async def test_a_schedule_the_scheduler_refuses_is_logged_as_refused(mocker) -> None:
    """The scheduler's refusal of the owner's access is logged as such, not
    as a workflow that needs setup, and nothing is recorded."""
    seen = _schedule_steps(
        mocker,
        scheduler={
            "error": ScheduleCreatorAccessRevoked("Access to the team was revoked")
        },
    )
    logger = mocker.patch.object(scheduling, "logger")

    assert await _create_schedule() is False
    assert "recorded" not in seen
    logger.warning.assert_not_called()
    [message] = [call.args[0] for call in logger.info.call_args_list]
    assert "access refused" in message
    assert "Access to the team was revoked" in message


@pytest.mark.asyncio
async def test_another_refusal_from_the_scheduler_still_needs_setup(mocker) -> None:
    """Any other refusal from the scheduler is not taken for the owner's
    lost access: logged, as before, as a workflow that needs setup."""
    _schedule_steps(
        mocker,
        scheduler={"error": NotAuthorizedError("User ID does not match")},
    )
    logger = mocker.patch.object(scheduling, "logger")

    assert await _create_schedule() is False
    [message] = [call.args[0] for call in logger.warning.call_args_list]
    assert "needs setup" in message


@pytest.mark.asyncio
async def test_pending_schedules_are_retried_per_workflow(mocker) -> None:
    workflow_client = mocker.MagicMock()
    workflow_client.find_many = AsyncMock(
        return_value=[
            SimpleNamespace(
                id="wf-1",
                scheduleCron="0 9 * * 1",
                scheduleId=None,
                LibraryAgent=SimpleNamespace(agentGraphId="g1", agentGraphVersion=2),
                StoreListingVersion=SimpleNamespace(name="SEO Audit"),
            ),
            # No cadence: nothing to create.
            SimpleNamespace(
                id="wf-2",
                scheduleCron=None,
                scheduleId=None,
                LibraryAgent=SimpleNamespace(agentGraphId="g2", agentGraphVersion=1),
                StoreListingVersion=None,
            ),
        ]
    )
    mocker.patch.object(
        scheduling.prisma.models.ExpertWorkflow,
        "prisma",
        return_value=workflow_client,
    )
    mocker.patch.object(
        scheduling,
        "get_user_by_id",
        new=AsyncMock(return_value=SimpleNamespace(timezone="Europe/Madrid")),
    )
    create = mocker.patch.object(
        scheduling, "create_workflow_schedule", new=AsyncMock(return_value=True)
    )

    created = await scheduling.create_pending_workflow_schedules("owner", "expert-1")

    assert created == 1
    # Scoped to the owner, so a caller that skips its own ownership check
    # reaches nothing rather than another user's expert.
    assert workflow_client.find_many.await_args.kwargs["where"] == {
        "expertId": "expert-1",
        "scheduleId": None,
        "Expert": {"is": {"ownerUserId": "owner"}},
    }
    create.assert_awaited_once_with(
        workflow_row_id="wf-1",
        expert_id="expert-1",
        user_id="owner",
        cron="0 9 * * 1",
        graph_id="g1",
        graph_version=2,
        name="SEO Audit",
        user_timezone="Europe/Madrid",
    )


def _graph(required: list[str], titles: dict[str, str] | None = None):
    return SimpleNamespace(
        input_schema={
            "properties": {
                name: {"title": (titles or {}).get(name)} for name in required
            },
            "required": required,
        }
    )


def test_unsatisfied_required_inputs_prefers_the_field_title() -> None:
    graph = _graph(["recipient"], {"recipient": "Email Address"})
    assert scheduling.unsatisfied_required_inputs(graph) == ["Email Address"]


def test_unsatisfied_required_inputs_falls_back_to_the_field_name() -> None:
    assert scheduling.unsatisfied_required_inputs(_graph(["recipient"])) == [
        "recipient"
    ]


def test_a_graph_whose_inputs_all_have_defaults_has_nothing_unsatisfied() -> None:
    assert scheduling.unsatisfied_required_inputs(_graph([])) == []


@pytest.mark.asyncio
async def test_no_schedule_is_created_while_an_input_is_unsatisfied(mocker) -> None:
    scheduler_client = mocker.MagicMock()
    scheduler_client.add_execution_schedule = AsyncMock()
    mocker.patch.object(
        scheduling, "get_scheduler_client", return_value=scheduler_client
    )
    workflow_client = mocker.MagicMock()
    workflow_client.update_many = AsyncMock()
    mocker.patch.object(
        scheduling.prisma.models.ExpertWorkflow, "prisma", return_value=workflow_client
    )
    mocker.patch.object(
        scheduling,
        "_load_workflow_graph",
        new=AsyncMock(return_value=_graph(["recipient"], {"recipient": "Email"})),
    )
    # Mocked so the guard is the only thing that can stop the schedule:
    # the real resolver raises on a stub graph, which would pass this test
    # with the guard removed.
    mocker.patch.object(
        scheduling, "_resolve_workflow_credentials", new=AsyncMock(return_value={})
    )

    created = await scheduling.create_workflow_schedule(
        workflow_row_id="wf-1",
        expert_id="expert-1",
        user_id="owner",
        cron="40 7 * * *",
        graph_id="g1",
        graph_version=1,
        name="Personal Newsletter",
        user_timezone="UTC",
    )

    assert created is False
    scheduler_client.add_execution_schedule.assert_not_awaited()
    workflow_client.update_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_fully_defaulted_graph_still_gets_its_schedule(mocker) -> None:
    scheduler_client = mocker.MagicMock()
    scheduler_client.add_execution_schedule = AsyncMock(
        return_value=SimpleNamespace(id="sched-1")
    )
    mocker.patch.object(
        scheduling, "get_scheduler_client", return_value=scheduler_client
    )
    workflow_client = mocker.MagicMock()
    workflow_client.update_many = AsyncMock(return_value=1)
    mocker.patch.object(
        scheduling.prisma.models.ExpertWorkflow, "prisma", return_value=workflow_client
    )
    mocker.patch.object(
        scheduling, "_load_workflow_graph", new=AsyncMock(return_value=_graph([]))
    )
    mocker.patch.object(
        scheduling, "_resolve_workflow_credentials", new=AsyncMock(return_value={})
    )

    created = await scheduling.create_workflow_schedule(
        workflow_row_id="wf-1",
        expert_id="expert-1",
        user_id="owner",
        cron="40 7 * * *",
        graph_id="g1",
        graph_version=1,
        name="Lead Finder",
        user_timezone="UTC",
    )

    assert created is True
    scheduler_client.add_execution_schedule.assert_awaited_once()
    workflow_client.update_many.assert_awaited_once_with(
        where={"id": "wf-1", "scheduleId": None}, data={"scheduleId": "sched-1"}
    )
