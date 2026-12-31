"""Re-hiring an expert resumes only the schedules letting it go paused (#14577).

End to end against the scheduler service and its job store, through the
archive and hire flows the API runs. A schedule the user paused stays paused
across the round trip, whether they paused it before letting the expert go or
while it was gone. The scheduler's side of the mark is checked case by case in
``executor/scheduler_archive_mark_test.py``.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from time import monotonic

import prisma.models
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.features.experts import experts_db, scheduling
from backend.api.model import CreateGraph
from backend.copilot.tools._test_data import make_session
from backend.copilot.tools.manage_schedules import (
    PauseScheduleTool,
    ScheduleToggledResponse,
)
from backend.data import expert_spend, expert_workflow_lock
from backend.data.expert_spend import ALL_WINDOWS, add_weekly_spend, get_spend
from backend.data.expert_workflow_lock import workflow_trigger_lock
from backend.data.user import get_or_create_user
from backend.executor.scheduler import GraphExecutionJobInfo
from backend.usecases.sample import create_test_graph
from backend.util.background import _background_tasks
from backend.util.clients import get_scheduler_client
from backend.util.exceptions import ConflictError
from backend.util.test import SpinTestServer

# New Year's midnight: no schedule fires while a test runs.
_CRON = "0 0 1 1 *"
# Hours from every edge of its day, five-hour and week windows, so counters
# written and read in one test are in the same buckets.
_MID_WINDOW = datetime(2026, 12, 23, 12, 30, tzinfo=timezone.utc)


class _Hire(BaseModel):
    owner_id: str
    template_id: str
    expert_id: str
    # The workspace the expert was hired into, where its chats and schedules are.
    organization_id: str | None
    team_id: str | None
    graph_id: str
    graph_version: int


@pytest_asyncio.fixture
async def hire(server: SpinTestServer) -> AsyncIterator[_Hire]:
    """An owner who has hired an expert with no schedules yet, and a workflow
    of their own to schedule for it. Everything is deleted afterwards."""
    # The scheduler service may still be starting when the session's first
    # test gets here, and nothing under test retries a call to it.
    await get_scheduler_client(should_retry=True).health_check_async()
    suffix = uuid.uuid4().hex[:8]
    owner = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"rehire-{suffix}@example.com",
            "name": "Rehire Owner",
        }
    )
    template = await prisma.models.Expert.prisma().create(
        data={
            "name": f"Frankie {suffix}",
            "role": "Operations",
            "identity": "You are Frankie, an expert.",
            "isTemplate": True,
        }
    )
    try:
        hired = await experts_db.hire_expert(owner.id, template.id, None)
        await _settle(hired.expert.id)
        graph = await server.agent_server.test_create_graph(
            create_graph=CreateGraph(graph=create_test_graph()), user_id=owner.id
        )
        yield _Hire(
            owner_id=owner.id,
            template_id=template.id,
            expert_id=hired.expert.id,
            organization_id=hired.expert.organization_id,
            team_id=hired.expert.team_id,
            graph_id=graph.id,
            graph_version=graph.version,
        )
    finally:
        await _delete_everything_of(owner.id, template.id)


async def _settle(expert_id: str) -> None:
    """Wait out the work a hire starts behind it, so none outlives the test."""
    await asyncio.gather(
        *(task for task in _background_tasks if expert_id in task.get_name())
    )


async def _delete_everything_of(owner_id: str, template_id: str) -> None:
    scheduler = get_scheduler_client()
    for job in await scheduler.get_execution_schedules(
        user_id=owner_id, include_paused=True
    ):
        await scheduler.delete_schedule(job.id, user_id=owner_id)
    await prisma.models.Expert.prisma().delete_many(
        where={"OR": [{"ownerUserId": owner_id}, {"id": template_id}]}
    )
    await prisma.models.AgentPreset.prisma().delete_many(where={"userId": owner_id})
    await prisma.models.LibraryAgent.prisma().delete_many(where={"userId": owner_id})
    await prisma.models.User.prisma().delete_many(where={"id": owner_id})


async def _schedule(hire: _Hire, name: str) -> str:
    """A schedule of the user's own on the expert's workflow, as the Create
    schedule dialog on the expert's page makes one."""
    created = await get_scheduler_client().add_execution_schedule(
        user_id=hire.owner_id,
        graph_id=hire.graph_id,
        graph_version=hire.graph_version,
        name=name,
        cron=_CRON,
        input_data={"input": "data"},
        input_credentials={},
        expert_id=hire.expert_id,
    )
    return created.id


async def _schedules(hire: _Hire) -> dict[str, GraphExecutionJobInfo]:
    jobs = await get_scheduler_client().get_execution_schedules(
        user_id=hire.owner_id, kind="graph", include_paused=True
    )
    return {job.id: job for job in jobs if isinstance(job, GraphExecutionJobInfo)}


async def _let_go_and_hire_again(hire: _Hire) -> None:
    await experts_db.archive_expert(hire.owner_id, hire.expert_id)
    await _hire_again(hire)


async def _hire_again(hire: _Hire) -> None:
    rehired = await experts_db.hire_expert(hire.owner_id, hire.template_id, None)
    await _settle(hire.expert_id)
    assert rehired.expert.id == hire.expert_id and not rehired.expert.is_archived


@pytest.mark.asyncio(loop_scope="session")
async def test_rehire_resumes_what_letting_go_paused_and_not_what_the_user_did(
    hire: _Hire,
):
    """The issue's steps: one schedule kept running, one paused from the
    expert's chat, then let the expert go and hire it again."""
    kept = await _schedule(hire, "Kept running")
    paused = await _schedule(hire, "Paused before letting go")
    toggled = await PauseScheduleTool()._execute(
        user_id=hire.owner_id,
        session=make_session(
            hire.owner_id,
            expert_id=hire.expert_id,
            organization_id=hire.organization_id,
            team_id=hire.team_id,
        ),
        schedule_id=paused,
    )
    assert isinstance(toggled, ScheduleToggledResponse) and toggled.changed

    await experts_db.archive_expert(hire.owner_id, hire.expert_id)

    away = await _schedules(hire)
    assert not away[kept].next_run_time and not away[paused].next_run_time

    await _hire_again(hire)

    back = await _schedules(hire)
    assert back[kept].next_run_time, "the schedule letting go paused came back"
    assert not back[paused].next_run_time, "the user's paused schedule resumed"
    # Re-hiring spent the mark: the next round trip starts clean.
    assert not back[kept].paused_by_expert_archive
    assert not back[paused].paused_by_expert_archive

    await _let_go_and_hire_again(hire)

    again = await _schedules(hire)
    assert again[kept].next_run_time and not again[paused].next_run_time


@pytest.mark.parametrize("resumed_first", [False, True])
@pytest.mark.asyncio(loop_scope="session")
async def test_a_schedule_paused_while_the_expert_is_away_stays_paused(
    hire: _Hire, resumed_first: bool
):
    """Letting the expert go paused both. The user then pauses one through
    the scheduler, directly or after resuming it: the chat tools and the
    schedule listings hide an archived expert's paused schedules, so this is
    the rule for any caller that does reach one. Their pause is their word on
    it, and re-hiring leaves it paused."""
    theirs = await _schedule(hire, "Paused while away")
    other = await _schedule(hire, "Left alone")
    await experts_db.archive_expert(hire.owner_id, hire.expert_id)

    scheduler = get_scheduler_client()
    if resumed_first:
        assert await scheduler.resume_schedule(theirs, user_id=hire.owner_id)
        assert await scheduler.pause_schedule(theirs, user_id=hire.owner_id)
    else:
        assert not await scheduler.pause_schedule(theirs, user_id=hire.owner_id)

    await _hire_again(hire)

    back = await _schedules(hire)
    assert not back[theirs].next_run_time, "the user's paused schedule resumed"
    assert back[other].next_run_time, "the schedule letting go paused stayed off"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_schedule_letting_go_paused_without_the_mark_stays_paused(
    hire: _Hire,
):
    """Only marked schedules resume on re-hire. One the expert was let go
    with, but paused by the same unmarked call a user's pause makes, can't
    be told apart from the user's, so it stays paused."""
    library_agent = await prisma.models.LibraryAgent.prisma().find_first(
        where={"userId": hire.owner_id, "agentGraphId": hire.graph_id}
    )
    assert library_agent is not None
    installed = await experts_db.install_workflow(
        hire.owner_id, hire.expert_id, library_agent_id=library_agent.id
    )
    first = await _schedule(hire, "Morning report")
    second = await _schedule(hire, "Weekly digest")
    # Let go with its schedules paused unmarked.
    await scheduling.pause_expert_schedules(
        hire.owner_id, hire.expert_id, reason="Expert archived"
    )
    await prisma.models.Expert.prisma().update(
        where={"id": hire.expert_id}, data={"isArchived": True}
    )
    for schedule_id in (first, second):
        assert await get_scheduler_client().pause_schedule(
            schedule_id, user_id=hire.owner_id
        )

    await _hire_again(hire)

    back = await _schedules(hire)
    assert not back[first].next_run_time and not back[second].next_run_time

    # Only an explicit choice brings one of the unmarked schedules back.
    expert = await experts_db.get_expert(hire.owner_id, hire.expert_id)
    assert expert is not None
    shown = back[first]
    assert shown.fingerprint
    await scheduling.resume_expert_workflow_schedule(
        hire.owner_id, expert, installed.id, first, shown.fingerprint
    )
    chosen = await _schedules(hire)
    assert chosen[first].next_run_time and not chosen[second].next_run_time

    # The previous installation ID stays invalid after the same workflow
    # is installed again.
    await experts_db.remove_workflow(hire.owner_id, hire.expert_id, installed.id)
    await experts_db.install_workflow(
        hire.owner_id, hire.expert_id, library_agent_id=library_agent.id
    )
    stale = back[second]
    assert stale.fingerprint
    with pytest.raises(ConflictError):
        await scheduling.resume_expert_workflow_schedule(
            hire.owner_id, expert, installed.id, second, stale.fingerprint
        )
    remaining = await _schedules(hire)
    assert not remaining[first].next_run_time and not remaining[second].next_run_time


@pytest.mark.asyncio(loop_scope="session")
async def test_a_rehire_a_removal_holds_off_leaves_the_spend_counters_alone(
    hire: _Hire, monkeypatch: pytest.MonkeyPatch
):
    """Re-hiring resets the expert's spend counters, which a failed re-hire
    can't put back, so it takes the expert's lease before that. A removal
    holding the lease past the wait refuses the re-hire with every counter
    as it was and the expert still let go; the retry after it resets them."""
    for module in (expert_spend, experts_db, scheduling):
        monkeypatch.setattr(module, "spend_now", lambda: _MID_WINDOW)
    schedule = await _schedule(hire, "Morning report")
    await experts_db.archive_expert(hire.owner_id, hire.expert_id)
    await add_weekly_spend(hire.expert_id, 40)
    before = {window: await get_spend(hire.expert_id, window) for window in ALL_WINDOWS}
    assert all(spent == 40 for spent in before.values())
    monkeypatch.setattr(expert_workflow_lock, "LEASE_WAIT_SECONDS", 0.2)

    async with workflow_trigger_lock(hire.owner_id, hire.expert_id, removal=True):
        with pytest.raises(experts_db.ExpertHireUnavailableError):
            await experts_db.hire_expert(hire.owner_id, hire.template_id, None)

    assert {
        window: await get_spend(hire.expert_id, window) for window in ALL_WINDOWS
    } == before
    row = await prisma.models.Expert.prisma().find_unique_or_raise(
        where={"id": hire.expert_id}
    )
    assert row.isArchived and row.schedulesPausedAt is not None
    assert not (await _schedules(hire))[schedule].next_run_time

    await _hire_again(hire)

    assert {
        window: await get_spend(hire.expert_id, window) for window in ALL_WINDOWS
    } == dict.fromkeys(ALL_WINDOWS, 0)
    assert (await _schedules(hire))[schedule].next_run_time


@pytest.mark.asyncio(loop_scope="session")
async def test_a_removal_that_fails_between_a_rehires_commit_and_its_sweep(
    hire: _Hire, monkeypatch: pytest.MonkeyPatch
):
    """Re-hire marks the expert active before it takes the expert's lease, so
    a removal can run in between: its pause takes the archive mark off the
    schedule, and its undo, under that same lease, gives it back. The
    re-hire's sweep waits for the lease, so it finds the mark and resumes
    the schedule, and the workflow stays installed."""
    library_agent = await prisma.models.LibraryAgent.prisma().find_first(
        where={"userId": hire.owner_id, "agentGraphId": hire.graph_id}
    )
    assert library_agent is not None
    installed = await experts_db.install_workflow(
        hire.owner_id, hire.expert_id, library_agent_id=library_agent.id
    )
    schedule = await _schedule(hire, "Morning report")
    await experts_db.archive_expert(hire.owner_id, hire.expert_id)
    assert (await _schedules(hire))[schedule].paused_by_expert_archive

    lock_installation = experts_db._lock_installation
    calls = 0

    async def unlink_fails(tx, row) -> None:
        # The first lock waits out earlier writes; the second is the unlink's.
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ConflictError("The unlink did not commit.")
        await lock_installation(tx, row)

    resume_revived_hire = experts_db._resume_revived_hire
    seen: dict[str, GraphExecutionJobInfo] = {}

    async def removal_first(row: prisma.models.Expert) -> prisma.models.Expert:
        with pytest.raises(ConflictError):
            await experts_db.remove_workflow(
                hire.owner_id, hire.expert_id, installed.id
            )
        seen.update(await _schedules(hire))
        return await resume_revived_hire(row)

    monkeypatch.setattr(experts_db, "_lock_installation", unlink_fails)
    monkeypatch.setattr(experts_db, "_resume_revived_hire", removal_first)

    await _hire_again(hire)

    assert calls == 2
    # The removal's undo put the mark back before the re-hire's sweep ran.
    assert seen[schedule].paused_by_expert_archive
    assert not seen[schedule].next_run_time
    back = (await _schedules(hire))[schedule]
    assert back.next_run_time and not back.paused_by_expert_archive
    assert await prisma.models.ExpertWorkflow.prisma().find_unique(
        where={"id": installed.id}
    )


# Generous for a stalled CI runner, yet below the 15 s lease wait.
_FAIL_FAST_SECONDS = 10


@pytest.mark.asyncio(loop_scope="session")
async def test_a_selected_resume_fails_fast_while_a_removal_holds_the_lease(
    hire: _Hire,
):
    """A selected resume waits on one of the Scheduler's shared RPC threads,
    and a removal can hold the expert's lease for minutes. So the resume
    gives up at once with the retryable conflict, leaving the schedule
    paused, and the retry once the removal is done resumes it."""
    library_agent = await prisma.models.LibraryAgent.prisma().find_first(
        where={"userId": hire.owner_id, "agentGraphId": hire.graph_id}
    )
    assert library_agent is not None
    installed = await experts_db.install_workflow(
        hire.owner_id, hire.expert_id, library_agent_id=library_agent.id
    )
    assert _FAIL_FAST_SECONDS < expert_workflow_lock.LEASE_WAIT_SECONDS
    schedule = await _schedule(hire, "Morning report")
    assert await get_scheduler_client().pause_schedule(schedule, user_id=hire.owner_id)
    expert = await experts_db.get_expert(hire.owner_id, hire.expert_id)
    assert expert is not None
    shown = (await _schedules(hire))[schedule]
    assert shown.fingerprint

    async with workflow_trigger_lock(hire.owner_id, hire.expert_id, removal=True):
        started = monotonic()
        with pytest.raises(ConflictError):
            await scheduling.resume_expert_workflow_schedule(
                hire.owner_id, expert, installed.id, schedule, shown.fingerprint
            )
        # Well short of the lease wait the resume used to hold its thread for.
        assert monotonic() - started < _FAIL_FAST_SECONDS
    assert not (await _schedules(hire))[schedule].next_run_time

    await scheduling.resume_expert_workflow_schedule(
        hire.owner_id, expert, installed.id, schedule, shown.fingerprint
    )
    assert (await _schedules(hire))[schedule].next_run_time
