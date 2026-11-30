"""The failure streak against a real database (SECRT-2879).

The scheduler is mocked; the notes are really written, into a real chat, the
way the DatabaseManager writes them.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from prisma import Prisma
from prisma.actions import ScheduledChatStreakActions
from prisma.enums import AlertCause, AlertConditionStatus, ExpertRoutineSource
from prisma.errors import UniqueViolationError
from prisma.models import (
    AlertCondition,
    ChatMessage,
    Expert,
    ExpertRoutine,
    ScheduledChatStreak,
    User,
)

from backend.api.features.experts import routine_jobs, routines
from backend.copilot import db as copilot_db
from backend.copilot.scheduled_chats import forget, reconnect, service
from backend.copilot.scheduled_chats.outcomes import RunFailure, RunOutcome
from backend.copilot.scheduled_chats.reconnect import resume_after_reconnect
from backend.copilot.scheduled_chats.service import (
    ScheduledRun,
    list_paused_scheduled_chats,
    record_scheduled_run,
    resume_scheduled_chat,
)
from backend.data import db
from backend.util.exceptions import NotFoundError
from backend.util.test import SpinTestServer

logger = logging.getLogger(__name__)

_SERVICE = "backend.copilot.scheduled_chats.service"
_JOBS = "backend.copilot.scheduled_chats.jobs"

_DISCORD = RunFailure(
    key="connection:discord", kind="connection", provider="discord", tool="run_block"
)
_TWITTER = RunFailure(
    key="connection:twitter", kind="connection", provider="twitter", tool="run_block"
)
_TWITTER_OUTRIGHT = RunOutcome(failure=_TWITTER, whole_run=True)


@pytest.fixture
def scheduler(mocker) -> MagicMock:
    client = MagicMock(
        pause_schedule=AsyncMock(return_value=True),
        resume_schedule=AsyncMock(return_value=True),
        # Paused jobs drop out of this list, so empty means none fires.
        get_execution_schedules=AsyncMock(return_value=[]),
    )
    mocker.patch(f"{_JOBS}.get_scheduler_client", return_value=client)
    return client


async def _owner() -> tuple[str, str]:
    user_id = f"streak-{uuid4()}"
    try:
        await User.prisma().create(
            data={"id": user_id, "email": f"{user_id}@example.com", "name": "Streak"}
        )
    except UniqueViolationError:
        pass
    session = await copilot_db.create_chat_session(
        session_id=str(uuid4()), user_id=user_id
    )
    return user_id, session.session_id


async def _cleanup(user_id: str) -> None:
    try:
        await User.prisma().delete_many(where={"id": user_id})
    except Exception as exc:
        logger.warning("cleanup for %s failed: %s", user_id, exc)


def _run(user_id: str, session_id: str, outcome: RunOutcome, **overrides):
    base = dict(
        user_id=user_id,
        schedule_key="sched-1",
        schedule_id="sched-1",
        routine_id=None,
        session_id=session_id,
        title="Discord monitor",
        outcome=outcome,
    )
    base.update(overrides)
    return ScheduledRun(**base)


async def _notes(session_id: str) -> list[ChatMessage]:
    rows = await ChatMessage.prisma().find_many(
        where={"sessionId": session_id}, order={"sequence": "asc"}
    )
    return [
        r
        for r in rows
        if isinstance(r.metadata, dict)
        and r.metadata.get("kind") == "scheduled_chat_notice"
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_the_monitor_is_paused_and_told_on_the_third_run(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    try:
        for outcome in (
            RunOutcome(failure=_DISCORD, whole_run=True),
            RunOutcome(idle=True),
            RunOutcome(idle=True),
        ):
            await record_scheduled_run(_run(user_id, session_id, outcome))

        scheduler.pause_schedule.assert_awaited_once_with("sched-1", user_id=user_id)
        row = await ScheduledChatStreak.prisma().find_first(where={"userId": user_id})
        assert row is not None
        assert row.pausedAt is not None and row.notifiedAt is not None
        assert row.failures == 3
        notes = await _notes(session_id)
        assert [n.metadata["headline"] for n in notes] == [
            "Paused: “Discord monitor” can't use Discord"
        ]
        assert notes[0].metadata["hidden_from_model"] is True
        assert notes[0].metadata["schedule_key"] == "sched-1"

        paused = await list_paused_scheduled_chats(user_id)
        assert [p.summary for p in paused] == ["Paused: can't use Discord"]
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_failing_step_is_told_once_and_never_paused(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    try:
        for _ in range(4):
            await record_scheduled_run(
                _run(
                    user_id,
                    session_id,
                    RunOutcome(failure=_TWITTER, whole_run=False),
                    title="Daily briefing",
                )
            )

        scheduler.pause_schedule.assert_not_awaited()
        notes = await _notes(session_id)
        assert [n.metadata["headline"] for n in notes] == [
            "“Daily briefing” can't use Twitter"
        ]
        row = await ScheduledChatStreak.prisma().find_first(where={"userId": user_id})
        assert row is not None and row.failures == 4 and row.pausedAt is None
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_good_run_clears_the_streak(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        await record_scheduled_run(_run(user_id, session_id, failed))
        await record_scheduled_run(_run(user_id, session_id, RunOutcome()))

        assert await ScheduledChatStreak.prisma().count(where={"userId": user_id}) == 0
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_pauses_every_fire_time_and_is_named_by_its_title(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    try:
        routine = await ExpertRoutine.prisma().create(
            data={
                "userId": user_id,
                "title": "Morning and noon sweep",
                "prompt": "Check the inbox.",
                "crons": ["30 8 * * *", "0 13 * * *"],
                "asks": [],
                "scheduleIds": ["job-a", "job-b"],
            }
        )
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for job in ("job-a", "job-b", "job-a"):
            await record_scheduled_run(
                _run(
                    user_id,
                    session_id,
                    failed,
                    schedule_key=routine.id,
                    schedule_id=job,
                    routine_id=routine.id,
                    title="check the inbox",
                )
            )

        paused = {c.args[0] for c in scheduler.pause_schedule.await_args_list}
        assert paused == {"job-a", "job-b"}
        notes = await _notes(session_id)
        assert notes[0].metadata["title"] == "Morning and noon sweep"
        # Deleted with its expert, so the paused list offers no Delete.
        assert [p.routine for p in await list_paused_scheduled_chats(user_id)] == [True]
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_switching_a_paused_routine_off_forgets_its_streak(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """Its jobs are deleted as it is switched off, and switching it on again
    makes new ones that fire. Kept, the streak would still list it as
    paused, with a Resume that says it runs again."""
    scheduler.delete_schedule = AsyncMock()
    mocker.patch(
        "backend.api.features.experts.routine_jobs.get_scheduler_client",
        return_value=scheduler,
    )
    user_id, session_id = await _owner()
    try:
        routine = await ExpertRoutine.prisma().create(
            data={
                "userId": user_id,
                "title": "Morning sweep",
                "prompt": "Check the inbox.",
                "crons": ["30 8 * * *"],
                "asks": [],
                "scheduleIds": ["job-a"],
            }
        )
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(
                _run(
                    user_id,
                    session_id,
                    failed,
                    schedule_key=routine.id,
                    schedule_id="job-a",
                    routine_id=routine.id,
                )
            )
        assert len(await list_paused_scheduled_chats(user_id)) == 1

        await routines.disable_routine(user_id, None, routine.id)

        assert await list_paused_scheduled_chats(user_id) == []
        assert not await resume_scheduled_chat(user_id, routine.id)
        # Nor is its owner emailed about a routine they switched off.
        alert = await AlertCondition.prisma().find_first(
            where={"userId": user_id, "causeKey": f"scheduled_chat:{routine.id}"}
        )
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_is_switched_off_even_when_its_streak_cannot_be_cleared(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """Its jobs are deleted and its row says off by then: a 500 would say the
    switch failed."""
    scheduler.delete_schedule = AsyncMock()
    mocker.patch(
        "backend.api.features.experts.routine_jobs.get_scheduler_client",
        return_value=scheduler,
    )
    mocker.patch.object(
        routines, "forget_routine", AsyncMock(side_effect=RuntimeError("db blip"))
    )
    user_id, _ = await _owner()
    try:
        routine = await _routine(user_id)

        await routines.disable_routine(user_id, None, routine.id)

        row = await ExpertRoutine.prisma().find_unique(where={"id": routine.id})
        assert row is not None and row.scheduleIds == [] and row.enabledAt is None
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_schedule_that_could_not_be_paused_does_not_say_it_was(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    scheduler.pause_schedule.side_effect = RuntimeError("scheduler down")
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(4):
            await record_scheduled_run(_run(user_id, session_id, failed))

        # Every run from the third tries the pause again.
        assert scheduler.pause_schedule.await_count == 2
        row = await ScheduledChatStreak.prisma().find_first(where={"userId": user_id})
        assert row is not None and row.pausedAt is None
        # The owner is still told, once, without being told it is paused.
        assert [n.metadata["headline"] for n in await _notes(session_id)] == [
            "“Discord monitor” can't use Discord"
        ]
    finally:
        await _cleanup(user_id)


async def _routine(user_id: str) -> ExpertRoutine:
    return await ExpertRoutine.prisma().create(
        data={
            "userId": user_id,
            "title": "Morning and noon sweep",
            "prompt": "Check the inbox.",
            "crons": ["30 8 * * *", "0 13 * * *"],
            "asks": [],
            "scheduleIds": ["job-a", "job-b"],
        }
    )


async def _expert_routine(user_id: str) -> ExpertRoutine:
    """The same routine set up in the chat of one of the account's experts,
    as the expert's tool sets one up: it names the expert, and the account
    only through it."""
    expert = await Expert.prisma().create(
        data={
            "ownerUserId": user_id,
            "name": "Scout",
            "role": "Research",
            "identity": "Finds things out.",
        }
    )
    return await ExpertRoutine.prisma().create(
        data={
            "expertId": expert.id,
            "source": ExpertRoutineSource.OWNER,
            "title": "Morning and noon sweep",
            "prompt": "Check the inbox.",
            "crons": ["30 8 * * *", "0 13 * * *"],
            "asks": [],
            "scheduleIds": ["job-a", "job-b"],
        }
    )


# A routine the account set up itself, and one set up in its expert's chat.
_EITHER_OWNER = pytest.mark.parametrize(
    "set_up", [_routine, _expert_routine], ids=["own", "expert"]
)


def _routine_run(user_id: str, session_id: str, routine: ExpertRoutine, job: str):
    return _run(
        user_id,
        session_id,
        RunOutcome(failure=_DISCORD, whole_run=True),
        schedule_key=routine.id,
        schedule_id=job,
        routine_id=routine.id,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pause_that_fails_partway_puts_back_what_it_paused(
    server: SpinTestServer, scheduler: MagicMock
):
    async def pause(schedule_id: str, *, user_id: str) -> bool:
        if schedule_id == "job-b":
            raise RuntimeError("scheduler refused")
        return True

    scheduler.pause_schedule.side_effect = pause
    user_id, session_id = await _owner()
    try:
        routine = await _routine(user_id)
        for job in ("job-a", "job-b", "job-a"):
            await record_scheduled_run(_routine_run(user_id, session_id, routine, job))

        scheduler.resume_schedule.assert_awaited_once_with("job-a", user_id=user_id)
        assert await list_paused_scheduled_chats(user_id) == []
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pause_whose_streak_cannot_be_saved_is_put_back(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """Paused jobs with no row behind them would never be listed or resumed:
    the chat would stop without a word."""
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(2):
            await record_scheduled_run(_run(user_id, session_id, failed))
        mocker.patch(f"{_SERVICE}._save", AsyncMock(side_effect=RuntimeError("db")))

        with pytest.raises(RuntimeError):
            await record_scheduled_run(_run(user_id, session_id, failed))

        scheduler.pause_schedule.assert_awaited_once_with("sched-1", user_id=user_id)
        scheduler.resume_schedule.assert_awaited_once_with("sched-1", user_id=user_id)
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_run_that_fired_before_the_pause_changes_nothing(
    server: SpinTestServer, scheduler: MagicMock
):
    """An every-minute chat can have its next run going when the third pauses
    it. That run finishes after the pause, and must not undo it."""
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))

        for straggler in (failed, RunOutcome()):
            await record_scheduled_run(_run(user_id, session_id, straggler))

        assert len(await list_paused_scheduled_chats(user_id)) == 1
        assert len(await _notes(session_id)) == 1
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_two_runs_finishing_together_keep_the_pause(
    server: SpinTestServer, scheduler: MagicMock
):
    """Both read two failures; one pauses the job and records it, then the
    other finds the job already paused. Its view from before the pause must
    not erase it, or the chat stays paused with nothing to resume it by."""
    straggler_waiting = asyncio.Event()
    pause_recorded = asyncio.Event()

    async def pause(schedule_id: str, *, user_id: str) -> bool:
        if not straggler_waiting.is_set():
            straggler_waiting.set()
            await pause_recorded.wait()
            return False
        return True

    scheduler.pause_schedule.side_effect = pause
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(2):
            await record_scheduled_run(_run(user_id, session_id, failed))

        straggler = asyncio.create_task(
            record_scheduled_run(_run(user_id, session_id, failed))
        )
        await straggler_waiting.wait()
        await record_scheduled_run(_run(user_id, session_id, failed))
        pause_recorded.set()
        await straggler

        assert len(await list_paused_scheduled_chats(user_id)) == 1
        assert len(await _notes(session_id)) == 1
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_good_run_that_read_the_streak_before_the_pause_keeps_it(
    server: SpinTestServer, scheduler: MagicMock
):
    """It ends the streak it read. The row another run paused since must
    stay, or its jobs stay paused with nothing to list or resume them."""
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))
        streak_of = service._streak_of

        def before_the_pause(row):
            streak = streak_of(row)
            return streak.model_copy(update={"paused": False}) if streak else None

        with patch.object(service, "_streak_of", new=before_the_pause):
            await record_scheduled_run(_run(user_id, session_id, RunOutcome()))

        assert len(await list_paused_scheduled_chats(user_id)) == 1
        # And its alert: withdrawn only with the streak.
        alert = await _alert(user_id)
        assert alert is not None and alert.status == AlertConditionStatus.PENDING
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_new_failure_finishing_with_the_pause_keeps_it(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """A run that failed another way read the streak before the pause, so it
    starts a new one; replacing the row would erase the pause."""
    read_it = asyncio.Event()
    pause_recorded = asyncio.Event()
    schedule_of = service._schedule_of

    async def held_schedule_of(run):
        if run.outcome == _TWITTER_OUTRIGHT:
            read_it.set()
            await pause_recorded.wait()
        return await schedule_of(run)

    mocker.patch(f"{_SERVICE}._schedule_of", new=held_schedule_of)
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(2):
            await record_scheduled_run(_run(user_id, session_id, failed))

        other = asyncio.create_task(
            record_scheduled_run(_run(user_id, session_id, _TWITTER_OUTRIGHT))
        )
        await read_it.wait()
        await record_scheduled_run(_run(user_id, session_id, failed))
        pause_recorded.set()
        await other

        paused = await list_paused_scheduled_chats(user_id)
        assert [chat.provider for chat in paused] == ["discord"]
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_chat_resumed_some_other_way_starts_over(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))
        scheduler.get_execution_schedules.return_value = [MagicMock(id="sched-1")]

        await record_scheduled_run(_run(user_id, session_id, RunOutcome()))

        assert await ScheduledChatStreak.prisma().count(where={"userId": user_id}) == 0
        # The run that worked is the fix, so the pause alert is withdrawn too.
        alert = await _alert(user_id)
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_chat_resumed_some_other_way_that_runs_idle_is_not_called_paused(
    server: SpinTestServer, scheduler: MagicMock
):
    """Its next run only repeated that Discord needs connecting. The chat runs
    again, so neither the Scheduled page nor its alert may call it paused."""
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))
        scheduler.get_execution_schedules.return_value = [MagicMock(id="sched-1")]

        await record_scheduled_run(_run(user_id, session_id, RunOutcome(idle=True)))

        assert await list_paused_scheduled_chats(user_id) == []
        row = await ScheduledChatStreak.prisma().find_first(where={"userId": user_id})
        assert row is not None and row.failures == 1 and row.pausedAt is None
        alert = await _alert(user_id)
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pause_whose_card_failed_has_its_alert_withdrawn_when_it_ends(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """The pause raised its alert, but its card didn't post, so the streak
    reads as never told. Resumed some other way, the run that ends it must
    still withdraw the alert."""
    mocker.patch(f"{_SERVICE}.post_notice", side_effect=RuntimeError("db"))
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))
        row = await ScheduledChatStreak.prisma().find_first(where={"userId": user_id})
        assert row is not None and row.pausedAt is not None and row.notifiedAt is None
        scheduler.get_execution_schedules.return_value = [MagicMock(id="sched-1")]

        await record_scheduled_run(_run(user_id, session_id, RunOutcome()))

        alert = await _alert(user_id)
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_note_that_could_not_be_posted_is_told_on_the_next_run(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    post = mocker.patch(
        f"{_SERVICE}.post_notice", side_effect=[RuntimeError("db"), True]
    )
    user_id, session_id = await _owner()
    try:
        failing = RunOutcome(failure=_TWITTER, whole_run=False)
        for _ in range(4):
            await record_scheduled_run(_run(user_id, session_id, failing))

        assert post.await_count == 2
        row = await ScheduledChatStreak.prisma().find_first(where={"userId": user_id})
        assert row is not None and row.notifiedAt is not None
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_resume_restarts_the_jobs_clears_the_streak_and_says_so(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))

        assert await resume_scheduled_chat(user_id, "sched-1") is True
        # A second click on the same card finds nothing paused.
        assert await resume_scheduled_chat(user_id, "sched-1") is False
        # And nobody else's chat can be resumed.
        assert await resume_scheduled_chat("someone-else", "sched-1") is False

        scheduler.resume_schedule.assert_awaited_once_with("sched-1", user_id=user_id)
        assert await ScheduledChatStreak.prisma().count(where={"userId": user_id}) == 0
        headlines = [n.metadata["headline"] for n in await _notes(session_id)]
        assert headlines[-1] == "Resumed “Discord monitor”"
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("ending", ["resume", "switch-on"])
async def test_the_thread_is_told_before_the_pause_is_gone(
    server: SpinTestServer, scheduler: MagicMock, mocker, ending: str
):
    """Whoever finds the pause over finds the thread told. After a reconnect
    the card resumes as the connect route does, and switching a routine on
    ends its pause too; the one that finds nothing left refreshes the thread
    at once, and must find the note."""
    user_id, session_id = await _owner()
    told_when_cleared: list[str] = []
    delete_many = ScheduledChatStreakActions.delete_many

    async def clearing(self, *args, **kwargs):
        told_when_cleared.extend(
            n.metadata["headline"] for n in await _notes(session_id)
        )
        return await delete_many(self, *args, **kwargs)

    try:
        routine = await _routine(user_id)
        for job in ("job-a", "job-b", "job-a"):
            await record_scheduled_run(_routine_run(user_id, session_id, routine, job))
        _new_jobs(scheduler, mocker, "job-c", "job-d")

        with patch.object(ScheduledChatStreakActions, "delete_many", clearing):
            if ending == "resume":
                assert await resume_scheduled_chat(user_id, routine.id) is True
            else:
                await routines.enable_routine(user_id, None, routine.id)

        assert told_when_cleared[-1] == "Resumed “Morning and noon sweep”"
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_two_resumes_at_once_both_succeed_and_tell_the_thread_once(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """The card's Resume after a reconnect races the connect route's. Both
    find the chat paused before either clears it, and both answer that it
    runs again, with one note in its thread between them."""
    user_id, session_id = await _owner()
    both_read = asyncio.Barrier(2)
    resume_jobs = service.resume_jobs

    async def resumed_together(*args, **kwargs):
        await asyncio.wait_for(both_read.wait(), timeout=30)
        return await resume_jobs(*args, **kwargs)

    mocker.patch.object(service, "resume_jobs", resumed_together)
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))

        resumed = await asyncio.gather(
            resume_scheduled_chat(user_id, "sched-1"),
            resume_scheduled_chat(user_id, "sched-1"),
        )

        assert resumed == [True, True]
        headlines = [n.metadata["headline"] for n in await _notes(session_id)]
        assert headlines.count("Resumed “Discord monitor”") == 1
        assert await ScheduledChatStreak.prisma().count(where={"userId": user_id}) == 0
        alert = await _alert(user_id)
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
    finally:
        await _cleanup(user_id)


async def _alert(user_id: str) -> AlertCondition | None:
    return await AlertCondition.prisma().find_first(
        where={"userId": user_id, "causeKey": "scheduled_chat:sched-1"}
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_chat_resumed_as_its_pause_raises_the_alert_is_left_without_one(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """The owner resumes from the paused list between the pause's row and its
    alert: the resume's withdrawal finds nothing yet, and the alert must not
    outlive the pause."""
    raise_paused = service.alerts.raise_paused
    user_id, session_id = await _owner()

    async def resumed_first(*args, **kwargs):
        assert await resume_scheduled_chat(user_id, "sched-1")
        await raise_paused(*args, **kwargs)

    mocker.patch.object(service.alerts, "raise_paused", new=resumed_first)
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))

        alert = await _alert(user_id)
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pause_is_told_even_when_its_alert_cannot_be_checked(
    server: SpinTestServer, scheduler: MagicMock
):
    """The check after the alert is only a guard: failing, it must not keep
    the card from the chat, which has no next run to try again on."""
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(2):
            await record_scheduled_run(_run(user_id, session_id, failed))
        failing = AsyncMock(side_effect=RuntimeError("db blip"))
        with patch.object(ScheduledChatStreakActions, "count", failing):
            await record_scheduled_run(_run(user_id, session_id, failed))
        failing.assert_awaited_once()

        headlines = [n.metadata["headline"] for n in await _notes(session_id)]
        assert headlines[-1].startswith("Paused: ")
        alert = await _alert(user_id)
        assert alert is not None and alert.status == AlertConditionStatus.PENDING
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pause_raises_the_alert_and_resume_resolves_it(
    server: SpinTestServer, scheduler: MagicMock
):
    """The alert engine turns it into the email (where user email is on) or
    the Briefing card; resuming cancels a send still in its debounce."""
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))

        alert = await _alert(user_id)
        assert alert is not None
        assert alert.cause == AlertCause.PAUSED_FAILURES
        assert alert.status == AlertConditionStatus.PENDING
        assert alert.data["agent"] == "Discord monitor"
        assert alert.data["step"] == "Discord connection"

        assert await resume_scheduled_chat(user_id, "sched-1")

        alert = await _alert(user_id)
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_reconnecting_the_provider_resumes_what_it_paused(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))
        # Another chat only told about Twitter, and one about Discord's twin.
        twitter = RunOutcome(failure=_TWITTER, whole_run=False)
        for _ in range(3):
            await record_scheduled_run(
                _run(user_id, session_id, twitter, schedule_key="briefing")
            )

        await resume_after_reconnect(user_id, "discord")

        scheduler.resume_schedule.assert_awaited_once_with("sched-1", user_id=user_id)
        alert = await _alert(user_id)
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
        keys = {
            row.scheduleKey
            for row in await ScheduledChatStreak.prisma().find_many(
                where={"userId": user_id}
            )
        }
        assert keys == {"briefing"}

        await resume_after_reconnect(user_id, "twitter")

        assert await ScheduledChatStreak.prisma().count(where={"userId": user_id}) == 0
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_chat_paused_while_a_reconnect_reads_it_is_resumed(
    server: SpinTestServer, scheduler: MagicMock
):
    """The reconnect read the chat as only told, while a run still failing
    on the old connection went on to pause it. Deleting from that stale read
    would leave its jobs paused with nothing to list or resume them."""
    user_id, session_id = await _owner()
    try:
        told = RunOutcome(failure=_DISCORD, whole_run=False)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, told))
        read = await ScheduledChatStreak.prisma().find_first(where={"userId": user_id})
        assert read is not None and read.pausedAt is None
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))
        assert len(await list_paused_scheduled_chats(user_id)) == 1

        await reconnect._clear(user_id, read)

        scheduler.resume_schedule.assert_awaited_once_with("sched-1", user_id=user_id)
        assert await list_paused_scheduled_chats(user_id) == []
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_two_resumes_at_once_both_say_it_resumed(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """Reconnecting from the card resumes the chat twice at once: once from
    the connect, once from the card. Both read the row before either clears
    it; both say it resumed, and the chat gets one note."""
    both_read_the_row = asyncio.Event()
    waiting: list[str] = []

    async def resume_jobs(user_id: str, schedule_ids: list[str]) -> None:
        waiting.append(user_id)
        if len(waiting) == 2:
            both_read_the_row.set()
        await both_read_the_row.wait()

    mocker.patch(f"{_SERVICE}.resume_jobs", side_effect=resume_jobs)
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))

        results = await asyncio.gather(
            resume_scheduled_chat(user_id, "sched-1"),
            resume_scheduled_chat(user_id, "sched-1"),
        )

        assert results == [True, True]
        assert await list_paused_scheduled_chats(user_id) == []
        headlines = [n.metadata["headline"] for n in await _notes(session_id)]
        assert headlines.count("Resumed \u201cDiscord monitor\u201d") == 1
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_one_chat_that_cannot_resume_does_not_hold_up_the_rest(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for key in ("first", "second"):
            for _ in range(3):
                await record_scheduled_run(
                    _run(user_id, session_id, failed, schedule_key=key, schedule_id=key)
                )
        scheduler.resume_schedule.side_effect = [RuntimeError("scheduler down"), True]

        await resume_after_reconnect(user_id, "discord")

        assert scheduler.resume_schedule.await_count == 2
        assert len(await list_paused_scheduled_chats(user_id)) == 1
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_resume_the_scheduler_refuses_keeps_the_chat_paused(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))
        scheduler.resume_schedule.side_effect = RuntimeError("scheduler down")

        with pytest.raises(RuntimeError):
            await resume_scheduled_chat(user_id, "sched-1")

        assert len(await list_paused_scheduled_chats(user_id)) == 1
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_resume_that_fails_partway_pauses_the_rest_again(
    server: SpinTestServer, scheduler: MagicMock
):
    async def resume(schedule_id: str, *, user_id: str) -> bool:
        if schedule_id == "job-b":
            raise RuntimeError("scheduler refused")
        return True

    user_id, session_id = await _owner()
    try:
        routine = await _routine(user_id)
        for job in ("job-a", "job-b", "job-a"):
            await record_scheduled_run(_routine_run(user_id, session_id, routine, job))
        scheduler.pause_schedule.reset_mock()
        scheduler.resume_schedule.side_effect = resume

        with pytest.raises(RuntimeError):
            await resume_scheduled_chat(user_id, routine.id)

        # job-b too: its resume may have landed with the answer lost.
        paused = [call.args[0] for call in scheduler.pause_schedule.await_args_list]
        assert paused == ["job-a", "job-b"]
        assert len(await list_paused_scheduled_chats(user_id)) == 1
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_resume_leaves_a_job_its_owner_paused_alone(
    server: SpinTestServer, scheduler: MagicMock
):
    """The owner had paused the noon run; the streak paused the morning one.
    Resume brings back the morning run only."""

    async def pause(schedule_id: str, *, user_id: str) -> bool:
        return schedule_id == "job-a"

    scheduler.pause_schedule.side_effect = pause
    user_id, session_id = await _owner()
    try:
        routine = await _routine(user_id)
        for _ in range(3):
            await record_scheduled_run(
                _routine_run(user_id, session_id, routine, "job-a")
            )
        assert len(await list_paused_scheduled_chats(user_id)) == 1

        assert await resume_scheduled_chat(user_id, routine.id) is True

        scheduler.resume_schedule.assert_awaited_once_with("job-a", user_id=user_id)
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_chat_whose_jobs_its_owner_paused_is_not_called_paused(
    server: SpinTestServer, scheduler: MagicMock
):
    scheduler.pause_schedule.return_value = False
    user_id, session_id = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))

        assert await list_paused_scheduled_chats(user_id) == []
        assert [n.metadata["headline"] for n in await _notes(session_id)] == [
            "\u201cDiscord monitor\u201d can't use Discord"
        ]
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_job_deleted_since_the_pause_does_not_block_the_resume(
    server: SpinTestServer, scheduler: MagicMock
):
    user_id, session_id = await _owner()
    try:
        routine = await _routine(user_id)
        for job in ("job-a", "job-b", "job-a"):
            await record_scheduled_run(_routine_run(user_id, session_id, routine, job))
        scheduler.resume_schedule.side_effect = [NotFoundError("gone"), True]

        assert await resume_scheduled_chat(user_id, routine.id) is True

        assert await list_paused_scheduled_chats(user_id) == []
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_deleted_chat_leaves_no_paused_ghost(
    server: SpinTestServer, scheduler: MagicMock
):
    """Deleting a paused chat used to leave its streak: still listed as
    paused, and a Resume that said it would run again."""
    user_id, session_id = await _owner()
    other_id, other_session = await _owner()
    try:
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(_run(user_id, session_id, failed))
            await record_scheduled_run(_run(other_id, other_session, failed))

        await forget.forget_scheduled_chat(user_id, "sched-1")

        assert await ScheduledChatStreak.prisma().count(where={"userId": user_id}) == 0
        assert await list_paused_scheduled_chats(user_id) == []
        assert await resume_scheduled_chat(user_id, "sched-1") is False
        # Nor does its alert email about a chat that is gone.
        alert = await _alert(user_id)
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
        other_alert = await _alert(other_id)
        assert other_alert is not None
        assert other_alert.status == AlertConditionStatus.PENDING
        # Only the owner's own chat goes.
        [left] = await list_paused_scheduled_chats(other_id)
        # A follow-up, which the paused list can delete.
        assert left.routine is False
    finally:
        await _cleanup(user_id)
        await _cleanup(other_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_forgetting_a_routines_id_leaves_its_pause_alone(
    server: SpinTestServer, scheduler: MagicMock
):
    """A delete names a schedule id; a routine's streak outlives any one of
    its jobs, so its paused row stays listed with Resume."""
    user_id, session_id = await _owner()
    try:
        routine = await _routine(user_id)
        for job in ("job-a", "job-b", "job-a"):
            await record_scheduled_run(_routine_run(user_id, session_id, routine, job))

        await forget.forget_scheduled_chat(user_id, routine.id)

        paused = await list_paused_scheduled_chats(user_id)
        assert [p.schedule_key for p in paused] == [routine.id]
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
@_EITHER_OWNER
async def test_deleting_a_routines_jobs_takes_them_off_it_and_the_last_switches_it_off(
    server: SpinTestServer, scheduler: MagicMock, set_up
):
    """The Scheduled page deletes a routine's jobs one at a time. Each delete
    takes its job off the routine, and the one that takes the last switches
    the routine off and forgets its streak and alert, so it reads as off to
    its owner and its expert alike."""
    user_id, session_id = await _owner()
    try:
        routine = await _switched_on(await set_up(user_id))
        for job in ("job-a", "job-b", "job-a"):
            await record_scheduled_run(_routine_run(user_id, session_id, routine, job))

        await forget.forget_scheduled_chat(user_id, "job-a")
        # A delete that finds its job gone already changes nothing.
        await forget.forget_scheduled_chat(user_id, "job-a")

        kept = await ExpertRoutine.prisma().find_unique(where={"id": routine.id})
        assert kept is not None
        assert kept.scheduleIds == ["job-b"]
        assert kept.enabledAt is not None
        # One fire time is left, so its streak stands: still paused.
        paused = await list_paused_scheduled_chats(user_id)
        assert [p.schedule_key for p in paused] == [routine.id]

        await forget.forget_scheduled_chat(user_id, "job-b")

        off = await ExpertRoutine.prisma().find_unique(where={"id": routine.id})
        assert off is not None
        assert off.scheduleIds == []
        assert off.enabledAt is None
        assert await list_paused_scheduled_chats(user_id) == []
        alert = await AlertCondition.prisma().find_first(
            where={"userId": user_id, "causeKey": f"scheduled_chat:{routine.id}"}
        )
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
    finally:
        await _cleanup(user_id)


def _new_jobs(scheduler: MagicMock, mocker, *ids: str) -> None:
    """The scheduler as ``enable_routine`` reaches it, making jobs *ids*."""
    scheduler.add_copilot_turn_schedule = AsyncMock(
        side_effect=[MagicMock(id=job_id) for job_id in ids]
    )
    scheduler.delete_schedule = AsyncMock()
    mocker.patch(
        "backend.api.features.experts.routine_jobs.get_scheduler_client",
        return_value=scheduler,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_switching_a_paused_routine_on_again_ends_its_pause(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """Its owner fixes a paused routine in chat, and its expert switches it on
    again, on new jobs that fire, so its pause is over: it leaves the paused
    list and Needs you, its alert is withdrawn, and its thread says it runs
    again, as Resume says it."""
    user_id, session_id = await _owner()
    try:
        routine = await _routine(user_id)
        for job in ("job-a", "job-b", "job-a"):
            await record_scheduled_run(_routine_run(user_id, session_id, routine, job))
        paused = await list_paused_scheduled_chats(user_id)
        assert [p.schedule_key for p in paused] == [routine.id]
        _new_jobs(scheduler, mocker, "job-c", "job-d")

        await routines.enable_routine(
            user_id, None, routine.id, prompt="Check the other inbox."
        )

        assert await list_paused_scheduled_chats(user_id) == []
        assert await ScheduledChatStreak.prisma().count(where={"userId": user_id}) == 0
        alert = await AlertCondition.prisma().find_first(
            where={"userId": user_id, "causeKey": f"scheduled_chat:{routine.id}"}
        )
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
        headlines = [n.metadata["headline"] for n in await _notes(session_id)]
        assert headlines[-1] == "Resumed “Morning and noon sweep”"
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_switched_on_is_unpaused_even_when_its_thread_cannot_be_told(
    server: SpinTestServer, scheduler: MagicMock, mocker, caplog
):
    """The note is best effort: the pause is over, and its alert withdrawn,
    whether or not the thread hears of it."""
    mocker.patch.object(
        forget, "post_notice", AsyncMock(side_effect=RuntimeError("db blip"))
    )
    user_id, session_id = await _owner()
    try:
        routine = await _routine(user_id)
        for job in ("job-a", "job-b", "job-a"):
            await record_scheduled_run(_routine_run(user_id, session_id, routine, job))
        _new_jobs(scheduler, mocker, "job-c", "job-d")

        with caplog.at_level(logging.WARNING, logger=forget.logger.name):
            switched_on = await routines.enable_routine(user_id, None, routine.id)

        assert switched_on.enabled is True
        assert await list_paused_scheduled_chats(user_id) == []
        alert = await AlertCondition.prisma().find_first(
            where={"userId": user_id, "causeKey": f"scheduled_chat:{routine.id}"}
        )
        assert alert is not None and alert.status == AlertConditionStatus.RESOLVED
        assert "Could not post the resumed note" in caplog.text
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_switching_a_routine_on_keeps_a_streak_it_only_told_of(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """Only a pause ends: a routine that kept running with one step failing
    is still decided by its next run."""
    user_id, session_id = await _owner()
    try:
        routine = await _routine(user_id)
        step_failed = RunOutcome(failure=_DISCORD)
        for job in ("job-a", "job-b", "job-a"):
            await record_scheduled_run(
                _run(
                    user_id,
                    session_id,
                    step_failed,
                    schedule_key=routine.id,
                    schedule_id=job,
                    routine_id=routine.id,
                )
            )
        _new_jobs(scheduler, mocker, "job-c", "job-d")

        await routines.enable_routine(user_id, None, routine.id)

        streak = await ScheduledChatStreak.prisma().find_first(
            where={"userId": user_id, "scheduleKey": routine.id}
        )
        assert streak is not None
        assert streak.notifiedAt is not None and streak.pausedAt is None
        # Nothing was paused, so nothing says it runs again.
        assert all(n.metadata["reason"] != "resumed" for n in await _notes(session_id))
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
@_EITHER_OWNER
async def test_deleting_a_job_leaves_another_accounts_routine_alone(
    server: SpinTestServer, scheduler: MagicMock, set_up
):
    """Only the owner's routines, their experts' included, lose a job: another
    account's routine that names the same id keeps it, and stays on."""
    user_id, _ = await _owner()
    other_id, _ = await _owner()
    try:
        foreign = await _switched_on(await set_up(other_id))

        await forget.forget_scheduled_chat(user_id, "job-a")

        kept = await ExpertRoutine.prisma().find_unique(where={"id": foreign.id})
        assert kept is not None
        assert kept.scheduleIds == ["job-a", "job-b"]
        assert kept.enabledAt is not None
    finally:
        await _cleanup(user_id)
        await _cleanup(other_id)


# Taking a job off a routine races other writes to its row: the owner's
# expert can delete two jobs in parallel tool calls, or delete one while the
# owner switches the routine on again. Each test below forces the bad order
# (``_raced``): a write on a connection of its own holds the routine's row
# until the database reports every racing statement waiting behind it, so
# each has already looked at the row it is about to write.
_RACE_SECONDS = 30


@pytest.mark.asyncio(loop_scope="session")
async def test_two_deletes_of_a_routines_jobs_both_land(
    server: SpinTestServer, scheduler: MagicMock
):
    """Two deletes of a routine's jobs both land, however they interleave: the
    routine ends with no job, switched off."""
    user_id, _ = await _owner()
    try:
        routine = await _switched_on(await _routine(user_id))
        await _raced(
            routine.id,
            lambda: forget.forget_scheduled_chat(user_id, "job-a"),
            lambda: forget.forget_scheduled_chat(user_id, "job-b"),
        )

        row = await ExpertRoutine.prisma().find_unique(where={"id": routine.id})
        assert row is not None
        assert row.scheduleIds == []
        assert row.enabledAt is None
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_job_the_scheduler_drops_and_one_the_owner_deletes_both_land(
    server: SpinTestServer, scheduler: MagicMock
):
    """The scheduler's own removal (``mark_routine_unscheduled``) takes the
    same path, so it can't undo the owner's delete either."""
    user_id, _ = await _owner()
    try:
        routine = await _switched_on(await _routine(user_id))
        await _raced(
            routine.id,
            lambda: routine_jobs.mark_routine_unscheduled(routine.id, "job-a"),
            lambda: forget.forget_scheduled_chat(user_id, "job-b"),
        )

        row = await ExpertRoutine.prisma().find_unique(where={"id": routine.id})
        assert row is not None
        assert row.scheduleIds == []
        assert row.enabledAt is None
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_delete_waiting_behind_a_switch_on_leaves_its_new_jobs(
    server: SpinTestServer, scheduler: MagicMock, mocker
):
    """A delete of the old job that waits behind ``enable_routine`` finds the
    job gone once the routine's new jobs are written, and leaves the routine
    on, on its new jobs."""
    _new_jobs(scheduler, mocker, "job-c")
    user_id, _ = await _owner()
    try:
        routine = await ExpertRoutine.prisma().update(
            where={"id": (await _routine(user_id)).id},
            data={"crons": ["30 8 * * *"], "scheduleIds": ["job-a"]},
        )
        assert routine is not None
        routine = await _switched_on(routine)
        await _raced(
            routine.id,
            lambda: routines.enable_routine(user_id, None, routine.id),
            lambda: forget.forget_scheduled_chat(user_id, "job-a"),
        )

        row = await ExpertRoutine.prisma().find_unique(where={"id": routine.id})
        assert row is not None
        assert row.scheduleIds == ["job-c"]
        assert row.enabledAt is not None
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_is_switched_on_even_when_its_pause_cannot_be_ended(
    server: SpinTestServer, scheduler: MagicMock, mocker, caplog
):
    """Its new jobs fire either way, so a 500 would say the switch failed;
    the paused row then ends on its next run."""
    _new_jobs(scheduler, mocker, "job-c", "job-d")
    mocker.patch.object(
        routines, "end_routine_pause", AsyncMock(side_effect=RuntimeError("db blip"))
    )
    user_id, _ = await _owner()
    try:
        routine = await _routine(user_id)

        with caplog.at_level(logging.WARNING, logger=routines.logger.name):
            switched_on = await routines.enable_routine(user_id, None, routine.id)

        assert switched_on.enabled is True
        row = await ExpertRoutine.prisma().find_unique(where={"id": routine.id})
        assert row is not None and row.scheduleIds == ["job-c", "job-d"]
        assert "Could not end the pause of switched-on routine" in caplog.text
    finally:
        await _cleanup(user_id)


async def _switched_on(routine: ExpertRoutine) -> ExpertRoutine:
    switched_on = await ExpertRoutine.prisma().update(
        where={"id": routine.id}, data={"enabledAt": datetime.now(timezone.utc)}
    )
    assert switched_on is not None
    return switched_on


async def _raced(
    routine_id: str, *writes: Callable[[], Coroutine[Any, Any, object]]
) -> None:
    """Start each write once those before it wait behind the routine's held
    row, then let the row go and wait for them all to land, in that order."""
    started: list[asyncio.Task] = []
    try:
        async with _row_held(routine_id) as holder:
            for write in writes:
                started.append(asyncio.create_task(write()))
                await _until_waiting(holder, len(started))
    finally:
        # Awaited even when no race was forced, so none runs on into the
        # tests after this one.
        landed = await asyncio.wait_for(
            asyncio.gather(*started, return_exceptions=True), timeout=_RACE_SECONDS
        )
    assert [error for error in landed if isinstance(error, BaseException)] == []


@asynccontextmanager
async def _row_held(routine_id: str) -> AsyncIterator[Prisma]:
    """Hold the routine's row behind an uncommitted write, on a client of its
    own (its own engine and connection, as another pod's would be), until the
    block ends and the write commits."""
    holder = Prisma(auto_register=False, datasource={"url": db.DATABASE_URL})
    await holder.connect()
    try:
        # Longer than the waits inside it, so a test that fails says no race
        # was forced rather than that this transaction expired.
        async with holder.tx(timeout=timedelta(seconds=_RACE_SECONDS * 2)) as tx:
            await ExpertRoutine.prisma(tx).update_many(
                where={"id": routine_id}, data={"pausedByExpertArchive": False}
            )
            yield tx
    finally:
        await holder.disconnect()


async def _until_waiting(holder: Prisma, count: int) -> None:
    """Until *count* statements wait behind the holder's transaction, not just
    on some lock. Only the first waits on the holder itself: the next waits on
    the lock the first took on the row, so a statement counts when what it
    waits on leads back to the holder."""

    async def waiting() -> None:
        while True:
            # Inside a transaction, pg_stat_activity is frozen at first access
            # until the snapshot is cleared, so clear it before every look.
            await holder.execute_raw("SELECT pg_stat_clear_snapshot()")
            rows = await holder.query_raw(_WAITING_BEHIND_ME)
            if rows and rows[0]["waiting"] >= count:
                return
            await asyncio.sleep(0.05)

    try:
        await asyncio.wait_for(waiting(), timeout=_RACE_SECONDS)
    except TimeoutError:
        pytest.fail(
            f"{count} statement(s) never waited behind the held row within "
            f"{_RACE_SECONDS} s, so no race was forced"
        )


_WAITING_BEHIND_ME = """
    WITH RECURSIVE behind(pid) AS (
        SELECT pid FROM pg_stat_activity
        WHERE datname = current_database()
          AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
        UNION
        SELECT waiting.pid FROM pg_stat_activity AS waiting
        JOIN behind ON behind.pid = ANY(pg_blocking_pids(waiting.pid))
        WHERE waiting.datname = current_database()
    )
    SELECT count(*)::int AS waiting FROM behind
"""


@pytest.mark.asyncio(loop_scope="session")
async def test_a_key_naming_someone_elses_routine_is_a_follow_up(
    server: SpinTestServer, scheduler: MagicMock
):
    """Only the owner's routines are kept and listed as routines: a key that
    names another account's routine is a follow-up, which a delete clears."""
    user_id, session_id = await _owner()
    other_id, _ = await _owner()
    try:
        foreign = await _routine(other_id)
        failed = RunOutcome(failure=_DISCORD, whole_run=True)
        for _ in range(3):
            await record_scheduled_run(
                _run(
                    user_id,
                    session_id,
                    failed,
                    schedule_key=foreign.id,
                    schedule_id=foreign.id,
                )
            )
        [paused] = await list_paused_scheduled_chats(user_id)
        assert paused.routine is False

        await forget.forget_scheduled_chat(user_id, foreign.id)

        assert await list_paused_scheduled_chats(user_id) == []
    finally:
        await _cleanup(user_id)
        await _cleanup(other_id)
