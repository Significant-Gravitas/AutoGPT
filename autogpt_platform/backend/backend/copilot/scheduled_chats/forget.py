"""Dropping a scheduled chat's failure streak once its owner deletes it or
switches it off, and withdrawing its pause alert; ending a routine's pause
once it is switched on again, telling its thread as Resume does, and taking a
deleted job off its routine.

Apart from ``service`` and ``alerts`` so the routines layer and the copilot's
own tools can call it: both reach the copilot's tools, and the tools reach the
routines layer.
"""

import logging

from prisma.models import ExpertRoutine, ScheduledChatStreak
from prisma.types import ExpertRoutineWhereInput

from backend.api.features.experts.routine_jobs import take_job_off_routine
from backend.copilot.scheduled_chats.failure_notices import resumed_notice
from backend.copilot.scheduled_chats.notices import post_notice
from backend.data.alerts import resolve_alert_condition

logger = logging.getLogger(__name__)


def alert_key(schedule_key: str) -> str:
    return f"scheduled_chat:{schedule_key}"


async def resolve_alert(user_id: str, schedule_key: str) -> None:
    """Withdraw the chat's pause alert. Best effort: one left open only means
    an email about a chat that runs again."""
    try:
        await resolve_alert_condition(user_id, alert_key(schedule_key))
    except Exception:
        logger.warning(
            "Could not resolve the alert for scheduled chat %s",
            schedule_key,
            exc_info=True,
        )


def owned_routines(user_id: str) -> ExpertRoutineWhereInput:
    """The account's own routines and its experts'. A streak's key is the
    owner's routine only if it names one of these. ``routine_jobs._BY_OWNER``
    says the same in SQL, so a change here belongs there too."""
    return {"OR": [{"userId": user_id}, {"Expert": {"is": {"ownerUserId": user_id}}}]}


async def forget_scheduled_chat(user_id: str, schedule_key: str) -> None:
    """Drop the streak of a follow-up its owner deleted. Kept, a paused one
    would stay listed as paused and under Needs you, with a Resume that says
    it runs again, and its alert could still email about it.

    A routine's streak is left alone: its paused jobs outlive any one
    schedule id, and a streak dropped from under them would stop the routine
    without a word. A deleted job of a routine is dropped from the routine
    instead (``_drop_routine_job``)."""
    if await ExpertRoutine.prisma().find_first(
        where={"id": schedule_key, **owned_routines(user_id)}
    ):
        return
    if await _drop_routine_job(user_id, schedule_key):
        return
    await ScheduledChatStreak.prisma().delete_many(
        where={"userId": user_id, "scheduleKey": schedule_key}
    )
    await resolve_alert(user_id, schedule_key)


async def _drop_routine_job(user_id: str, schedule_id: str) -> bool:
    """Take a deleted job off the routine that ran it, and say whether one
    did. The Scheduled page lists a routine's jobs and deletes them one at a
    time; left in the row, a routine with none left would still read as on,
    to its expert too, and never run again. So, as when the scheduler drops a
    job itself (``mark_routine_unscheduled``), the routine is switched off
    once it has no job left, and forgotten as a switched-off one is."""
    changed = await take_job_off_routine(schedule_id, owner_id=user_id)
    for routine in changed:
        if not routine.schedule_ids:
            await forget_routine(user_id, routine.id)
    return bool(changed)


async def end_routine_pause(user_id: str, routine_id: str) -> None:
    """A routine switched on again runs on new jobs, which fire whatever its
    failure streak says, so a pause it left is over, as Resume ends one. Kept,
    it would stay listed as paused, under Needs you, until a run cleared it,
    and its alert could still email that the routine had stopped. Its thread
    is told too, as Resume tells it, or the last card there would still say it
    stopped and offer to resume it. A streak that only told its owner stays:
    the next run decides it."""
    paused = await ScheduledChatStreak.prisma().find_first(
        where={
            "userId": user_id,
            "scheduleKey": routine_id,
            "NOT": [{"pausedAt": None}],
        }
    )
    if paused is None:
        return
    # Told first, as Resume tells it, so whoever finds the pause over finds it
    # told. The note's id is the streak's: a Resume racing this one tells it
    # once between them.
    await tell_resumed(user_id, routine_id, paused)
    # Only while it is still paused: a Resume that got there first ended the
    # pause, and withdrew its alert, itself.
    ended = await ScheduledChatStreak.prisma().delete_many(
        where={"id": paused.id, "NOT": [{"pausedAt": None}]}
    )
    if ended:
        await resolve_alert(user_id, routine_id)


async def tell_resumed(
    user_id: str, schedule_key: str, streak: ScheduledChatStreak
) -> None:
    """Say in the chat's thread, below the card that said it stopped, that the
    pause *streak* recorded is over. Best effort: the chat runs again either
    way. The note's id is the streak's, so a second telling writes nothing."""
    if streak.sessionId is None:
        return
    try:
        await post_notice(
            resumed_notice(title=streak.title, streak_id=streak.id),
            user_id=user_id,
            schedule_key=schedule_key,
            title=streak.title,
            session_id=streak.sessionId,
            expert_id=None,
        )
    except Exception:
        logger.warning(
            "Could not post the resumed note for scheduled chat %s",
            schedule_key,
            exc_info=True,
        )


async def forget_routine(user_id: str, routine_id: str) -> None:
    """Its jobs are deleted as it is switched off, and switching it on again
    makes new ones that fire. Kept, a paused one would stay listed as paused,
    with a Resume that says it runs again, and its alert could still email
    about it."""
    await ScheduledChatStreak.prisma().delete_many(
        where={"userId": user_id, "scheduleKey": routine_id}
    )
    await resolve_alert(user_id, routine_id)
