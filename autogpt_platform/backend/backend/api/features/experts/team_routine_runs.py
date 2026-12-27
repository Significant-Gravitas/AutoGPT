"""The runs of a team expert's routines: which are due, and what one needs first.

A routine's row says when it runs next. `claim_due_team_routines`, asked once a
minute, moves that time on and answers whose turn it is, in one update each, so two
that ask at once never start the same run.

What a run needs is asked afresh for each, as nobody watches one: a routine is set up
once and runs for months, while roles, plans and approvals change. A "not now" skips
the run and changes nothing, so the routine goes on once the reason is gone.

Whether the responsible person's usage in the organization covers the run is asked by
whoever starts it (`backend.copilot.turn_queue.turn_refusal`).
"""

import logging
from datetime import UTC, datetime, timedelta
from typing import Literal

import prisma.models
from prisma import Json
from prisma.enums import OwnerType
from prisma.types import ExpertRoutineUpdateManyMutationInput
from pydantic import BaseModel

from backend.api.features.experts.team_expert_models import TeamExpertRoutine
from backend.api.features.orgs.rollout import team_expert_chats_enabled
from backend.copilot.constants import (
    COPILOT_ERROR_PREFIX,
    COPILOT_RETRYABLE_ERROR_PREFIX,
    COPILOT_SYSTEM_PREFIX,
)
from backend.copilot.model import ChatSessionMetadata
from backend.copilot.scheduled_chats.forget import forget_routine
from backend.copilot.scheduled_chats.run_log import RESULT, RUN_FINISHED
from backend.data.activity_event import ActivityEvent
from backend.data.expert_access import team_expert_at_work_where, team_expert_standing
from backend.util.cron import validate_cron

logger = logging.getLogger(__name__)

# A run missed while nothing asked still happens, once, unless it is older.
LATEST = timedelta(hours=6)
# One that runs a single time and couldn't yet is tried again this often till then.
TRY_AGAIN = timedelta(hours=1)
# Enough of the last result to compare with. The whole text is in its chat.
MAX_LAST_RESULT = 8_000

NotNow = Literal[
    # It was switched off, removed, or is one that ran its only time.
    "off",
    # Whoever was responsible has no account any more.
    "nobody_responsible",
    # Organizations or approvals aren't on for them, or that can't be read.
    "chats_off",
    # They left the team or the organization, or don't manage its experts now.
    "not_a_manager",
    # The expert is archived, or its team or organization is gone.
    "expert_gone",
    "expert_paused",
]


class TeamRoutineRun(BaseModel):
    """A run that may start: the expert's, for *user_id*, who is responsible."""

    routine_id: str
    expert_id: str
    organization_id: str
    team_id: str
    user_id: str
    title: str
    prompt: str
    last_result: str | None = None


class TeamRoutineCheck(BaseModel):
    """The run, or why there is none now."""

    run: TeamRoutineRun | None = None
    not_now: NotNow | None = None


def next_run(
    crons: list[str],
    run_at: datetime | None,
    timezone: str,
    *,
    after: datetime | None = None,
) -> datetime | None:
    """When a routine with these times runs next: the first of them after *after*,
    now without it. None for one that runs a single time, when that has passed."""
    after = after or datetime.now(UTC)
    if run_at is not None:
        return run_at if run_at > after else None
    times = [
        validate_cron(cron, timezone).get_next_fire_time(None, after) for cron in crons
    ]
    return min((at.astimezone(UTC) for at in times if at is not None), default=None)


async def claim_due_team_routines(limit: int) -> list[str]:
    """The ids of the routines that are to start a run now, at most *limit*, the
    longest due first. Each is the caller's alone: its next time has moved on."""
    now = datetime.now(UTC)
    rows = await prisma.models.ExpertRoutine.prisma().find_many(
        where={
            "NOT": [{"enabledAt": None}],
            "firedAt": None,
            "Expert": {"is": {"ownerType": OwnerType.TEAM}},
            "OR": [{"nextRunAt": None}, {"nextRunAt": {"lte": now}}],
        },
        order={"nextRunAt": "asc"},
        take=limit,
    )
    due = []
    for row in rows:
        try:
            if await _claimed(row, now):
                due.append(row.id)
        except Exception:
            # One whose times can't be read must not hold up the others.
            logger.exception(f"Could not claim routine #{row.id} of a team's expert")
    return due


async def _claimed(row: prisma.models.ExpertRoutine, now: datetime) -> bool:
    """Move the row's next time on, and say whether this call is to start a run."""
    was_due = row.nextRunAt
    data: ExpertRoutineUpdateManyMutationInput = {}
    if row.runAt is None:
        data["nextRunAt"] = next_run(row.crons, None, row.timezone or "UTC", after=now)
    elif was_due is None:
        # Switched on before the row said when: at its time, or at the next check.
        data["nextRunAt"] = max(row.runAt, now)
    elif now - row.runAt <= LATEST:
        # Its only run hasn't started until `team_routine_started` says so.
        data["nextRunAt"] = now + TRY_AGAIN
    else:
        data["nextRunAt"], data["firedAt"] = None, now
    moved = await prisma.models.ExpertRoutine.prisma().update_many(
        where={
            "id": row.id,
            "nextRunAt": was_due,
            "firedAt": None,
            "NOT": [{"enabledAt": None}],
        },
        data=data,
    )
    if not moved or was_due is None:
        return False
    return now - (row.runAt or was_due) <= LATEST


async def team_routine_started(routine_id: str) -> None:
    """A run of it has started: one that runs a single time is done with it."""
    await prisma.models.ExpertRoutine.prisma().update_many(
        where={"id": routine_id, "NOT": [{"runAt": None}]},
        data={"firedAt": datetime.now(UTC), "nextRunAt": None},
    )


async def team_routine_result(session_id: str) -> str | None:
    """The id of the message that is the run's result: the last thing the expert
    wrote in it. Asked as the run ends, before a workflow it started answers there."""
    rows = await prisma.models.ChatMessage.prisma().find_many(
        where={"sessionId": session_id, "role": "assistant"},
        order={"sequence": "desc"},
        take=20,
    )
    for row in rows:
        text = (row.content or "").strip()
        if text and not text.startswith(_NOT_ITS_WORDS):
            return row.id
    return None


# Rows the platform writes as the assistant: a pause, an error, a note.
_NOT_ITS_WORDS = (
    COPILOT_SYSTEM_PREFIX,
    COPILOT_ERROR_PREFIX,
    COPILOT_RETRYABLE_ERROR_PREFIX,
)


async def forget_failures(routine: prisma.models.ExpertRoutine) -> None:
    """The runs *routine* failed for whoever was responsible for it as it was read
    count no longer, and nor does the pause they led to. Best effort, once the change
    that ends them is made."""
    if routine.responsibleUserId is None:
        return
    try:
        await forget_routine(routine.responsibleUserId, routine.id)
    except Exception:
        logger.warning(
            f"Could not clear the failures of routine #{routine.id}", exc_info=True
        )


async def _last_result(routine_id: str) -> str | None:
    """What its last run that worked wrote. None once the account it ran for is
    erased, which takes the run's chat and log along."""
    run = await prisma.models.ActivityEvent.prisma().find_first(
        where={
            "objectId": routine_id,
            "eventType": RUN_FINISHED,
            "data": {"path": ["status"], "equals": Json("succeeded")},
        },
        order={"createdAt": "desc"},
    )
    message_id = ActivityEvent.from_db(run).data.get(RESULT) if run else None
    if not isinstance(message_id, str):
        return None
    message = await prisma.models.ChatMessage.prisma().find_unique(
        where={"id": message_id}, include={"Session": True}
    )
    if message is None or message.Session is None:
        return None
    chat = ChatSessionMetadata.model_validate(message.Session.metadata or {})
    if chat.team_routine_id != routine_id:
        return None
    return (message.content or "")[:MAX_LAST_RESULT] or None


async def team_routine_to_run(routine_id: str) -> TeamRoutineCheck:
    """The routine as it may run now. One of a person's own expert is never found."""
    row = await prisma.models.ExpertRoutine.prisma().find_unique(
        where={"id": routine_id}, include={"Expert": True}
    )
    expert = row.Expert if row else None
    if row is None or expert is None or expert.ownerType != OwnerType.TEAM:
        return _not_now(routine_id, "off")
    if not TeamExpertRoutine.of(row).enabled:
        return _not_now(routine_id, "off")
    if row.responsibleUserId is None:
        return _not_now(routine_id, "nobody_responsible")
    if not await team_expert_chats_enabled(row.responsibleUserId):
        return _not_now(routine_id, "chats_off")
    if expert.organizationId is None or expert.teamId is None:
        return _not_now(routine_id, "expert_gone")
    standing = await team_expert_standing(
        row.responsibleUserId, expert.organizationId, expert.teamId
    )
    if standing is None or not standing.may_manage:
        return _not_now(routine_id, "not_a_manager")
    # Read by the rule every start of work with it is read by, a chat's included.
    at_work = await prisma.models.Expert.prisma().find_first(
        where={"id": expert.id, **team_expert_at_work_where(row.responsibleUserId)}
    )
    if at_work is None:
        return _not_now(routine_id, "expert_gone")
    if at_work.schedulesPausedAt is not None:
        return _not_now(routine_id, "expert_paused")
    return TeamRoutineCheck(
        run=TeamRoutineRun(
            routine_id=row.id,
            expert_id=expert.id,
            organization_id=expert.organizationId,
            team_id=expert.teamId,
            user_id=row.responsibleUserId,
            title=row.title,
            prompt=row.prompt,
            last_result=await _last_result(row.id),
        )
    )


def _not_now(routine_id: str, reason: NotNow) -> TeamRoutineCheck:
    logger.info(f"Routine #{routine_id} of a team's expert doesn't run now: {reason}")
    return TeamRoutineCheck(not_now=reason)
