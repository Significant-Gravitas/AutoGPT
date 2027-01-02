"""The runs of a team expert's routines: which are due, and what one needs first.

A routine's row says when it runs next. `claim_due_team_routines`, asked once a
minute, moves that time on and answers whose turn it is, in one update each, so two
that ask at once never start the same run. One that is lost between here and its start
isn't made up for: the routine goes on at its next time.

What a run needs is asked afresh for each, as nobody watches one: a routine is set up
once and runs for months, while roles, plans and approvals change. A "not now" skips
the run and changes nothing, so the routine goes on once the reason is gone.

Whether the responsible person's usage in the organization covers the run is asked by
whoever starts it (`backend.copilot.turn_queue.turn_refusal`).
"""

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Literal

import prisma.models
from prisma import Json
from prisma.enums import OwnerType
from prisma.types import ExpertRoutineUpdateManyMutationInput
from pydantic import BaseModel

from backend.api.features.experts.scheduling import (
    enforce_expert_run_budget,
    short_window_used_up,
)
from backend.api.features.experts.team_expert_models import LATEST, TeamExpertRoutine
from backend.api.features.experts.team_routine_approvals import (
    approvals_of,
    never_ran,
)
from backend.api.features.orgs.rollout import team_expert_chats_enabled
from backend.copilot.active_turns import get_inflight_turn_limit
from backend.copilot.constants import (
    COPILOT_ERROR_PREFIX,
    COPILOT_RETRYABLE_ERROR_PREFIX,
    COPILOT_SYSTEM_PREFIX,
)
from backend.copilot.model import ChatSessionInfo
from backend.copilot.scheduled_chats.run_log import (
    RESULT,
    RUN_FINISHED,
    finished_event,
)
from backend.copilot.turn_queue import count_inflight_turns
from backend.copilot.unwatched_run import LastResult
from backend.data.activity_event import ActivityEvent, create_activity_event
from backend.data.db import execute_raw_with_schema, query_raw_with_schema
from backend.data.expert_access import team_expert_at_work_where, team_expert_standing
from backend.data.expert_spend import window_start
from backend.util.cron import next_run
from backend.util.exceptions import ExpertRunPausedError
from backend.util.json import SafeJson

logger = logging.getLogger(__name__)

# However its times read, a routine runs no more often than this.
SHORTEST_INTERVAL = timedelta(hours=1)
# One that runs a single time and couldn't yet is tried again this often till then.
TRY_AGAIN = timedelta(hours=1)
# As one is whose responsible person has too many chats going.
WAIT_FOR_A_CHAT = timedelta(minutes=5)
_A_MINUTE = timedelta(minutes=1)
_LEFT_OUT = uuid.UUID("5e0a3c1f-6d0b-4d39-9a5e-0c7f5d1b2e84")
ROUTINE_STOPPED = "TEAM_EXPERT_ROUTINE_STOPPED"
ROUTINE_GOES_ON = "TEAM_EXPERT_ROUTINE_GOES_ON"
# Enough of the last result to compare with. The whole text is in its chat.
MAX_LAST_RESULT = 8_000
# A run's result among its chat's last messages, which end in calls of tools and notes.
_MESSAGES_LOOKED_AT = 20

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
    # One of its credit limits is used up; the weekly one has paused it just now.
    "past_its_limits",
    # As many chats of theirs work or wait as may at once. Asked again soon.
    "too_many_chats",
    # The single time it was claimed for isn't its time any more. It waits for that.
    "has_a_new_time",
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
    # Or it runs a single time.
    repeats: bool = True
    # That time, which starting it uses up.
    run_at: datetime | None = None
    # The expert's connections it may use.
    connection_ids: list[str] = []
    last_result: LastResult | None = None


class TeamRoutineCheck(BaseModel):
    """The run, or why there is none now."""

    run: TeamRoutineRun | None = None
    not_now: NotNow | None = None


async def claim_due_team_routines(limit: int) -> list[str]:
    """The ids of the routines that are to start a run now, at most *limit*: one of
    each organization's in turn, its longest due first, so that none with many holds up
    the others. Each is the caller's alone: its next time has moved on."""
    now = datetime.now(UTC)
    in_turn = await query_raw_with_schema(
        """
        SELECT "id" FROM (
            SELECT r."id", r."nextRunAt", row_number() OVER (
                PARTITION BY e."organizationId" ORDER BY r."nextRunAt", r."id"
            ) AS place
            FROM {schema_prefix}"ExpertRoutine" r
            JOIN {schema_prefix}"Expert" e ON e."id" = r."expertId"
            WHERE e."ownerType" = 'TEAM'
              AND r."enabledAt" IS NOT NULL
              AND r."firedAt" IS NULL
              AND r."nextRunAt" <= $1::timestamp
        ) due
        ORDER BY place, "nextRunAt", "id"
        LIMIT $2
        """,
        now.replace(tzinfo=None).isoformat(),
        limit,
    )
    rows = {
        row.id: row
        for row in await prisma.models.ExpertRoutine.prisma().find_many(
            where={"id": {"in": [each["id"] for each in in_turn]}}
        )
    }
    due = []
    for row in [rows[each["id"]] for each in in_turn if each["id"] in rows]:
        try:
            if await _claimed(row, now):
                due.append(row.id)
        except Exception:
            # One whose times can't be read must not hold up the others, nor take one of
            # the places of each check.
            logger.exception(f"Could not claim routine #{row.id} of a team's expert")
            await prisma.models.ExpertRoutine.prisma().update_many(
                where={"id": row.id, "nextRunAt": row.nextRunAt},
                data={"nextRunAt": now + TRY_AGAIN},
            )
    return due


async def _claimed(row: prisma.models.ExpertRoutine, now: datetime) -> bool:
    """Move the row's next time on, and say whether this call is to start a run."""
    was_due = row.nextRunAt
    if was_due is None or was_due > now:
        return False  # Somebody changed its time just now.
    data: ExpertRoutineUpdateManyMutationInput = {}
    if row.runAt is None:
        # From the time it is a run of, not from now: a late one doesn't move the next.
        after = max(now, _time_of(row, was_due) + SHORTEST_INTERVAL - _A_MINUTE)
        data["nextRunAt"] = next_run(
            row.crons, None, row.timezone or "UTC", after=after
        )
    elif now - row.runAt <= LATEST:
        # Its only run hasn't started until `start_team_routine_once` says so.
        data["nextRunAt"] = now + TRY_AGAIN
    else:
        # Why comes first: once it's given up, nothing would try to write it again.
        await _log_never_ran(row)
        await give_up_team_routine(row.id, row.runAt)
        return False
    moved = await prisma.models.ExpertRoutine.prisma().update_many(
        where={
            "id": row.id,
            "nextRunAt": was_due,
            "firedAt": None,
            "NOT": [{"enabledAt": None}],
        },
        data=data,
    )
    return moved > 0 and now - (row.runAt or was_due) <= LATEST


def _time_of(row: prisma.models.ExpertRoutine, was_due: datetime) -> datetime:
    """Which of the routine's times the run due at *was_due* is for: that one, or the one
    before it, if it waited (`_wait_for_a_chat`)."""
    time, before = was_due, was_due - LATEST - _A_MINUTE
    while True:
        at = next_run(row.crons, None, row.timezone or "UTC", after=before)
        if at is None or at > was_due:
            return time
        time, before = at, at + _A_MINUTE


async def start_team_routine_once(routine_id: str, run_at: datetime | None) -> bool:
    """Just before the run for *run_at* is queued, None for one that repeats: whether it
    may be. One that runs a single time is done with it, so that nothing starts it
    again, also when it can't be said whether the run was queued. Another time it got
    since it was claimed is left for a run of its own."""
    if run_at is None:
        row = await prisma.models.ExpertRoutine.prisma().find_unique(
            where={"id": routine_id}
        )
        return row is not None and row.runAt is None
    done = await prisma.models.ExpertRoutine.prisma().update_many(
        where={"id": routine_id, "firedAt": None, "runAt": run_at},
        data={"firedAt": datetime.now(UTC), "nextRunAt": None},
    )
    return done > 0


async def give_up_team_routine(routine_id: str, run_at: datetime | None) -> None:
    """The run for *run_at* is left out for good: one that runs a single time is
    switched off without having run, with nobody responsible for it any more, unless it
    got another time meanwhile."""
    if run_at is None:
        return
    await execute_raw_with_schema(
        """
        UPDATE {schema_prefix}"ExpertRoutine"
        SET "enabledAt" = NULL, "nextRunAt" = NULL, "responsibleUserId" = NULL
        WHERE "id" = $1 AND "firedAt" IS NULL AND "runAt" = $2::timestamp
        """,
        routine_id,
        run_at.astimezone(UTC).replace(tzinfo=None).isoformat(),
    )


async def _log_never_ran(row: prisma.models.ExpertRoutine) -> None:
    """Keep why one that was to run a single time never did, if approvals are what it
    lacked: for the team to read, and for the routine to say (`stopped_by`). Once for
    each time it had, however often this is asked.

    Read now, as its time has passed for good: what left it out before isn't kept."""
    if row.responsibleUserId is None or row.runAt is None:
        return
    if await approvals_of(row.responsibleUserId) != "off":
        return
    expert = await prisma.models.Expert.prisma().find_unique(
        where={"id": str(row.expertId)}
    )
    if expert is None:
        return
    log_id = _never_ran_id(row.id, row.runAt)
    await create_activity_event(
        row.responsibleUserId,
        finished_event(
            routine_id=row.id,
            team_expert_id=expert.id,
            turn_id=log_id,
            session_id=None,
            title=row.title,
            status="failed",
            reason=never_ran(expert.name),
        ),
        event_id=log_id,
    )


async def never_ran_without_approvals(
    rows: list[prisma.models.ExpertRoutine],
) -> set[str]:
    """Which of these routines were to run a single time, and never did for lack of
    approvals. Not one that has got a new time since, or is on again."""
    given_up = {
        _never_ran_id(row.id, row.runAt): row.id
        for row in rows
        if row.runAt is not None and row.enabledAt is None and row.firedAt is None
    }
    if not given_up:
        return set()
    logged = await prisma.models.ActivityEvent.prisma().find_many(
        where={"id": {"in": list(given_up)}}
    )
    return {given_up[entry.id] for entry in logged}


def _never_ran_id(routine_id: str, run_at: datetime) -> str:
    """The id of the log's entry for it, which its time is part of."""
    return str(
        uuid.uuid5(
            _LEFT_OUT,
            f"{routine_id}:{run_at.astimezone(UTC).isoformat()}:approvals_off",
        )
    )


async def team_routine_not_started(routine_id: str, run_at: datetime | None) -> None:
    """The run for *run_at* was refused as it was to be queued: one that runs a single
    time is tried again, unless it got another one meanwhile."""
    if run_at is None:
        return
    await prisma.models.ExpertRoutine.prisma().update_many(
        where={"id": routine_id, "runAt": run_at, "NOT": [{"enabledAt": None}]},
        data={"firedAt": None, "nextRunAt": datetime.now(UTC) + TRY_AGAIN},
    )


async def team_routine_result(session_id: str) -> str | None:
    """The id of the message that is the run's result: the last thing the expert
    wrote in it."""
    rows = await prisma.models.ChatMessage.prisma().find_many(
        where={"sessionId": session_id, "role": "assistant"},
        order={"sequence": "desc"},
        take=_MESSAGES_LOOKED_AT,
    )
    for row in rows:
        if isinstance(row.metadata, dict) and row.metadata.get("kind"):
            continue  # posted by the platform: a workflow's result, a note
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


async def _last_result(row: prisma.models.ExpertRoutine) -> LastResult | None:
    """What its last run that worked wrote. None once the account it ran for is
    erased, which takes the run's chat and log along."""
    run = await prisma.models.ActivityEvent.prisma().find_first(
        where={
            # The log is indexed by the expert and the time.
            "expertId": row.expertId,
            "objectId": row.id,
            "eventType": RUN_FINISHED,
            "data": {"path": ["status"], "equals": Json("succeeded")},
        },
        order={"createdAt": "desc"},
    )
    message_id = ActivityEvent.from_db(run).data.get(RESULT) if run else None
    if run is None or not isinstance(message_id, str):
        return None
    message = await prisma.models.ChatMessage.prisma().find_first(
        where={
            "id": message_id,
            "sessionId": run.sessionId,
            "Session": {
                "is": {
                    "expertId": row.expertId,
                    "metadata": {"path": ["team_routine_id"], "equals": Json(row.id)},
                }
            },
        },
        include={"Session": True},
    )
    if message is None or not message.content or message.Session is None:
        return None
    chat = ChatSessionInfo.from_db(message.Session)
    return LastResult(
        text=message.content[:MAX_LAST_RESULT],
        written_at=run.createdAt,
        has_read=chat.metadata.team_routine_has_read is not False,
    )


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
    if row.runAt is not None and row.nextRunAt == row.runAt:
        # Claiming it moves its next time on, and only a new time sets it back.
        return _not_now(routine_id, "has_a_new_time")
    if row.responsibleUserId is None:
        return _not_now(routine_id, "nobody_responsible")
    if not await team_expert_chats_enabled(row.responsibleUserId):
        return _not_now(routine_id, "chats_off")
    if expert.organizationId is None or expert.teamId is None:
        return _not_now(routine_id, "expert_gone")
    standing = await team_expert_standing(
        row.responsibleUserId, expert.organizationId, expert.teamId
    )
    may_manage = standing is not None and standing.may_manage
    await _record_a_stop_or_its_end(row, expert, may_manage)
    if not may_manage:
        return _not_now(routine_id, "not_a_manager")
    # Read by the rule every start of work with it is read by, a chat's included.
    at_work = await prisma.models.Expert.prisma().find_first(
        where={"id": expert.id, **team_expert_at_work_where(row.responsibleUserId)}
    )
    if at_work is None:
        return _not_now(routine_id, "expert_gone")
    if at_work.schedulesPausedAt is not None:
        return _not_now(routine_id, "expert_paused")
    try:
        await enforce_expert_run_budget(row.responsibleUserId, expert.id)
    except ExpertRunPausedError as why:
        await _log_left_out(row, expert, str(why))
        return _not_now(routine_id, "past_its_limits")
    if await count_inflight_turns(row.responsibleUserId) >= get_inflight_turn_limit():
        await _wait_for_a_chat(row)
        return _not_now(routine_id, "too_many_chats")
    return TeamRoutineCheck(
        run=TeamRoutineRun(
            routine_id=row.id,
            expert_id=expert.id,
            organization_id=expert.organizationId,
            team_id=expert.teamId,
            user_id=row.responsibleUserId,
            title=row.title,
            prompt=row.prompt,
            repeats=row.runAt is None,
            run_at=row.runAt,
            connection_ids=row.connectionIds,
            last_result=await _last_result(row),
        )
    )


async def _log_left_out(
    row: prisma.models.ExpertRoutine, expert: prisma.models.Expert, why: str
) -> None:
    """Keep that it didn't run, for the team to read. Once for one that runs a single
    time, which is tried again, and once until the limit that is used up resets."""
    if row.runAt is not None:
        once = f"{row.id}:{row.runAt}"
    elif (past := await short_window_used_up(expert)) is not None:
        once = f"{row.id}:{past[0]}:{window_start(past[0])}"
    else:
        # The weekly one has paused it, so there is no next time before it is resumed.
        once = str(uuid.uuid4())
    turn_id = str(uuid.uuid5(_LEFT_OUT, once))
    await create_activity_event(
        str(row.responsibleUserId),
        finished_event(
            routine_id=row.id,
            team_expert_id=expert.id,
            turn_id=turn_id,
            session_id=None,
            title=row.title,
            status="failed",
            reason=f"It didn't run: {why}",
        ),
        event_id=turn_id,
    )


async def _record_a_stop_or_its_end(
    row: prisma.models.ExpertRoutine, expert: prisma.models.Expert, may_run: bool
) -> None:
    """An audit row when a run is left out because its person doesn't manage the team's
    experts any more, and one when it goes on because they do again."""
    last = await prisma.models.AuditLog.prisma().find_first(
        where={
            "entityType": "Expert",
            "entityId": expert.id,
            "action": {"in": [ROUTINE_STOPPED, ROUTINE_GOES_ON]},
            "actorUserId": str(row.responsibleUserId),
            "afterJson": {"path": ["routineId"], "equals": Json(row.id)},
            # What was before somebody switched it on is over.
            "createdAt": {"gte": row.enabledAt or row.createdAt},
        },
        order={"createdAt": "desc"},
    )
    stopped = last is not None and last.action == ROUTINE_STOPPED
    if stopped is not may_run:
        return
    await prisma.models.AuditLog.prisma().create(
        data={
            "organizationId": expert.organizationId,
            "teamId": expert.teamId,
            # Nobody acted on the routine: it is theirs that stopped, or goes on.
            "actorUserId": str(row.responsibleUserId),
            "entityType": "Expert",
            "entityId": expert.id,
            "action": ROUTINE_GOES_ON if may_run else ROUTINE_STOPPED,
            "afterJson": SafeJson({"routineId": row.id, "because": "their role"}),
        }
    )


async def _wait_for_a_chat(row: prisma.models.ExpertRoutine) -> None:
    """Have it claimed again soon, unless it is due before that anyway, its time is too
    long past or it got another one meanwhile. It starts late then, and no chat is made
    for it meanwhile."""
    now = datetime.now(UTC)
    if row.runAt is None:
        time = next_run(row.crons, None, row.timezone or "UTC", after=now - LATEST)
        if time is None or time > now:
            return
    soon = now + WAIT_FOR_A_CHAT
    if row.nextRunAt is None or row.nextRunAt <= soon:
        return
    await prisma.models.ExpertRoutine.prisma().update_many(
        where={"id": row.id, "runAt": row.runAt, "nextRunAt": row.nextRunAt},
        data={"nextRunAt": soon},
    )


def _not_now(routine_id: str, reason: NotNow) -> TeamRoutineCheck:
    logger.info(f"Routine #{routine_id} of a team's expert doesn't run now: {reason}")
    return TeamRoutineCheck(not_now=reason)
