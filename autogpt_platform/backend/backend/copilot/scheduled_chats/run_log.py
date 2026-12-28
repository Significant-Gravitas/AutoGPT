"""Each run of a routine, as its owner reads it: running, succeeded or failed,
and why it failed.

The copilot executor logs a run twice in the activity log, once as it starts
and once as it ends, both keyed by the turn. A run that started and never
logged an end is running, until it is too old to be: then it stopped without
saying how, and reads as failed.

The reason never quotes a tool's error, which can carry the user's data; it
says what kind of thing went wrong, as the failure notices do.
"""

from datetime import datetime, timedelta, timezone
from typing import Literal

import prisma.enums
import prisma.models
from pydantic import BaseModel

from backend.copilot.active_turns import MAX_TURN_LIFETIME_SECONDS
from backend.copilot.scheduled_chats.failure_notices import provider_name
from backend.copilot.scheduled_chats.outcomes import RunFailure, RunOutcome
from backend.data.activity_event import ActivityEvent, ActivityEventDraft

RUN_STARTED = "routine.run.started"
RUN_FINISHED = "routine.run.finished"
# In a finished run's data, for a team expert's routine: the id of the message that
# is its result.
RESULT = "result_message_id"
# The platform's bound on one turn, which its credit holds also expire on: a
# run older than this with no end logged stopped without one (a worker that
# died, say). The end is logged in the turn's own cleanup, so a run inside it
# reads as running.
_RUNNING_AT_MOST = timedelta(seconds=MAX_TURN_LIFETIME_SECONDS)
STOPPED_UNSEEN = "It stopped before it finished."

RoutineRunStatus = Literal["running", "succeeded", "failed"]


class RoutineRun(BaseModel):
    turn_id: str
    status: RoutineRunStatus
    # Why it failed, or what it went ahead without; None for a clean run.
    reason: str | None = None
    # The chat the run went to.
    session_id: str | None = None
    started_at: datetime
    ended_at: datetime | None = None


def started_event(
    *,
    routine_id: str,
    turn_id: str,
    session_id: str,
    title: str,
    # Given for a team expert's routine, whose team finds its runs by it.
    team_expert_id: str | None = None,
) -> ActivityEventDraft:
    return ActivityEventDraft(
        expert_id=team_expert_id,
        category="RUN",
        event_type=RUN_STARTED,
        title=title,
        session_id=session_id,
        object_id=routine_id,
        data={"turn_id": turn_id},
    )


def finished_event(
    *,
    routine_id: str,
    turn_id: str,
    # None for one that never started.
    session_id: str | None,
    title: str,
    status: RoutineRunStatus,
    reason: str | None,
    result_message_id: str | None = None,
    team_expert_id: str | None = None,
) -> ActivityEventDraft:
    data = {"turn_id": turn_id, "status": status, "reason": reason}
    if result_message_id is not None:
        data[RESULT] = result_message_id
    return ActivityEventDraft(
        expert_id=team_expert_id,
        category="RUN",
        event_type=RUN_FINISHED,
        title=title,
        session_id=session_id,
        object_id=routine_id,
        data=data,
    )


def run_result(
    outcome: RunOutcome, *, cancelled: bool, usage_limit: bool, team: bool = False
) -> tuple[RoutineRunStatus, str | None]:
    """How a finished run reads. *usage_limit* is a run the account's own
    allowance stopped or never let start. *team* is one a whole team reads, where
    the account is another person's."""
    if cancelled:
        return "failed", "It was stopped before it finished."
    if usage_limit:
        whose = "The usage it runs on was used up." if team else None
        return "failed", whose or "Your usage limit was reached."
    if outcome.neutral:
        return "failed", "Something went wrong on our side."
    failure = outcome.failure
    if failure is None:
        return "succeeded", None
    if outcome.whole_run:
        return "failed", _failed_because(failure)
    return "succeeded", _went_ahead_without(failure)


def _failed_because(failure: RunFailure) -> str:
    if failure.kind == "connection" and failure.provider:
        name = provider_name(failure.provider)
        return f"It couldn't use {name}: the connection is missing or was refused."
    if failure.kind == "connection":
        return "A connection it needs is missing or was refused."
    if failure.kind == "chat_link":
        where = provider_name(failure.provider) if failure.provider else "a chat"
        return f"It couldn't post to {where}: none is linked to your account."
    if failure.key == "turn:max_turns_exhausted":
        return "It hit the step limit one run may use."
    if failure.kind == "budget":
        return "It hit the spending limit one run may use."
    return "One of its steps failed. Open the chat to see the error."


def _went_ahead_without(failure: RunFailure) -> str:
    if failure.kind == "connection" and failure.provider:
        return f"It went ahead without {provider_name(failure.provider)}."
    if failure.kind == "connection":
        return "It went ahead without one of its connections."
    if failure.kind == "chat_link":
        return "It went ahead without posting."
    return "One step failed; the rest went ahead."


async def list_routine_runs(
    user_id: str, routine_id: str, limit: int = 10
) -> list[RoutineRun]:
    """The routine's latest runs, newest first. The caller checks that the
    routine is the user's; the rows are scoped to the user as well."""
    rows = await prisma.models.ActivityEvent.prisma().find_many(
        where={
            "userId": user_id,
            "category": prisma.enums.ActivityEventCategory.RUN,
            "objectId": routine_id,
            "eventType": {"in": [RUN_STARTED, RUN_FINISHED]},
        },
        order={"createdAt": "desc"},
        # Each run is two rows.
        take=limit * 2,
    )
    events = [ActivityEvent.from_db(row) for row in rows]
    return runs_from_events(events, now=datetime.now(timezone.utc))[:limit]


def runs_from_events(events: list[ActivityEvent], *, now: datetime) -> list[RoutineRun]:
    """Pair each run's start with its end, newest first. An end whose start
    fell off the page still counts, from the end's own time."""
    starts: dict[str, ActivityEvent] = {}
    ends: dict[str, ActivityEvent] = {}
    for event in events:
        turn_id = event.data.get("turn_id")
        if not isinstance(turn_id, str):
            continue
        bucket = starts if event.event_type == RUN_STARTED else ends
        bucket.setdefault(turn_id, event)
    runs = [
        _run(turn_id, starts.get(turn_id, end), end, now)
        for turn_id, end in ends.items()
    ] + [
        _run(turn_id, start, None, now)
        for turn_id, start in starts.items()
        if turn_id not in ends
    ]
    return sorted(runs, key=lambda run: run.started_at, reverse=True)


def _run(
    turn_id: str,
    first: ActivityEvent,
    end: ActivityEvent | None,
    now: datetime,
) -> RoutineRun:
    """*first* is the run's start, or its end when the start is not loaded."""
    if end is None:
        stale = now - first.created_at > _RUNNING_AT_MOST
        return RoutineRun(
            turn_id=turn_id,
            status="failed" if stale else "running",
            reason=STOPPED_UNSEEN if stale else None,
            session_id=first.session_id,
            started_at=first.created_at,
        )
    status = end.data.get("status")
    reason = end.data.get("reason")
    return RoutineRun(
        turn_id=turn_id,
        status=status if status in ("succeeded", "failed") else "failed",
        reason=reason if isinstance(reason, str) else None,
        session_id=end.session_id or first.session_id,
        started_at=first.created_at,
        ended_at=end.created_at,
    )
