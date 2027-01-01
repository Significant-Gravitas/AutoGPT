"""The runs of a team expert's routines, as the expert's team reads them.

A run's chat belongs to the member who is responsible for the routine, like every chat
belongs to someone, and the chat routes answer only them. The team reads a run here
instead: the list, and the words of one chat. Nothing here sends to a chat, follows it
live, or opens its files, its computer or the workflows it ran.

Who may read is asked on every request: a member who may work with the expert now.
Someone who only looks at the team, or manages it from outside, may not.
"""

from datetime import UTC, datetime

import prisma.models
from prisma.enums import ActivityEventCategory
from prisma.types import ActivityEventWhereInput
from pydantic import BaseModel, Field

from backend.api.features.experts.team_expert_routines import JOIN_TO_READ
from backend.api.features.experts.team_expert_writes import EXPERT_NOT_FOUND
from backend.api.features.experts.team_experts import team_standing
from backend.copilot.model import ChatSessionInfo
from backend.copilot.scheduled_chats.run_log import (
    RESULT,
    RUN_FINISHED,
    RUN_STARTED,
    RoutineRunStatus,
    runs_from_events,
)
from backend.copilot.session_permissions import is_unwatched_run
from backend.copilot.sharing.db import messages_for_readers
from backend.copilot.sharing.models import SharedChatMessagesPage
from backend.data.activity_event import ActivityEvent
from backend.data.db import query_raw_with_schema
from backend.data.expert_access import (
    ExpertAccess,
    team_expert_at_work_where,
    team_experts_where,
)
from backend.util.exceptions import NotAuthorizedError, NotFoundError

RUN_NOT_FOUND = "No such run"
# Of a result in the list. The whole of it is in the run's messages.
MAX_RESULT_SHOWN = 2_000


class TeamExpertRun(BaseModel):
    """One time a team's expert did a routine, or should have."""

    id: str
    routine_id: str
    title: str = Field(description="The routine's, as it is called now.")
    status: RoutineRunStatus
    started: bool = Field(
        description="False for one that should have run and never started: it was never "
        "a chat, and 'reason' says why. One that started stays so once its chat is "
        "deleted."
    )
    reason: str | None = Field(
        description="Why it failed or didn't run, or what it went ahead without."
    )
    started_at: datetime
    ended_at: datetime | None
    responsible_user_id: str = Field(description="Whose usage it ran on.")
    result: str | None = Field(
        description="What the expert found, in Markdown: its first "
        f"{MAX_RESULT_SHOWN:,} characters."
    )
    result_message_id: str | None = Field(
        description="Which of the run's messages 'result' begins. Null without one."
    )
    session_id: str | None = Field(
        description="What to read its messages by. Null for one that didn't run, and "
        "once its chat is deleted."
    )


class TeamExpertRunList(BaseModel):
    runs: list[TeamExpertRun]
    has_more: bool = Field(
        description="Whether there are older ones: ask with 'next_before' as 'before'."
    )
    next_before: str | None = Field(
        description="Where the next page begins, if there is one. It isn't always the "
        "last run of this one: an entry that can't be read is left out."
    )


class TeamExpertRunCount(BaseModel):
    runs: int = Field(description="As many as the list has since then.")
    did_not_run: int = Field(
        description="Those of them whose 'started' is false in the list."
    )


async def count_team_runs(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    since: datetime,
) -> TeamExpertRunCount:
    """How many runs of the expert began at *since* or later, or should have.

    Raises:
        NotFoundError: no such team or expert, or *user_id* may not see it.
        NotAuthorizedError: they aren't in the team.
    """
    await _require_reader(user_id, organization_id, team_id, expert_id)
    [counted] = await query_raw_with_schema(
        _COUNT_RUNS,
        expert_id,
        since.timestamp(),
        RUN_STARTED,
        RUN_FINISHED,
        model=TeamExpertRunCount,
    )
    return counted


# The entries `_listed` finds, without those the list can't read, and of them those
# that `_has_started` says no to.
_COUNT_RUNS = """
    SELECT COUNT(*)::int AS runs,
        (COUNT(*) FILTER (WHERE "eventType" = $4))::int AS did_not_run
    FROM {schema_prefix}"ActivityEvent"
    WHERE "expertId" = $1
      AND "createdAt" >= (to_timestamp($2::float8) AT TIME ZONE 'UTC')
      AND "category" = 'RUN'
      AND ("eventType" = $3 OR ("eventType" = $4 AND "sessionId" IS NULL))
      AND "objectId" IS NOT NULL
      AND "data"->>'turn_id' IS NOT NULL
"""


async def list_team_runs(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    *,
    routine_id: str | None = None,
    before: str | None = None,
    limit: int = 20,
) -> TeamExpertRunList:
    """The expert's runs, newest first; those of one routine, or older than the run
    *before*, if given.

    Raises:
        NotFoundError: no such team or expert, or *user_id* may not see it.
        NotAuthorizedError: they aren't in the team.
    """
    await _require_reader(user_id, organization_id, team_id, expert_id)
    where = _listed(expert_id)
    if routine_id is not None:
        where["objectId"] = routine_id
    # Only from a run of this list: from any other it would start anywhere in it.
    if before is not None and not await prisma.models.ActivityEvent.prisma().count(
        where={"AND": [{"id": before}, where]}
    ):
        return TeamExpertRunList(runs=[], has_more=False, next_before=None)
    rows = await prisma.models.ActivityEvent.prisma().find_many(
        where=where,
        order=[{"createdAt": "desc"}, {"id": "desc"}],
        take=limit + 1,
        **({"cursor": {"id": before}, "skip": 1} if before else {}),
    )
    firsts = [ActivityEvent.from_db(row) for row in rows[:limit]]
    has_more = len(rows) > limit
    return TeamExpertRunList(
        runs=await _runs(expert_id, firsts),
        has_more=has_more,
        next_before=firsts[-1].id if has_more else None,
    )


async def get_team_run(
    user_id: str, organization_id: str, team_id: str, expert_id: str, run_id: str
) -> TeamExpertRun:
    """One run, as the list has it.

    Raises:
        NotFoundError: the list has no such run, for whatever reason: in the same words
            also when *user_id* may not see the team or the expert.
        NotAuthorizedError: as for the list, they only look at the team.
    """
    try:
        await _require_reader(user_id, organization_id, team_id, expert_id)
    except NotFoundError:
        raise NotFoundError(RUN_NOT_FOUND) from None
    row = await prisma.models.ActivityEvent.prisma().find_first(
        where={"AND": [{"id": run_id}, _listed(expert_id)]}
    )
    runs = await _runs(expert_id, [ActivityEvent.from_db(row)]) if row else []
    if not runs:
        raise NotFoundError(RUN_NOT_FOUND)
    return runs[0]


async def read_team_run(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    session_id: str,
    *,
    limit: int = 50,
    before_sequence: int | None = None,
) -> SharedChatMessagesPage:
    """What was said and done in one run, oldest first, without what only its owner
    and the platform see.

    Raises:
        NotFoundError: as for the list, or the expert has no such run. Any other chat
            with it is one of these.
        NotAuthorizedError: they aren't in the team.
    """
    await _require_reader(user_id, organization_id, team_id, expert_id)
    chat = await prisma.models.ChatSession.prisma().find_first(
        where={"id": session_id, "expertId": expert_id, "archivedAt": None}
    )
    if chat is None or not is_unwatched_run(ChatSessionInfo.from_db(chat)):
        raise NotFoundError(RUN_NOT_FOUND)
    page = await messages_for_readers(
        session_id, limit=limit, before_sequence=before_sequence
    )
    if page is None:
        raise NotFoundError(RUN_NOT_FOUND)
    return page


def _listed(expert_id: str) -> ActivityEventWhereInput:
    """One entry for each run of the expert: its start, or its end if it never started.
    `_COUNT_RUNS` counts the same ones: change both together."""
    return {
        "expertId": expert_id,
        "category": ActivityEventCategory.RUN,
        "OR": [
            {"eventType": RUN_STARTED},
            {"eventType": RUN_FINISHED, "sessionId": None},
        ],
    }


def _has_started(first: ActivityEvent) -> bool:
    """By a run's first entry (`_listed`), which stays as it was when its chat goes."""
    return first.event_type == RUN_STARTED


async def _require_reader(
    user_id: str, organization_id: str, team_id: str, expert_id: str
) -> None:
    standing = await team_standing(user_id, organization_id, team_id)
    if standing.access is ExpertAccess.VIEW:
        raise NotAuthorizedError(JOIN_TO_READ)
    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            **team_experts_where(standing),
            **team_expert_at_work_where(user_id),
        }
    )
    if expert is None:
        raise NotFoundError(EXPERT_NOT_FOUND)


async def _runs(expert_id: str, firsts: list[ActivityEvent]) -> list[TeamExpertRun]:
    """The runs that *firsts* are the first entries of, in their order."""
    session_ids = [first.session_id for first in firsts if first.session_id]
    ended = await prisma.models.ActivityEvent.prisma().find_many(
        where={
            "sessionId": {"in": session_ids},
            "expertId": expert_id,
            "eventType": RUN_FINISHED,
        }
    )
    ends = [ActivityEvent.from_db(row) for row in ended]
    chats = await prisma.models.ChatSession.prisma().find_many(
        where={"id": {"in": session_ids}, "expertId": expert_id, "archivedAt": None}
    )
    readable = {
        chat.id for chat in chats if is_unwatched_run(ChatSessionInfo.from_db(chat))
    }
    results = await _results([end for end in ends if end.session_id in readable])
    routines = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"id": {"in": [f.object_id for f in firsts if f.object_id]}}
    )
    titles = {routine.id: routine.title for routine in routines}
    logged = runs_from_events([*firsts, *ends], now=datetime.now(UTC))
    by_turn = {run.turn_id: run for run in logged}
    runs: list[TeamExpertRun] = []
    for first in firsts:
        run = by_turn.get(str(first.data.get("turn_id")))
        if run is None or first.object_id is None:
            continue
        result = results.get(run.turn_id)
        runs.append(
            TeamExpertRun(
                id=first.id,
                routine_id=first.object_id,
                title=titles.get(first.object_id) or first.title,
                status=run.status,
                started=_has_started(first),
                reason=run.reason,
                started_at=run.started_at,
                ended_at=run.ended_at,
                responsible_user_id=first.user_id,
                result=result.content[:MAX_RESULT_SHOWN] if result else None,
                result_message_id=result.id if result else None,
                session_id=first.session_id if first.session_id in readable else None,
            )
        )
    return runs


class _Result(BaseModel):
    id: str
    content: str


async def _results(ends: list[ActivityEvent]) -> dict[str, _Result]:
    """The message in which each run wrote what it found, by its turn."""
    messages = {
        message_id: end
        for end in ends
        if isinstance(message_id := end.data.get(RESULT), str)
    }
    rows = await prisma.models.ChatMessage.prisma().find_many(
        where={"id": {"in": list(messages)}}
    )
    return {
        str(messages[row.id].data.get("turn_id")): _Result(
            id=row.id, content=row.content
        )
        for row in rows
        if row.content and row.sessionId == messages[row.id].session_id
    }
