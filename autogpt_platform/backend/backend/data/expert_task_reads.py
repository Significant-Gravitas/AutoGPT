"""Bulk reads behind the tasks API and Home: the links of many tasks, the chats
they live in, why closed ones closed, when repeats delivered, the messages
they started from, the finished and scheduled lists and the receipt's
counts. One query each, whatever the number of tasks, and only ever the
named user's rows. Home's reads also keep only the tasks of the workspace in
view (``expert_task_scope``). The REST server reads these directly; nothing
in the executor needs them."""

from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import prisma.models
from prisma.enums import ExpertTaskStatus
from prisma.types import (
    ChatSessionWhereInput,
    ExpertTaskEventWhereInput,
    ExpertTaskWhereInput,
)
from pydantic import BaseModel, Field, ValidationError

from backend.copilot.model import PendingQuestion
from backend.copilot.tasks.words import GETTING_STARTED
from backend.data.db import query_raw_with_schema
from backend.data.expert_task_email_sql import PERSON_WROTE
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskEvent,
    ExpertTaskLink,
)
from backend.data.expert_task_scope import (
    TaskScope,
    chat_in_scope,
    scope_params,
    scope_sql,
    task_in_scope,
)

CLOSE_EVENT_KINDS = ("cancelled", "reassigned")
# An Expert's opening question cancelled with its placeholder title and no
# start message: closed quietly (level 1's ``setup_closed``), or stopped or
# given to someone else before any work. It was never work, so the receipt
# does not count it as a task.
_CLOSED_PLACEHOLDER: ExpertTaskWhereInput = {
    "status": ExpertTaskStatus.CANCELLED,
    "title": GETTING_STARTED,
    "startMessageId": None,
}
ASKING_TEXT_ROWS = 12
"""The Expert's newest rows read for what a question is about. One more is
read to tell whether it wrote more than that."""
ASKING_TEXT_ROW_CHARS = 4_000
"""Each row read up to this many characters: past it, a card that shows it
cannot show all of it anyway. One more is read to tell whether it was cut."""
# The text the Expert wrote since the person last wrote in each chat: the
# turn that asked the chat's question (a question stays open until the
# person writes). $1 chats, $2 user, $3 characters per row, $4 rows, and
# the workspace: $5 to $7 (``scope_sql``).
_ASKING_TEXTS = f"""
SELECT s.id AS session_id, a.content
FROM {{schema_prefix}}"ChatSession" s
CROSS JOIN LATERAL (
  SELECT left(r.content, $3::int) AS content, r.sequence
  FROM {{schema_prefix}}"ChatMessage" r
  WHERE r."sessionId" = s.id AND r.role = 'assistant'
    AND coalesce(r.content, '') ~ '[^[:space:]]'
    AND r.sequence > coalesce((
      SELECT max(m.sequence) FROM {{schema_prefix}}"ChatMessage" m
      WHERE m."sessionId" = s.id AND {PERSON_WROTE}), -1)
  ORDER BY r.sequence DESC
  LIMIT $4::int
) a
WHERE s.id = ANY($1::text[]) AND s."userId" = $2 AND {scope_sql("s", 5)}
ORDER BY s.id, a.sequence"""
# The rows the approval gate wrote into the chats for answered cards after a
# row of each chat: the wake that started a turn to carry them, and each held
# call's result (copilot/gate/held.py). A range of the (sessionId, sequence)
# index per chat. $1 chats, $2 user, $3 the sequence after which each is read,
# and the workspace: $4 to $6 (``scope_sql``).
_GATE_ANSWER_ROWS = f"""
SELECT c.session_id, m.sequence, m."createdAt" AS created_at,
  m.metadata->'held_call'->>'review_id' AS review_id,
  m.metadata->'held_call'->>'tool_call_id' AS tool_call_id,
  m.metadata->'held_call'->>'outcome' AS outcome
FROM unnest($1::text[], $3::int[]) AS c(session_id, after_sequence)
JOIN {{schema_prefix}}"ChatSession" s ON s.id = c.session_id
CROSS JOIN LATERAL (
  SELECT r.sequence, r."createdAt", r.metadata
  FROM {{schema_prefix}}"ChatMessage" r
  WHERE r."sessionId" = c.session_id AND r.sequence > c.after_sequence
    AND r.role = 'user'
    AND (r.metadata->'held_call' IS NOT NULL
      OR r.metadata->'held_calls_answered' IS NOT NULL)
) m
WHERE s."userId" = $2 AND {scope_sql("s", 4)}
ORDER BY c.session_id, m.sequence"""


class GateAnswerRow(BaseModel):
    """A row the approval gate wrote into a chat for answered cards: a held
    call's result, which names its card and how it ended, or the wake that
    started the turn carrying them, which names none."""

    session_id: str
    sequence: int
    """Its place in the chat, as the keeper's read point counts rows."""
    created_at: datetime
    review_id: str | None = None
    """The card a result answers; None on the wake."""
    tool_call_id: str = ""
    outcome: str | None = None
    """approved | rejected | expired | closed | unknown, on a result."""


class AskingText(BaseModel):
    """What the Expert wrote in a chat since the person last wrote there."""

    text: str
    whole: bool = True
    """False when it wrote more than was read: rows older than the newest
    ``ASKING_TEXT_ROWS``, or the end of a row past ``ASKING_TEXT_ROW_CHARS``,
    are missing from ``text``."""


class TaskChat(BaseModel):
    """What a task card needs from the chat the task lives in."""

    session_id: str
    organization_id: str | None = None
    team_id: str | None = None
    """The chat's organization and team (none: the organization's own space)."""
    expert_id: str | None
    title: str | None
    chat_status: str
    """"idle", "queued" or "running"."""
    archived: bool
    updated_at: datetime | None = None
    """When the chat last changed: every status change (a turn starting,
    ending or queued) touches it, as messages do."""
    question: str | None = None
    """The question the chat asked and still waits on, if any."""
    question_asked_at: datetime | None = None
    question_options: list[str] = Field(default_factory=list)
    """The choices that question offered; empty when it offered none."""
    question_allow_multiple: bool = False
    questions: list[str] = Field(default_factory=list)
    """Each question of the chat's open ask, as asked, when Home read them:
    an opening question card stores none on the chat, and several asked
    together are stored joined."""

    @property
    def busy(self) -> bool:
        """It runs a turn, or has one queued."""
        return self.chat_status in ("running", "queued")


async def list_links_for_tasks(
    task_ids: Sequence[str], user_id: str, scope: TaskScope | None = None
) -> dict[str, list[ExpertTaskLink]]:
    """Each task's links, oldest first, keyed by task id. Tasks that are not
    the user's, are outside *scope*, or have no links, are absent."""
    if not task_ids:
        return {}
    task: ExpertTaskWhereInput = {"userId": user_id}
    if scope is not None:
        task.update(task_in_scope(scope))
    rows = await prisma.models.ExpertTaskLink.prisma().find_many(
        where={"taskId": {"in": list(task_ids)}, "Task": {"is": task}},
        order={"createdAt": "asc"},
    )
    links: defaultdict[str, list[ExpertTaskLink]] = defaultdict(list)
    for row in rows:
        links[row.taskId].append(ExpertTaskLink.from_db(row))
    return dict(links)


async def get_gate_answer_rows(
    user_id: str, after: Mapping[str, int], scope: TaskScope | None = None
) -> dict[str, list[GateAnswerRow]]:
    """The rows the approval gate wrote for answered cards in the user's chats
    named in *after* (those in *scope*, when given), each chat's from the row
    after the sequence it maps to, in the chat's order, keyed by session id."""
    if not after:
        return {}
    session_ids = sorted(after)
    rows = await query_raw_with_schema(
        _GATE_ANSWER_ROWS,
        session_ids,
        user_id,
        [after[session_id] for session_id in session_ids],
        *scope_params(scope),
        model=_GateAnswerRead,
    )
    found: defaultdict[str, list[GateAnswerRow]] = defaultdict(list)
    for row in rows:
        found[row.session_id].append(
            GateAnswerRow(
                session_id=row.session_id,
                sequence=row.sequence,
                created_at=(
                    row.created_at
                    if row.created_at.tzinfo
                    else row.created_at.replace(tzinfo=UTC)
                ),
                review_id=row.review_id or None,
                tool_call_id=row.tool_call_id or "",
                outcome=row.outcome or None,
            )
        )
    return dict(found)


class _GateAnswerRead(BaseModel):
    session_id: str
    sequence: int
    created_at: datetime
    review_id: str | None = None
    tool_call_id: str | None = None
    outcome: str | None = None


async def get_task_chats(
    user_id: str, session_ids: Sequence[str], scope: TaskScope | None = None
) -> dict[str, TaskChat]:
    """The user's chats among *session_ids* (those in *scope*, when given),
    keyed by id; others are absent."""
    if not session_ids:
        return {}
    where: ChatSessionWhereInput = {"id": {"in": list(set(session_ids))}}
    if scope is not None:
        where.update(chat_in_scope(scope))
    rows = await prisma.models.ChatSession.prisma().find_many(
        where={**where, "userId": user_id}
    )
    return {row.id: _task_chat(row) for row in rows}


async def list_close_events(
    user_id: str, task_ids: Sequence[str]
) -> dict[str, list[ExpertTaskEvent]]:
    """Why each task closed: its ``cancelled`` and ``reassigned`` events,
    oldest first, keyed by task id. Tasks that are not the user's, or have
    none, are absent."""
    if not task_ids:
        return {}
    rows = await prisma.models.ExpertTaskEvent.prisma().find_many(
        where={
            "taskId": {"in": list(set(task_ids))},
            "userId": user_id,
            "kind": {"in": list(CLOSE_EVENT_KINDS)},
        },
        order={"seq": "asc"},
    )
    events: defaultdict[str, list[ExpertTaskEvent]] = defaultdict(list)
    for row in rows:
        events[row.taskId].append(ExpertTaskEvent.from_db(row))
    return dict(events)


async def list_status_reasons(user_id: str, task_ids: Sequence[str]) -> dict[str, str]:
    """Why each task last changed status: the reason its newest
    ``status_changed`` event gives, keyed by task id. Tasks that are not the
    user's, or whose newest one gives none, are absent."""
    if not task_ids:
        return {}
    rows = await prisma.models.ExpertTaskEvent.prisma().find_many(
        where={
            "taskId": {"in": list(set(task_ids))},
            "userId": user_id,
            "kind": "status_changed",
        },
        order={"seq": "asc"},
    )
    newest = {row.taskId: ExpertTaskEvent.from_db(row).data for row in rows}
    return {
        task_id: reason
        for task_id, data in newest.items()
        if isinstance(reason := data.get("reason"), str)
    }


async def list_deliveries(
    user_id: str,
    task_ids: Sequence[str],
    since: datetime,
    scope: TaskScope | None = None,
) -> dict[str, list[datetime]]:
    """When each task's scheduled runs delivered (its ``delivered`` events)
    since *since*, oldest first, keyed by task id: one read of the tasks'
    ranges of the ``(taskId, seq)`` index. Tasks that are not the user's, are
    outside *scope* when it is given, or have none, are absent."""
    if not task_ids:
        return {}
    where: ExpertTaskEventWhereInput = {
        "taskId": {"in": list(set(task_ids))},
        "userId": user_id,
        "kind": "delivered",
        "createdAt": {"gte": since},
    }
    if scope is not None:
        where["Task"] = {"is": task_in_scope(scope)}
    rows = await prisma.models.ExpertTaskEvent.prisma().find_many(
        where=where, order={"seq": "asc"}
    )
    delivered: defaultdict[str, list[datetime]] = defaultdict(list)
    for row in rows:
        delivered[row.taskId].append(row.createdAt)
    return dict(delivered)


async def get_start_texts(user_id: str, message_ids: Sequence[str]) -> dict[str, str]:
    """The saved text of the messages tasks started from, keyed by message id,
    as stored (server context included). Messages in chats that are not the
    user's are absent."""
    if not message_ids:
        return {}
    rows = await prisma.models.ChatMessage.prisma().find_many(
        where={
            "id": {"in": list(set(message_ids))},
            "Session": {"is": {"userId": user_id}},
        }
    )
    return {row.id: row.content or "" for row in rows}


async def get_asking_texts(
    user_id: str, session_ids: Sequence[str], scope: TaskScope | None = None
) -> dict[str, AskingText]:
    """What the Expert wrote in each of the user's chats among *session_ids*
    since the person last wrote there, oldest first, blank-line separated,
    keyed by session id; chats where it wrote nothing are absent. Each row
    is cut past ``ASKING_TEXT_ROW_CHARS``, and only the newest
    ``ASKING_TEXT_ROWS`` are read; a text missing some of what was written
    is not ``whole``. With *scope*, chats outside it are absent too."""
    if not session_ids:
        return {}
    rows = await query_raw_with_schema(
        _ASKING_TEXTS,
        sorted(set(session_ids)),
        user_id,
        ASKING_TEXT_ROW_CHARS + 1,
        ASKING_TEXT_ROWS + 1,
        *scope_params(scope),
    )
    contents: defaultdict[str, list[str]] = defaultdict(list)
    for row in rows:
        contents[row["session_id"]].append(str(row["content"]))
    return {session_id: _asking_text(parts) for session_id, parts in contents.items()}


async def list_waiting_tasks(
    user_id: str, *, scope: TaskScope, limit: int = 500
) -> list[ExpertTask]:
    """The user's tasks in *scope* that wait on them (needs you, stuck), the
    longest waiting first, so a cap drops the newest, never the oldest ask."""
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where={
            "userId": user_id,
            "status": {"in": [ExpertTaskStatus.NEEDS_YOU, ExpertTaskStatus.STUCK]},
            **task_in_scope(scope),
        },
        order=[{"lastTurnAt": "asc"}, {"createdAt": "asc"}],
        take=limit,
    )
    return [ExpertTask.from_db(row) for row in rows]


async def list_finished_tasks(
    user_id: str, *, scope: TaskScope, limit: int = 20
) -> list[ExpertTask]:
    """The user's done tasks in *scope*, the most recently finished first."""
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where={
            "userId": user_id,
            "status": ExpertTaskStatus.DONE,
            **task_in_scope(scope),
        },
        order=[{"finishedAt": "desc"}, {"updatedAt": "desc"}],
        take=limit,
    )
    return [ExpertTask.from_db(row) for row in rows]


async def count_finished_tasks(
    user_id: str, since: datetime, *, scope: TaskScope
) -> int:
    """How many of the user's tasks in *scope* finished done since *since*."""
    return await prisma.models.ExpertTask.prisma().count(
        where={
            "userId": user_id,
            "status": ExpertTaskStatus.DONE,
            "finishedAt": {"gte": since},
            **task_in_scope(scope),
        }
    )


async def count_tasks_started(
    user_id: str, since: datetime, *, scope: TaskScope
) -> int:
    """How many tasks the user's team started in *scope* since *since*, in any
    status, leaving out an opening question that closed quietly."""
    return await prisma.models.ExpertTask.prisma().count(
        where={
            "userId": user_id,
            "createdAt": {"gte": since},
            "NOT": [_CLOSED_PLACEHOLDER],
            **task_in_scope(scope),
        }
    )


async def has_tasks(user_id: str, *, scope: TaskScope) -> bool:
    """Whether the user's team has ever had a task in *scope*, of any age or
    status, leaving out an opening question that closed quietly."""
    row = await prisma.models.ExpertTask.prisma().find_first(
        where={
            "userId": user_id,
            "NOT": [_CLOSED_PLACEHOLDER],
            **task_in_scope(scope),
        }
    )
    return row is not None


async def count_scheduled_tasks(user_id: str, *, scope: TaskScope) -> int:
    """How many of the user's tasks in *scope* run on a schedule now. A task
    in an archived chat runs no more, whatever its row still says."""
    return await prisma.models.ExpertTask.prisma().count(
        where=_scheduled_where(user_id, scope)
    )


async def list_finished_since(
    user_id: str, since: datetime, *, scope: TaskScope, limit: int
) -> list[ExpertTask]:
    """The user's tasks in *scope* that finished done since *since*, newest
    first."""
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where={
            "userId": user_id,
            "status": ExpertTaskStatus.DONE,
            "finishedAt": {"gte": since},
            **task_in_scope(scope),
        },
        order=[{"finishedAt": "desc"}, {"id": "asc"}],
        take=limit,
    )
    return [ExpertTask.from_db(row) for row in rows]


async def list_scheduled_tasks(
    user_id: str, *, scope: TaskScope, limit: int
) -> list[ExpertTask]:
    """The user's tasks in *scope* that run on a schedule now, the first set
    up first."""
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where=_scheduled_where(user_id, scope),
        order=[{"createdAt": "asc"}, {"id": "asc"}],
        take=limit,
    )
    return [ExpertTask.from_db(row) for row in rows]


def _scheduled_where(user_id: str, scope: TaskScope) -> ExpertTaskWhereInput:
    return {
        "userId": user_id,
        "status": ExpertTaskStatus.SCHEDULED,
        "Session": {"is": {"archivedAt": None, **chat_in_scope(scope)}},
    }


def _asking_text(contents: list[str]) -> AskingText:
    """The rows read, oldest first, as one text: the oldest dropped when one
    more than ``ASKING_TEXT_ROWS`` was read, each cut to
    ``ASKING_TEXT_ROW_CHARS``."""
    kept = contents[-ASKING_TEXT_ROWS:]
    whole = len(kept) == len(contents) and all(
        len(content) <= ASKING_TEXT_ROW_CHARS for content in kept
    )
    text = "\n\n".join(content[:ASKING_TEXT_ROW_CHARS].strip() for content in kept)
    return AskingText(text=text, whole=whole)


def _task_chat(row: prisma.models.ChatSession) -> TaskChat:
    question = _pending_question(row.metadata)
    return TaskChat(
        session_id=row.id,
        organization_id=row.organizationId,
        team_id=row.teamId,
        expert_id=row.expertId,
        title=row.title,
        chat_status=str(row.chatStatus),
        archived=row.archivedAt is not None,
        updated_at=row.updatedAt,
        question=question.text if question else None,
        question_asked_at=question.asked_at if question else None,
        question_options=question.options if question else [],
        question_allow_multiple=question.allow_multiple if question else False,
    )


def _pending_question(metadata: Any) -> PendingQuestion | None:
    """The chat's open question, read off its metadata; None when there is
    none or it does not parse."""
    raw = metadata.get("pending_question") if isinstance(metadata, dict) else None
    if not isinstance(raw, dict):
        return None
    try:
        return PendingQuestion.model_validate(raw)
    except ValidationError:
        return None
