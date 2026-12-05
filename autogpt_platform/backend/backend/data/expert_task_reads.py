"""Bulk reads behind the tasks API and Home: the links of many tasks, the chats
they live in, and the finished list. One query each, whatever the number of
tasks, and only ever the named user's rows. The REST server reads these
directly; nothing in the executor needs them."""

from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from typing import Any

import prisma.models
from prisma.enums import ExpertTaskStatus
from prisma.types import ExpertTaskWhereInput
from pydantic import BaseModel, ValidationError

from backend.data.expert_task_models import ExpertTask, ExpertTaskLink


class TaskChat(BaseModel):
    """What a task card needs from the chat the task lives in."""

    session_id: str
    expert_id: str | None
    title: str | None
    chat_status: str
    """"idle", "queued" or "running"."""
    archived: bool
    question: str | None = None
    """The question the chat asked and still waits on, if any."""
    question_asked_at: datetime | None = None


async def list_links_for_tasks(
    task_ids: Sequence[str], user_id: str
) -> dict[str, list[ExpertTaskLink]]:
    """Each task's links, oldest first, keyed by task id. Tasks that are not
    the user's, or have no links, are absent."""
    if not task_ids:
        return {}
    rows = await prisma.models.ExpertTaskLink.prisma().find_many(
        where={"taskId": {"in": list(task_ids)}, "Task": {"is": {"userId": user_id}}},
        order={"createdAt": "asc"},
    )
    links: defaultdict[str, list[ExpertTaskLink]] = defaultdict(list)
    for row in rows:
        links[row.taskId].append(ExpertTaskLink.from_db(row))
    return dict(links)


async def get_task_chats(
    user_id: str, session_ids: Sequence[str]
) -> dict[str, TaskChat]:
    """The user's chats among *session_ids*, keyed by id; others are absent."""
    if not session_ids:
        return {}
    rows = await prisma.models.ChatSession.prisma().find_many(
        where={"id": {"in": list(set(session_ids))}, "userId": user_id}
    )
    return {row.id: _task_chat(row) for row in rows}


async def list_waiting_tasks(user_id: str, *, limit: int = 500) -> list[ExpertTask]:
    """The user's tasks that wait on them (needs you, stuck), the longest
    waiting first, so a cap drops the newest, never the oldest ask."""
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where={
            "userId": user_id,
            "status": {"in": [ExpertTaskStatus.NEEDS_YOU, ExpertTaskStatus.STUCK]},
        },
        order=[{"lastTurnAt": "asc"}, {"createdAt": "asc"}],
        take=limit,
    )
    return [ExpertTask.from_db(row) for row in rows]


async def list_finished_tasks(user_id: str, *, limit: int = 20) -> list[ExpertTask]:
    """The user's done tasks, the most recently finished first."""
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where={"userId": user_id, "status": ExpertTaskStatus.DONE},
        order=[{"finishedAt": "desc"}, {"updatedAt": "desc"}],
        take=limit,
    )
    return [ExpertTask.from_db(row) for row in rows]


async def count_finished_tasks(user_id: str, since: datetime) -> int:
    """How many of the user's tasks finished done since *since*."""
    return await prisma.models.ExpertTask.prisma().count(
        where={
            "userId": user_id,
            "status": ExpertTaskStatus.DONE,
            "finishedAt": {"gte": since},
        }
    )


async def count_tasks_started(user_id: str, since: datetime) -> int:
    """How many tasks the user's team started since *since*, in any status."""
    return await prisma.models.ExpertTask.prisma().count(
        where={"userId": user_id, "createdAt": {"gte": since}}
    )


async def has_tasks(user_id: str) -> bool:
    """Whether the user's team has ever had a task, of any age or status."""
    row = await prisma.models.ExpertTask.prisma().find_first(where={"userId": user_id})
    return row is not None


async def count_scheduled_tasks(user_id: str) -> int:
    """How many of the user's tasks run on a schedule now. A task in an
    archived chat runs no more, whatever its row still says."""
    return await prisma.models.ExpertTask.prisma().count(
        where=_scheduled_where(user_id)
    )


async def list_finished_since(
    user_id: str, since: datetime, *, limit: int
) -> list[ExpertTask]:
    """The user's tasks that finished done since *since*, newest first."""
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where={
            "userId": user_id,
            "status": ExpertTaskStatus.DONE,
            "finishedAt": {"gte": since},
        },
        order=[{"finishedAt": "desc"}, {"id": "asc"}],
        take=limit,
    )
    return [ExpertTask.from_db(row) for row in rows]


async def list_scheduled_tasks(user_id: str, *, limit: int) -> list[ExpertTask]:
    """The user's tasks that run on a schedule now, the first set up first."""
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where=_scheduled_where(user_id),
        order=[{"createdAt": "asc"}, {"id": "asc"}],
        take=limit,
    )
    return [ExpertTask.from_db(row) for row in rows]


def _scheduled_where(user_id: str) -> ExpertTaskWhereInput:
    return {
        "userId": user_id,
        "status": ExpertTaskStatus.SCHEDULED,
        "Session": {"is": {"archivedAt": None}},
    }


def _task_chat(row: prisma.models.ChatSession) -> TaskChat:
    question = _pending_question(row.metadata)
    return TaskChat(
        session_id=row.id,
        expert_id=row.expertId,
        title=row.title,
        chat_status=str(row.chatStatus),
        archived=row.archivedAt is not None,
        question=question.text if question else None,
        question_asked_at=question.asked_at if question else None,
    )


class _PendingQuestion(BaseModel):
    text: str
    asked_at: datetime


def _pending_question(metadata: Any) -> _PendingQuestion | None:
    """The chat's open question, read off its metadata; None when there is
    none or it does not parse."""
    raw = metadata.get("pending_question") if isinstance(metadata, dict) else None
    if not isinstance(raw, dict):
        return None
    try:
        return _PendingQuestion.model_validate(raw)
    except ValidationError:
        return None
