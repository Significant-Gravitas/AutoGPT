"""Rows for tests of tasks against the real database: a user, a chat, a task.

Connects this process's Prisma client when it is not connected yet, so a test
needs no ``server`` fixture. Deleting the user removes everything it owns.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatSession, Expert, ExpertTask, User

from backend.data import db, expert_tasks
from backend.data.expert_task_models import ExpertTaskDraft, ExpertTaskStep


@asynccontextmanager
async def task_user() -> AsyncIterator[str]:
    """A fresh user, deleted with everything it owns afterwards."""
    if not db.is_connected():
        await db.connect()
    user_id = str(uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"{user_id}@example.invalid"}
    )
    try:
        yield user_id
    finally:
        await User.prisma().delete_many(where={"id": user_id})


async def new_chat(
    user_id: str, expert_id: str | None = None, *, title: str | None = None
) -> str:
    """A chat of the user's; *title* is the one its first message gave it."""
    row = await ChatSession.prisma().create(
        data={
            "userId": user_id,
            **({"expertId": expert_id} if expert_id else {}),
            **({"title": title} if title else {}),
        }
    )
    return row.id


async def new_expert(user_id: str) -> str:
    row = await Expert.prisma().create(
        data={
            "ownerUserId": user_id,
            "name": "Scout",
            "role": "Research",
            "identity": "Finds things out.",
        }
    )
    return row.id


async def new_task(
    draft: ExpertTaskDraft, status: ExpertTaskStatus = ExpertTaskStatus.WORKING
) -> str:
    """The draft saved as a task in *status*."""
    task = await expert_tasks.create_expert_task(draft)
    await ExpertTask.prisma().update(where={"id": task.id}, data={"status": status})
    return task.id


def task_draft(
    user_id: str,
    session_id: str,
    *,
    origin_ref: str = "call-1",
    origin: ExpertTaskOrigin = ExpertTaskOrigin.TODO_LIST,
    steps: tuple[str, ...] = ("Find flights", "Book the hotel"),
    **fields: object,
) -> ExpertTaskDraft:
    return ExpertTaskDraft.model_validate(
        {
            "user_id": user_id,
            "session_id": session_id,
            "origin": origin,
            "origin_ref": origin_ref,
            "title": "Plan the trip",
            "steps": [ExpertTaskStep(name=name) for name in steps],
            **fields,
        }
    )
