"""Rows for tests of Otto's task email against the real database: a task that
entered a state some minutes ago, the way the keeper records it."""

from datetime import datetime, timedelta

from prisma.enums import ExpertTaskStatus
from prisma.models import ExpertTask, ExpertTaskEvent

from backend.data import expert_tasks
from backend.data.expert_task_emails import TaskEmailWindow
from backend.data.expert_task_fixtures import new_chat, task_draft
from backend.data.expert_task_models import (
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskResult,
)

QUIET = timedelta(minutes=10)
MAX_WAIT = timedelta(minutes=30)
LOOKBACK = timedelta(hours=48)


def window(now: datetime) -> TaskEmailWindow:
    return TaskEmailWindow.at(now, quiet=QUIET, max_wait=MAX_WAIT, lookback=LOOKBACK)


async def task_in(
    user_id: str,
    status: ExpertTaskStatus,
    *,
    now: datetime,
    entered_minutes_ago: float = 30,
    waiting_on: str | None = None,
    result: ExpertTaskResult | None = None,
    title: str = "Plan the trip",
    session_id: str | None = None,
    expert_id: str | None = None,
    origin_ref: str = "call-1",
) -> str:
    """A task that entered *status* the given minutes before *now*."""
    chat = session_id or await new_chat(user_id, expert_id)
    task = await expert_tasks.create_expert_task(
        task_draft(
            user_id, chat, origin_ref=origin_ref, expert_id=expert_id, title=title
        )
    )
    await enter(task.id, user_id, status, waiting_on=waiting_on, result=result)
    await move_back(task.id, now - timedelta(minutes=entered_minutes_ago))
    return task.id


async def enter(
    task_id: str,
    user_id: str,
    status: ExpertTaskStatus,
    *,
    waiting_on: str | None = None,
    result: ExpertTaskResult | None = None,
) -> None:
    """Move the task to *status* with its ``status_changed`` event, now."""
    task = await expert_tasks.get_expert_task(task_id, user_id)
    if task is None:
        raise ValueError(f"No task {task_id}")
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(status=status, waiting_on=waiting_on, result=result),
        events=[
            ExpertTaskEventDraft(
                kind="status_changed",
                data={"from": task.status.value, "to": status.value},
            )
        ],
    )


async def ask_again(task_id: str, user_id: str, waiting_on: str) -> None:
    """A task that needs the person, now for something else, written as
    level 1 writes it: no new status, a ``needs_you`` event, now."""
    task = await expert_tasks.get_expert_task(task_id, user_id)
    if task is None:
        raise ValueError(f"No task {task_id}")
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(waiting_on=waiting_on),
        events=[
            ExpertTaskEventDraft(kind="needs_you", data={"waiting_on": waiting_on})
        ],
    )


async def move_back(task_id: str, at: datetime) -> None:
    """Date the task and every event of it at *at*."""
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"createdAt": at, "updatedAt": at}
    )
    await ExpertTaskEvent.prisma().update_many(
        where={"taskId": task_id}, data={"createdAt": at}
    )
