"""What a person does to a task from Home or its card: skip it for now, mark
its result seen, stop tracking it. Each is one versioned write with its event;
a write that loses to another writer reads the task again and tries once
more. Every function reads and writes only the user's own task."""

from collections.abc import Callable
from datetime import UTC, datetime

from fastapi import HTTPException
from prisma.enums import ExpertTaskStatus

from backend.data import expert_tasks
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
)

# What a write does to the task as last read; None writes nothing.
TaskWrite = Callable[
    [ExpertTask], tuple[ExpertTaskChanges, list[ExpertTaskEventDraft]] | None
]
_ATTEMPTS = 3


async def own_task(user_id: str, task_id: str) -> ExpertTask:
    """The user's task, or 404: another user's task reads as missing."""
    task = await expert_tasks.get_expert_task(task_id, user_id)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return task


async def write_task(user_id: str, task_id: str, change: TaskWrite) -> ExpertTask:
    """Apply *change* to the task as it stands now, with the version check."""
    for _ in range(_ATTEMPTS):
        task = await own_task(user_id, task_id)
        planned = change(task)
        if planned is None:
            return task
        changes, events = planned
        written = await expert_tasks.update_expert_task(
            task_id,
            user_id,
            expected_version=task.version,
            changes=changes,
            events=events,
        )
        if written is not None:
            return written
    raise HTTPException(
        status_code=409, detail="The task changed while saving. Try again."
    )


async def skip_task(user_id: str, task_id: str) -> ExpertTask:
    """Send the task's card to the back of Home. It still waits: nothing
    about the task changes but the mark, and its next turn clears it."""

    def skip(task: ExpertTask):
        if not task.is_open:
            raise HTTPException(
                status_code=409, detail="Only a task that is still open can be skipped."
            )
        return (
            ExpertTaskChanges(skipped_at=datetime.now(UTC)),
            [ExpertTaskEventDraft(kind="skipped", data={"status": task.status.value})],
        )

    return await write_task(user_id, task_id, skip)


async def mark_task_seen(user_id: str, task_id: str) -> ExpertTask:
    """The customer has seen the task's result: it is no longer new on Home.
    Only a finished task has a result to see; for any other this writes
    nothing, so its result is new on Home when it comes."""

    def see(task: ExpertTask):
        if task.status != ExpertTaskStatus.DONE or task.seen_at is not None:
            return None
        return (
            ExpertTaskChanges(seen_at=datetime.now(UTC)),
            [ExpertTaskEventDraft(kind="seen", data={"status": task.status.value})],
        )

    return await write_task(user_id, task_id, see)


async def stop_tracking(user_id: str, task_id: str) -> ExpertTask:
    """Turn the task back into a plain chat: cancelled, off Home. The chat and
    everything in it stay as they are. A task already closed is left alone."""

    def untrack(task: ExpertTask):
        if not task.is_open:
            return None
        return (
            ExpertTaskChanges(
                status=ExpertTaskStatus.CANCELLED, finished_at=datetime.now(UTC)
            ),
            [
                ExpertTaskEventDraft(
                    kind="cancelled",
                    data={"reason": "untracked", "from": task.status.value},
                )
            ],
        )

    return await write_task(user_id, task_id, untrack)
