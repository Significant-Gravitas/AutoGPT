"""Otto's task email: from the task states due an email to the payload the
template renders.

The order is the one Home uses for the person's attention: tasks that need
them before results, and within each, the longest waiting first. The payload
lists at most a few tasks and counts the rest, so a busy day is still one short
email.
"""

from datetime import datetime

from prisma.enums import ExpertTaskStatus, NotificationType

from backend.copilot.tasks.card_link import task_card_path
from backend.copilot.tasks.words import trim_words
from backend.data.expert_task_emails import TaskEmailDue
from backend.data.notifications import (
    NotificationEventModel,
    TaskUpdateData,
    TaskUpdateItem,
)

TITLE_MAX_CHARS = 80
WAITING_ON_MAX_CHARS = 240
SUMMARY_MAX_CHARS = 280
FILES_NAMED = 3


def build_task_update(
    due: list[TaskEmailDue], *, base_url: str, max_tasks: int
) -> TaskUpdateData:
    """One email for every task state in *due*, most urgent first."""
    ordered = sorted(due, key=_urgency)
    listed, rest = ordered[:max_tasks], ordered[max_tasks:]
    waiting = sum(1 for task in rest if _needs_you(task))
    return TaskUpdateData(
        tasks=[_item(task, base_url) for task in listed],
        more_needs_you=waiting,
        more_ready=len(rest) - waiting,
        task_ids=[task.task_id for task in ordered],
    )


def task_update_event(
    user_id: str, data: TaskUpdateData
) -> NotificationEventModel[TaskUpdateData]:
    return NotificationEventModel[TaskUpdateData](
        user_id=user_id, type=NotificationType.TASK_UPDATE, data=data
    )


def _urgency(task: TaskEmailDue) -> tuple[bool, datetime, str]:
    return (not _needs_you(task), task.entered_at, task.task_id)


def _needs_you(task: TaskEmailDue) -> bool:
    return task.status is ExpertTaskStatus.NEEDS_YOU


def _item(task: TaskEmailDue, base_url: str) -> TaskUpdateItem:
    files = [file.name for file in task.result.files] if task.result else []
    summary = task.result.summary if task.result else ""
    return TaskUpdateItem(
        kind="needs_you" if _needs_you(task) else "ready",
        title=trim_words(task.title, TITLE_MAX_CHARS) or task.title,
        expert=task.expert_name,
        waiting_on=_trimmed(task.waiting_on, WAITING_ON_MAX_CHARS),
        summary=_trimmed(summary, SUMMARY_MAX_CHARS),
        files=files[:FILES_NAMED],
        more_files=max(0, len(files) - FILES_NAMED),
        url=f"{base_url.rstrip('/')}{task_card_path(task.session_id, task.task_id)}",
    )


def _trimmed(text: str | None, limit: int) -> str | None:
    if not text:
        return None
    return trim_words(text, limit) or None
