"""The task email's events (SECRT-3924): the email really sent, once per task
it told, and the app opened from one of its links. The same rules as
``task_analytics``: sent only for an account in a tasks group, and never
customer content."""

from datetime import datetime

from prisma.enums import ExpertTaskOrigin

from backend.copilot.tasks.card_link import TaskEmailLink
from backend.copilot.tasks.gating import TasksGroup
from backend.data.expert_task_models import ExpertTask
from backend.data.notifications import TaskEmailKind
from backend.util.posthog_events import PostHogEvent
from backend.util.product_analytics import track
from backend.util.task_event_properties import (
    group_properties,
    owner_properties,
    task_properties,
)


def track_expert_task_email_sent(
    *,
    user_id: str,
    group: TasksGroup,
    task_id: str,
    expert_id: str | None,
    origin: ExpertTaskOrigin | None,
    kind: TaskEmailKind,
    email_id: str,
    tasks_in_email: int,
    position: int,
    listed: bool,
    sent_at: datetime | None = None,
) -> None:
    """One task an email that was really sent told the person about.
    *position* is its 0-based place in the email, most urgent first; a task
    past the listed few is only counted, not *listed*. *sent_at* is the
    email's own time, so a redelivery on a later day is the same event."""
    track(
        user_id,
        PostHogEvent.EXPERT_TASK_EMAIL_SENT,
        {
            "task_id": task_id,
            **owner_properties(expert_id),
            "origin": origin.value.lower() if origin else None,
            "kind": kind,
            "email_id": email_id,
            "tasks_in_email": tasks_in_email,
            "position": position,
            "listed": listed,
            **group_properties(group),
        },
        dedup_key=f"{email_id}:{task_id}",
        timestamp=sent_at,
    )


def track_expert_task_email_opened(
    *,
    user_id: str,
    group: TasksGroup,
    task: ExpertTask | None,
    email_id: str,
    link: TaskEmailLink,
) -> None:
    """The person opened the app from a task email: a task's own link, or
    the button to Home (no task)."""
    about = task_properties(task, group) if task else group_properties(group)
    track(
        user_id,
        PostHogEvent.EXPERT_TASK_EMAIL_OPENED,
        {
            **about,
            "email_id": email_id,
            "link": link,
            "opened": "task" if task else "home",
        },
        dedup_key=f"{email_id}:{task.id if task else 'home'}",
    )
