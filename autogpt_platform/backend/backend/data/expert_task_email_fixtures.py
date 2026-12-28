"""Rows for tests of Otto's task email against the real database: a task that
entered a state some minutes ago, the way the keeper records it. One that
needs the person waits on an approval card parked then."""

from datetime import datetime, timedelta
from uuid import uuid4

from prisma.enums import ExpertTaskStatus
from prisma.models import (
    ExpertTask,
    ExpertTaskEvent,
    ExpertTaskLink,
    PendingHumanReview,
)

from backend.data import expert_tasks
from backend.data.expert_task_email_sql import EMAIL_SENT
from backend.data.expert_task_emails import TaskEmailWindow
from backend.data.expert_task_fixtures import new_chat, task_draft
from backend.data.expert_task_models import (
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskLinkDraft,
    ExpertTaskResult,
)
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson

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
    """A task that entered *status* the given minutes before *now*; one that
    needs the person waits on an approval card parked then."""
    chat = session_id or await new_chat(user_id, expert_id)
    task = await expert_tasks.create_expert_task(
        task_draft(
            user_id, chat, origin_ref=origin_ref, expert_id=expert_id, title=title
        )
    )
    await enter(task.id, user_id, status, waiting_on=waiting_on, result=result)
    if status == ExpertTaskStatus.NEEDS_YOU:
        await park_card(task.id, user_id)
    await move_back(task.id, now - timedelta(minutes=entered_minutes_ago))
    return task.id


async def enter(
    task_id: str,
    user_id: str,
    status: ExpertTaskStatus,
    *,
    waiting_on: str | None = None,
    result: ExpertTaskResult | None = None,
    ask: str | None = None,
    item: str | None = None,
) -> None:
    """Move the task to *status* now, with the events level 1 writes:
    ``status_changed``, and ``needs_you`` (naming the kind of *ask* and its
    *item*) or ``finished`` with it."""
    task = await expert_tasks.get_expert_task(task_id, user_id)
    if task is None:
        raise ValueError(f"No task {task_id}")
    events = [
        ExpertTaskEventDraft(
            kind="status_changed",
            data={"from": task.status.value, "to": status.value},
        )
    ]
    if status == ExpertTaskStatus.NEEDS_YOU:
        events.append(asked(waiting_on, ask, item))
    elif status == ExpertTaskStatus.DONE:
        events.append(ExpertTaskEventDraft(kind="finished"))
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(status=status, waiting_on=waiting_on, result=result),
        events=events,
    )


async def park_card(task_id: str, user_id: str) -> str:
    """An approval card parked now in the task's chat and linked to the task,
    waiting for an answer. Returns its review id."""
    task = await expert_tasks.get_expert_task(task_id, user_id)
    if task is None:
        raise ValueError(f"No task {task_id}")
    call_id = f"call-{uuid4().hex[:12]}"
    review_id = f"review-{call_id}"
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    await PendingHumanReview.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            "nodeExecId": review_id,
            "userId": user_id,
            "chatSessionId": task.session_id,
            "payload": SafeJson({"tool": "send_email", "tool_call_id": call_id}),
        }
    )
    await expert_tasks.link_task(
        task_id,
        user_id,
        ExpertTaskLinkDraft(
            kind="approval", ref_id=review_id, tool_call_id=call_id, state="waiting"
        ),
    )
    return review_id


async def ask_again(task_id: str, user_id: str, waiting_on: str) -> None:
    """Another card parked on a task that needs the person, written as level 1
    writes it: no new status, the new words and a ``needs_you`` event, now."""
    await park_card(task_id, user_id)
    task = await expert_tasks.get_expert_task(task_id, user_id)
    if task is None:
        raise ValueError(f"No task {task_id}")
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(waiting_on=waiting_on),
        events=[asked(waiting_on, "approval")],
    )


async def move_back(task_id: str, at: datetime) -> None:
    """Date the task, every event of it and every link of it at *at*."""
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"createdAt": at, "updatedAt": at}
    )
    await ExpertTaskEvent.prisma().update_many(
        where={"taskId": task_id}, data={"createdAt": at}
    )
    await ExpertTaskLink.prisma().update_many(
        where={"taskId": task_id}, data={"createdAt": at}
    )


def asked(
    waiting_on: str | None, ask: str | None, item: str | None = None
) -> ExpertTaskEventDraft:
    """The ``needs_you`` entry level 1 logs for an ask."""
    data = {"waiting_on": waiting_on, "ask": ask, "item": item}
    return ExpertTaskEventDraft(
        kind="needs_you", data={key: value for key, value in data.items() if value}
    )


async def record_sent(
    user_id: str, task_id: str, email_id: str, status: ExpertTaskStatus
) -> None:
    """The record a task email with id *email_id* leaves on a task it told
    about, as ``record_task_emails_sent`` writes it."""
    await ExpertTaskEvent.prisma().create(
        data={
            "taskId": task_id,
            "userId": user_id,
            "kind": EMAIL_SENT,
            "data": SafeJson(
                {"items": [], "status": status.value, "email_id": email_id}
            ),
        }
    )
