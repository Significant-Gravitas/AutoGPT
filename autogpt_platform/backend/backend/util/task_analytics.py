"""The task events (SECRT-3924): one typed sender per event, on top of
``product_analytics.track``.

Each event carries the task's id, its owner (an Expert, or Otto), how it
started and the group tasks are on through for the account (``tasks_group``:
"on" is the ``expert-tasks-test`` arm, which also adds the
``$feature/expert-tasks-test`` property PostHog experiments read; "flag" is
the ``expert-tasks`` flag). Every sender asks ``analytics_group`` first and
sends nothing without a group, so an account with tasks off never sends a
task event, and with no PostHog key nothing is read at all.

Never customer content: every property is an id, an enum, a count, a number
of seconds or a boolean. A task's title, steps, standing and waiting lines,
result summary, file names, next-step words and Expert names stay out, and
a value read from the event log is kept only when it is one of the known
words (``one_of``). The task email's events are in ``task_email_analytics``;
``tracking-plan.md`` lists each event.
"""

import asyncio
import logging
from datetime import datetime
from typing import Any, Literal, TypeVar, get_args

from backend.copilot.tasks.gating import TasksGroup, tasks_group
from backend.data.experiments import EXPERT_TASKS_ON_ARM, Experiment
from backend.data.expert_task_models import (
    NEXT_STEP_REF_PREFIX,
    AnswerSurface,
    ExpertTask,
    ExpertTaskResult,
)
from backend.util import posthog_client
from backend.util.posthog_events import PostHogEvent
from backend.util.product_analytics import track

logger = logging.getLogger(__name__)

W = TypeVar("W", bound=str)

# The group read rides on turns, writes, requests and the email consumer:
# past this it reads as no group, and nothing is sent.
GROUP_READ_TIMEOUT_S = 1.0

TEST_ARM_PROPERTY = f"$feature/{Experiment.EXPERT_TASKS.value}"

TaskAnswerSurface = Literal[AnswerSurface, "other"]
TaskWaitingFor = Literal["question", "approval", "sign_in", "unconfirmed", "paused"]
TaskFinishReason = Literal[
    "all_steps_done", "jev_finished", "jev_steps_done", "llm_finished"
]
TaskStuckReason = Literal["failed", "action_failed"]
TaskCancelReason = Literal["archived", "untracked", "reassigned", "expert_reset"]
TaskAnswerDecision = Literal["approved", "declined", "mixed", "replied"]

SURFACES: tuple[AnswerSurface, ...] = get_args(AnswerSurface)
WAITING_FOR: tuple[TaskWaitingFor, ...] = get_args(TaskWaitingFor)
FINISH_REASONS: tuple[TaskFinishReason, ...] = get_args(TaskFinishReason)
STUCK_REASONS: tuple[TaskStuckReason, ...] = get_args(TaskStuckReason)
CANCEL_REASONS: tuple[TaskCancelReason, ...] = get_args(TaskCancelReason)


async def analytics_group(user_id: str) -> TasksGroup | None:
    """The group to send the account's task events with: the one gate every
    sender asks first. None, so nothing is sent, with no PostHog key (then
    nothing is read), with tasks off for the account, or when the read fails
    or takes longer than ``GROUP_READ_TIMEOUT_S``. Never raises."""
    if posthog_client.get_posthog_client() is None:
        return None
    try:
        async with asyncio.timeout(GROUP_READ_TIMEOUT_S):
            return await tasks_group(user_id)
    except Exception:
        logger.warning("Could not read the tasks group; no task events", exc_info=True)
        return None


def one_of(value: object, known: tuple[W, ...]) -> W | Literal["other"]:
    """*value* when it is one of the *known* words, else "other": a word read
    from storage never reaches an event as free text."""
    return next((word for word in known if word == value), "other")


def group_properties(group: TasksGroup) -> dict[str, Any]:
    """The group, and the test arm PostHog experiments read for the "on" arm."""
    properties: dict[str, Any] = {"tasks_group": group}
    if group == "on":
        properties[TEST_ARM_PROPERTY] = EXPERT_TASKS_ON_ARM
    return properties


def owner_properties(expert_id: str | None) -> dict[str, Any]:
    return {"expert_id": expert_id, "owner": "expert" if expert_id else "otto"}


def task_properties(task: ExpertTask, group: TasksGroup) -> dict[str, Any]:
    """What every event about one task carries."""
    return {
        "task_id": task.id,
        **owner_properties(task.expert_id),
        "origin": task.origin.value.lower(),
        "status": task.status.value.lower(),
        "chat_session_id": task.session_id,
        **group_properties(group),
    }


def track_expert_task_created(*, task: ExpertTask, group: TasksGroup) -> None:
    via = "next_step" if task.origin_ref.startswith(NEXT_STEP_REF_PREFIX) else None
    _send(
        task,
        group,
        PostHogEvent.EXPERT_TASK_CREATED,
        {"via": via, "steps_total": len(task.steps)},
        dedup_key=f"{task.id}:created",
        timestamp=task.created_at,
    )


def track_expert_task_waiting_started(
    *,
    task: ExpertTask,
    group: TasksGroup,
    waiting_for: TaskWaitingFor | Literal["other"],
    new_ask: bool,
) -> None:
    _send(
        task,
        group,
        PostHogEvent.EXPERT_TASK_WAITING_STARTED,
        {"waiting_for": waiting_for, "new_ask": new_ask},
        dedup_key=f"{task.id}:{task.version}:needs_you",
        timestamp=task.updated_at,
    )


def track_expert_task_question_answered(
    *, task: ExpertTask, group: TasksGroup, surface: TaskAnswerSurface
) -> None:
    """The customer answered the question the task waited on, in its chat or on Home."""
    _send(
        task,
        group,
        PostHogEvent.EXPERT_TASK_ANSWERED,
        {
            "answer_kind": "question",
            "surface": surface,
            "decision": "replied",
            "seconds_from_start": _seconds(task.created_at, task.updated_at),
        },
        dedup_key=f"{task.id}:{task.version}:answered",
        timestamp=task.updated_at,
    )


def track_expert_task_approvals_answered(
    *,
    task: ExpertTask,
    group: TasksGroup,
    surface: TaskAnswerSurface,
    approved: int,
    declined: int,
    answered_at: datetime,
    dedup_key: str,
) -> None:
    """The task's approval cards answered in one request."""
    decision: TaskAnswerDecision = (
        "mixed" if approved and declined else "approved" if approved else "declined"
    )
    _send(
        task,
        group,
        PostHogEvent.EXPERT_TASK_ANSWERED,
        {
            "answer_kind": "approval",
            "surface": surface,
            "decision": decision,
            "approved": approved,
            "declined": declined,
            "seconds_from_start": _seconds(task.created_at, answered_at),
        },
        dedup_key=dedup_key,
    )


def track_expert_task_finished(
    *,
    task: ExpertTask,
    group: TasksGroup,
    reason: TaskFinishReason | Literal["other"],
    decided_by_level: int | None,
) -> None:
    result = task.result or ExpertTaskResult()
    _send(
        task,
        group,
        PostHogEvent.EXPERT_TASK_FINISHED,
        {
            "seconds_from_start": _seconds(
                task.created_at, task.finished_at or task.updated_at
            ),
            **_step_counts(task),
            "files": len(result.files),
            "sent": result.sent,
            "not_sent": result.not_sent,
            "failed": result.failed,
            "unconfirmed": result.unconfirmed,
            "reason": reason,
            "decided_by_level": decided_by_level,
        },
        dedup_key=f"{task.id}:{task.version}:finished",
        timestamp=task.updated_at,
    )


def track_expert_task_stuck(
    *, task: ExpertTask, group: TasksGroup, reason: TaskStuckReason | Literal["other"]
) -> None:
    _send(
        task,
        group,
        PostHogEvent.EXPERT_TASK_STUCK,
        {"reason": reason, **_step_counts(task)},
        dedup_key=f"{task.id}:{task.version}:stuck",
        timestamp=task.updated_at,
    )


def track_expert_task_cancelled(
    *,
    task: ExpertTask,
    group: TasksGroup,
    reason: TaskCancelReason | Literal["other"],
    from_status: str | None,
) -> None:
    _send(
        task,
        group,
        PostHogEvent.EXPERT_TASK_CANCELLED,
        {
            "reason": reason,
            "from_status": from_status,
            "seconds_from_start": _seconds(task.created_at, task.updated_at),
        },
        dedup_key=f"{task.id}:{task.version}:cancelled",
        timestamp=task.updated_at,
    )


def track_expert_task_next_step_offered(
    *, task: ExpertTask, group: TasksGroup, is_recurring: bool
) -> None:
    _send(
        task,
        group,
        PostHogEvent.EXPERT_TASK_NEXT_STEP_OFFERED,
        {"is_recurring": is_recurring},
        dedup_key=f"{task.id}:{task.version}:next_step_offered",
        timestamp=task.updated_at,
    )


def track_expert_task_next_step_accepted(
    *,
    task: ExpertTask,
    group: TasksGroup,
    is_recurring: bool,
    surface: TaskAnswerSurface,
) -> None:
    _send(
        task,
        group,
        PostHogEvent.EXPERT_TASK_NEXT_STEP_ACCEPTED,
        {"is_recurring": is_recurring, "surface": surface},
        dedup_key=f"{task.id}:{task.version}:next_step_accepted",
        timestamp=task.updated_at,
    )


def _send(
    task: ExpertTask,
    group: TasksGroup,
    event: PostHogEvent,
    properties: dict[str, Any],
    *,
    dedup_key: str,
    timestamp: datetime | None = None,
) -> None:
    track(
        task.user_id,
        event,
        {**task_properties(task, group), **properties},
        dedup_key=dedup_key,
        timestamp=timestamp,
    )


def _step_counts(task: ExpertTask) -> dict[str, int]:
    return {
        "steps_total": len(task.steps),
        "steps_done": sum(step.state == "done" for step in task.steps),
    }


def _seconds(start: datetime, end: datetime) -> int:
    return max(0, int((end - start).total_seconds()))
