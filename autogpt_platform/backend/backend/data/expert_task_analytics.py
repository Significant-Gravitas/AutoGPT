"""Task events from the task's own event log, once its write is in.

``expert_tasks`` calls ``send_written_events`` after the transaction that
wrote a task's events commits, with the task as written. So an event is sent
once per real occurrence, whoever the writer is (the keeper, the tasks API,
the next-step tool, an Expert's reset): a write that lost the version check,
was rolled back, or found the task already created writes no event row, and
sends nothing. Each sent kind appears at most once in a write, so
``(task, version, kind)`` names it.

Mapped: ``created``, ``needs_you`` (waiting started: entering NEEDS_YOU, or
a new ask while it waits, which level 1 marks ``new_ask``), ``answered`` for a
question (in the chat, or on Home as level 1 marks it; an approval answer is
sent by the review service, which knows where it was given), ``finished``, ``stuck``, ``cancelled``,
``next_step_offered`` and ``next_step_accepted``. The rest are not sent:
``skipped`` is the browser's ``home_task_card_skipped``, and ``email_sent``
is sent when the email really goes.

Nothing is read with no PostHog key, and nothing is sent for an account in
no tasks group (``analytics_group``). Never raises.
"""

import logging
from collections.abc import Callable, Sequence

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.gating import TasksGroup
from backend.data.expert_task_models import (
    QUESTION_ASK,
    ExpertTask,
    ExpertTaskEventDraft,
)
from backend.util import task_analytics as events

logger = logging.getLogger(__name__)
_STATUSES = tuple(status.value for status in ExpertTaskStatus)

Written = Sequence[ExpertTaskEventDraft]
_Sender = Callable[[ExpertTask, TasksGroup, ExpertTaskEventDraft, Written], None]


async def send_written_events(task: ExpertTask, written: Written) -> None:
    """Send the events of one committed write of *task* (as written)."""
    sendable = [event for event in written if _is_sent(event, written)]
    if not sendable:
        return
    try:
        group = await events.analytics_group(task.user_id)
        if group is None:
            return
        for event in sendable:
            _SENDERS[event.kind](task, group, event, written)
    except Exception:
        logger.warning(f"Task {task.id[:8]}: its events were not sent", exc_info=True)


def _is_sent(event: ExpertTaskEventDraft, written: Written) -> bool:
    if event.kind == "answered":
        return event.data.get("kind") == QUESTION_ASK
    if event.kind == "needs_you":
        # New words for a wait that asks nothing new (one of two cards
        # answered) are for the email alone.
        return _entered(written, ExpertTaskStatus.NEEDS_YOU) is not None or (
            event.data.get("new_ask") is True
        )
    return event.kind in _SENDERS


def _created(
    task: ExpertTask, group: TasksGroup, _: ExpertTaskEventDraft, __: Written
) -> None:
    events.track_expert_task_created(task=task, group=group)


def _waiting(
    task: ExpertTask, group: TasksGroup, event: ExpertTaskEventDraft, written: Written
) -> None:
    events.track_expert_task_waiting_started(
        task=task,
        group=group,
        waiting_for=events.one_of(event.data.get("ask"), events.WAITING_FOR),
        # Asked again while it already waited: the same write entered no status.
        new_ask=_entered(written, ExpertTaskStatus.NEEDS_YOU) is None,
    )


def _answered(
    task: ExpertTask, group: TasksGroup, event: ExpertTaskEventDraft, __: Written
) -> None:
    # Level 1 names the surface of an answer picked on Home; none is the chat.
    events.track_expert_task_question_answered(
        task=task,
        group=group,
        surface=events.one_of(event.data.get("surface", "chat"), events.SURFACES),
    )


def _finished(
    task: ExpertTask, group: TasksGroup, _: ExpertTaskEventDraft, written: Written
) -> None:
    decided = next(
        (
            event.level
            for event in written
            if event.kind == "keeper_decision"
            and event.data.get("status") == ExpertTaskStatus.DONE.value
        ),
        None,
    )
    events.track_expert_task_finished(
        task=task,
        group=group,
        reason=events.one_of(
            _reason(written, ExpertTaskStatus.DONE), events.FINISH_REASONS
        ),
        decided_by_level=decided,
    )


def _stuck(
    task: ExpertTask, group: TasksGroup, _: ExpertTaskEventDraft, written: Written
) -> None:
    reason = _reason(written, ExpertTaskStatus.STUCK)
    events.track_expert_task_stuck(
        task=task, group=group, reason=events.one_of(reason, events.STUCK_REASONS)
    )


def _cancelled(
    task: ExpertTask, group: TasksGroup, event: ExpertTaskEventDraft, written: Written
) -> None:
    entered = _entered(written, ExpertTaskStatus.CANCELLED)
    entered_data = entered.data if entered else {}
    reason = event.data.get("reason") or entered_data.get("reason")
    from_status = event.data.get("from") or entered_data.get("from")
    known = events.one_of(from_status, _STATUSES)
    events.track_expert_task_cancelled(
        task=task,
        group=group,
        reason=events.one_of(reason, events.CANCEL_REASONS),
        from_status=known.lower(),
    )


def _offered(
    task: ExpertTask, group: TasksGroup, event: ExpertTaskEventDraft, __: Written
) -> None:
    events.track_expert_task_next_step_offered(
        task=task, group=group, is_recurring=event.data.get("repeats") is True
    )


def _accepted(
    task: ExpertTask, group: TasksGroup, event: ExpertTaskEventDraft, __: Written
) -> None:
    events.track_expert_task_next_step_accepted(
        task=task,
        group=group,
        is_recurring=event.data.get("repeats") is True,
        surface=events.one_of(event.data.get("surface"), events.SURFACES),
    )


def _entered(written: Written, status: ExpertTaskStatus) -> ExpertTaskEventDraft | None:
    """The write's ``status_changed`` into *status*, if it made one."""
    return next(
        (
            event
            for event in written
            if event.kind == "status_changed" and event.data.get("to") == status.value
        ),
        None,
    )


def _reason(written: Written, status: ExpertTaskStatus) -> object:
    entered = _entered(written, status)
    return entered.data.get("reason") if entered else None


_SENDERS: dict[str, _Sender] = {
    "created": _created,
    "needs_you": _waiting,
    "answered": _answered,
    "finished": _finished,
    "stuck": _stuck,
    "cancelled": _cancelled,
    "next_step_offered": _offered,
    "next_step_accepted": _accepted,
}
