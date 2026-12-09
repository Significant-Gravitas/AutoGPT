"""Start a task when a signal says so, once, or tie the signal to the open one.

Rules (``docs/engineering/tasks-and-home.md``, "What starts a task"): no
signal, no task. A signal in a chat that has an open task ties its link to
the newest open task instead of starting another; a new task starts only when
no task in the chat is open. A handoff starts the task in the child chat,
which owns the work now, keyed so that whichever chat's keeper gets there
first creates it and the other finds it. Every create is keyed by
``(chat, origin_ref)``, and a task a turn starts by that turn
(``signals.turn_ref``), so a run that fires twice, or the start during the
reply (``early.py``) and the keeper after it, start nothing new.
"""

import logging
from collections.abc import Sequence

from prisma.enums import ExpertTaskOrigin
from pydantic import BaseModel

from backend.copilot.model import ChatMessage, ChatSessionInfo
from backend.copilot.tasks.approvals import ParkContext
from backend.copilot.tasks.delegation import works_for_another_chat
from backend.copilot.tasks.signals import (
    TaskSignal,
    ask_text,
    detect_signals,
    handoff_ref,
    is_typed_by_customer,
    start_message,
    turn_ref,
)
from backend.copilot.tasks.words import fallback_title
from backend.data.db_accessors import chat_db, expert_tasks_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskDraft,
)

logger = logging.getLogger(__name__)

# The handed-over message is a child chat's first row; a few cover a kickoff.
_CHILD_FIRST_ROWS = 5


class ChatRead(BaseModel):
    """What one keeper run read of a chat."""

    session: ChatSessionInfo
    rows: list[ChatMessage]
    """The bounded read, oldest first: context for start messages."""
    fresh_from: int
    """Rows from this sequence on are new to this run and may hold signals."""
    last_sequence: int
    """The highest sequence read."""

    @property
    def fresh_rows(self) -> list[ChatMessage]:
        return [row for row in self.rows if (row.sequence or 0) >= self.fresh_from]

    @property
    def question_open(self) -> bool:
        return self.session.metadata.pending_question is not None


async def open_chat_tasks(
    read: ChatRead,
    open_tasks: Sequence[ExpertTask],
    *,
    turn_id: str | None,
    parks: ParkContext | None = None,
) -> list[ExpertTask]:
    """Act on this run's signals and return the chat's open tasks after.

    *parks* records on each approval link where its card was parked. A
    starter task recorded before its chat's first message gets that message
    as its start here (``with_start_message``)."""
    open_tasks = [await with_start_message(task) for task in open_tasks]
    signals = detect_signals(read.fresh_rows, question_open=read.question_open)
    if parks is not None:
        signals = [parks.tie(signal) for signal in signals]
    started = await start_for_signal(
        read, signals, turn_id=turn_id, open_tasks=open_tasks
    )
    here = [signal for signal in signals if signal.child_session_id is None]
    tied = started if started is not None else signal_task(open_tasks)
    if tied is not None:
        await _link_signals(tied, here)
    return [started] if started is not None else list(open_tasks)


async def start_for_signal(
    read: ChatRead,
    signals: Sequence[TaskSignal],
    *,
    turn_id: str | None,
    open_tasks: Sequence[ExpertTask] | None = None,
) -> ExpertTask | None:
    """Start what *signals* start, and return the task started in this chat.

    Shared by the keeper and the start during the reply (``early.py``), which
    only creates: links, ticks and status stay with the keeper. A handoff
    starts its task in the child chat. In this chat a task starts only when
    none is open (*open_tasks*, read here when not given: the keeper ties the
    signals to the open one) and the chat is not a subtask thread."""
    for signal in signals:
        if signal.child_session_id is not None:
            await start_handoff_task(read, signal, turn_id=turn_id)
    here = [signal for signal in signals if signal.child_session_id is None]
    if not here:
        return None
    if open_tasks is None:
        open_tasks = await expert_tasks_db().list_chat_tasks(
            read.session.session_id, read.session.user_id, open_only=True
        )
    if open_tasks or works_for_another_chat(read.session):
        return None
    return await _create_task(read, here, turn_id=turn_id)


def signal_task(open_tasks: Sequence[ExpertTask]) -> ExpertTask | None:
    """The open task a run's signals tie to, oldest first: the newest. The
    chat's facts that no link ties to a task are its own too (``facts.py``)."""
    return open_tasks[-1] if open_tasks else None


async def start_handoff_task(
    read: ChatRead, signal: TaskSignal, *, turn_id: str | None
) -> ExpertTask | None:
    """Start the task a handoff gave away, in the child chat that holds it."""
    child_id = signal.child_session_id
    user_id = read.session.user_id
    if child_id is None:
        return None
    child = await chat_db().get_chat_session_metadata(child_id)
    if child is None or child.user_id != user_id:
        return None
    first = await first_typed_row(child_id, user_id)
    draft = ExpertTaskDraft(
        user_id=user_id,
        session_id=child_id,
        origin=ExpertTaskOrigin.HANDOFF,
        origin_ref=handoff_ref(read.session.session_id),
        title=fallback_title([], signal.prompt or (ask_text(first) if first else "")),
        expert_id=child.expert_id,
        from_session_id=read.session.session_id,
        start_message_id=first.id if first else None,
        start_sequence=first.sequence if first else None,
        turn_id=turn_id,
    )
    return await expert_tasks_db().create_expert_task(draft)


async def with_start_message(task: ExpertTask) -> ExpertTask:
    """*task*, given its start message if it is a starter task that has none.

    Onboarding records a starter task as soon as the chat exists, before the
    starter's message is saved, so the start is the chat's first typed row,
    filled in once that row exists. Any other task, or one whose write loses
    to another writer, comes back as it was.
    """
    if task.origin != ExpertTaskOrigin.STARTER or task.start_message_id:
        return task
    first = await first_typed_row(task.session_id, task.user_id)
    if first is None:
        return task
    written = await expert_tasks_db().update_expert_task(
        task.id,
        task.user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(
            start_message_id=first.id, start_sequence=first.sequence
        ),
        events=[],
    )
    return written or task


async def first_typed_row(session_id: str, user_id: str) -> ChatMessage | None:
    page = await chat_db().get_chat_messages_paginated(
        session_id,
        limit=_CHILD_FIRST_ROWS,
        user_id=user_id,
        after_sequence=0,
        before_sequence=_CHILD_FIRST_ROWS,
    )
    if page is None:
        return None
    return next((row for row in page.messages if is_typed_by_customer(row)), None)


async def _create_task(
    read: ChatRead, signals: Sequence[TaskSignal], *, turn_id: str | None
) -> ExpertTask:
    first = signals[0]
    steps = next(
        (s.steps for s in signals if s.origin == ExpertTaskOrigin.TODO_LIST), []
    )
    start = start_message(read.rows, first.sequence)
    draft = ExpertTaskDraft(
        user_id=read.session.user_id,
        session_id=read.session.session_id,
        origin=first.origin,
        origin_ref=turn_ref(turn_id) if turn_id else first.origin_ref,
        title=fallback_title(steps, ask_text(start) if start else ""),
        expert_id=read.session.expert_id,
        start_message_id=start.id if start else None,
        start_sequence=start.sequence if start else None,
        steps=steps,
        # Rows before the fresh ones were read in an earlier run.
        last_sequence=max(0, read.fresh_from - 1),
        turn_id=turn_id,
    )
    handed_over = await _create_as_handed_over(read, draft)
    if handed_over is not None:
        return handed_over
    return await expert_tasks_db().create_expert_task(draft)


async def _create_as_handed_over(
    read: ChatRead, draft: ExpertTaskDraft
) -> ExpertTask | None:
    """In a chat another chat handed its work to, the first task is that
    work: the same task the handing chat's keeper starts. None when the chat
    was not handed over, or that task has already finished."""
    metadata = read.session.metadata
    from_session_id = metadata.delegated_by_session_id
    if not (from_session_id and metadata.handed_off_from_expert_id):
        return None
    first = await first_typed_row(draft.session_id, draft.user_id)
    task = await expert_tasks_db().create_expert_task(
        draft.model_copy(
            update={
                "origin": ExpertTaskOrigin.HANDOFF,
                "origin_ref": handoff_ref(from_session_id),
                "from_session_id": from_session_id,
                "start_message_id": first.id if first else draft.start_message_id,
                "start_sequence": first.sequence if first else draft.start_sequence,
            }
        )
    )
    return task if task.is_open else None


async def _link_signals(task: ExpertTask, signals: Sequence[TaskSignal]) -> None:
    db = expert_tasks_db()
    for signal in signals:
        if signal.link is None:
            continue
        if not await db.link_task(task.id, task.user_id, signal.link):
            logger.info(
                f"Task {task.id[:8]}: {signal.link.kind} link already belongs "
                "to another task"
            )
