"""Start a task when a signal says so, once, or tie the signal to the open one.

Rules (``docs/engineering/tasks-and-home.md``, "What starts a task"): no
signal, no task. A signal in a chat that has an open task ties its link to
the newest open task instead of starting another; a new task starts only when
no task in the chat is open. Work given to another Expert (a handoff or a
delegation) starts its task in the chat it was given to (``given.py``),
keyed so that whichever writer gets there first creates it and the others
find it; a chat that work was given to starts that work's task even with no
signal. A reply the person asked for that saved a file, in a chat with no
task and no signal, starts a task of its own after the turn, which its first
keeping finishes with the file. Every create is keyed by ``(chat,
origin_ref)``, and a task a turn starts by that turn (``signals.turn_ref``),
so a run that fires twice, or the start during the reply (``early.py``) and
the keeper after it, start nothing new. A task a routine starts is the
Expert's whose routine it is (Otto may set one up for a teammate), else
the chat's Expert's.
"""

import logging
from collections.abc import Sequence

from prisma.enums import ExpertTaskOrigin
from pydantic import BaseModel

from backend.copilot.model import ChatMessage, ChatSessionInfo
from backend.copilot.tasks.approvals import ParkContext
from backend.copilot.tasks.delegation import works_for_another_chat
from backend.copilot.tasks.given import (
    given_draft,
    sent_from_another_chat,
    start_given_work,
    start_sent_work,
    work_row_unsaved,
)
from backend.copilot.tasks.opening import first_typed_row, work_text
from backend.copilot.tasks.plain_titles import given_at_first_row
from backend.copilot.tasks.rows import tool_calls
from backend.copilot.tasks.signals import (
    FILE_TOOL,
    FILE_WRITTEN_TYPE,
    TaskSignal,
    ask_text,
    detect_signals,
    is_typed_by_customer,
    start_message,
    turn_ref,
)
from backend.copilot.tasks.titles import create_titled
from backend.copilot.tasks.words import fallback_title
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskDraft,
)

logger = logging.getLogger(__name__)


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
    completed: bool = False,
) -> list[ExpertTask]:
    """Act on this run's signals and return the chat's open tasks after.

    *parks* records on each approval link where its card was parked. A
    starter task recorded before its chat's first message gets that message
    as its start here (``with_start_message``). *completed* says the turn
    completed: only then does a file it saved start a task."""
    open_tasks = [await with_start_message(task) for task in open_tasks]
    signals = detect_signals(
        read.fresh_rows,
        question_open=read.question_open,
        team_expert=read.session.metadata.team_expert,
    )
    if parks is not None:
        signals = [parks.tie(signal) for signal in signals]
    started = await start_for_signal(
        read, signals, turn_id=turn_id, open_tasks=open_tasks
    )
    if started is None and not open_tasks:
        started = await start_sent_work(
            read.session, read.fresh_rows, read_from=read.fresh_from, turn_id=turn_id
        )
    here = [signal for signal in signals if signal.child_session_id is None]
    if started is None and not open_tasks and not here and completed:
        started = await _start_file_task(read, turn_id=turn_id)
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
    creates here and ticks steps on its own: links and status stay with the
    keeper. Work given to another Expert starts its task in the chat it was
    given to. In this chat
    a task starts only when none is open (*open_tasks*, read here when not
    given: the keeper ties the signals to the open one) and the chat is not
    a subtask thread."""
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
    """Start the task of work this chat gave another chat, in that chat."""
    if signal.child_session_id is None:
        return None
    return await start_given_work(
        read.session.user_id,
        from_session_id=read.session.session_id,
        child_session_id=signal.child_session_id,
        prompt=signal.prompt,
        turn_id=turn_id,
    )


async def with_start_message(task: ExpertTask) -> ExpertTask:
    """*task*, given its start message if it is a starter task, or the first
    work another chat gave this one, that has none.

    Onboarding records a starter task as soon as the chat exists, and the
    delegation tool the task of the work it sends, both before that message
    is saved, so the start is the chat's first typed row, filled in once that
    row exists. Any other task, or one whose write loses to another writer,
    comes back as it was.
    """
    if task.start_message_id or not _starts_at_first_row(task):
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


def _starts_at_first_row(task: ExpertTask) -> bool:
    return task.origin == ExpertTaskOrigin.STARTER or given_at_first_row(task)


async def _create_task(
    read: ChatRead, signals: Sequence[TaskSignal], *, turn_id: str | None
) -> ExpertTask | None:
    first = signals[0]
    steps = next(
        (s.steps for s in signals if s.origin == ExpertTaskOrigin.TODO_LIST), []
    )
    start = start_message(read.rows, first.sequence)
    if work_row_unsaved(read.session, start):
        return None
    ask = ask_text(start) if start else first.title
    draft = ExpertTaskDraft(
        user_id=read.session.user_id,
        session_id=read.session.session_id,
        origin=first.origin,
        origin_ref=turn_ref(turn_id) if turn_id else first.origin_ref,
        title=fallback_title(steps, ask),
        expert_id=_routine_owner(first) or read.session.expert_id,
        start_message_id=start.id if start else None,
        start_sequence=start.sequence if start else None,
        steps=steps,
        # Rows before the fresh ones were read in an earlier run.
        last_sequence=max(0, read.fresh_from - 1),
        turn_id=turn_id,
    )
    given = await given_draft(read.session, draft, start)
    if given is not None:
        task = await create_titled(
            given,
            ask=work_text(start) if start else ask,
            create=expert_tasks_db().create_expert_task,
        )
        # A finished task of that work: this is new work in the chat.
        if task.is_open:
            return task
    return await create_titled(
        draft, ask=ask, create=expert_tasks_db().create_expert_task
    )


def _routine_owner(signal: TaskSignal) -> str | None:
    """The Expert whose routine *signal* switched on, as the routine's answer
    names it; None for any other signal, or the account's own routine."""
    link = signal.link
    owner = link.data.get("expert_id") if link and link.kind == "routine" else None
    return owner if isinstance(owner, str) and owner else None


async def _start_file_task(read: ChatRead, *, turn_id: str | None) -> ExpertTask | None:
    """A reply the person asked for that saved a file, in a chat with no
    task: a task of its own, titled with what they asked."""
    if works_for_another_chat(read.session):
        return None
    signal = _file_saved(read)
    if signal is None:
        return None
    return await _create_task(read, [signal], turn_id=turn_id)


def _file_saved(read: ChatRead) -> TaskSignal | None:
    """The first file this run's rows saved, when the newest user row before
    it is one the person typed here: a schedule's turn, a subtask's
    follow-up, an answered card's wake or work another chat sent is not a
    reply to them."""
    saved = [
        call
        for call in tool_calls(read.fresh_rows)
        if call.answered(FILE_TOOL, FILE_WRITTEN_TYPE)
    ]
    if not saved:
        return None
    first = saved[0]
    asked = next(
        (
            row
            for row in reversed(read.rows)
            if row.role == "user" and (row.sequence or 0) <= first.sequence
        ),
        None,
    )
    if asked is None or not is_typed_by_customer(asked):
        return None
    if sent_from_another_chat(asked):
        return None
    return TaskSignal(
        origin=ExpertTaskOrigin.FILE,
        origin_ref=first.call_id,
        sequence=first.sequence,
    )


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
