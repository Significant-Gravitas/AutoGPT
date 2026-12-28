"""Start a task the moment a turn's work shows it, during the reply.

The keeper (``keeper.py``) reads a chat's saved rows after the turn, and the
SDK engine saves rows only every few messages, so a task the keeper starts
shows only once the first reply ends. The processor's chunk loop sees every
tool call live in both engines: ``EarlyTaskStart`` watches it for the signals
the keeper reads from rows (``signals.signal_of``) and starts the task the
moment a to-do list, a question (an Expert's opening question card too), an
approval, a sign-in, a schedule, a handoff or a delegation appears.

Nothing here holds or fails the turn. On the turn's path ``observe`` checks a
tool's name, or looks for a waiting type's name in its output, and drops
anything else at once; it never parses an output and never raises. Parsing,
the flag read and the database run in a background task with a limit of their
own (``task_early_start_timeout_s``); a failure is logged, and the keeper
starts the task after the turn as before. Only the turn's first signal starts
a task here, and each handoff or delegation. The delegation tool starts the
task of the work it sends the same way (``start_given_work_soon``). A task a turn starts is keyed by
the turn (``signals.turn_ref``) here and in the keeper, so the two never make
two. The start creates the task: links and status stay with the keeper, so
an approval's link keeps the turn and place it was parked at.

A sign-in ("Connect your apps") is written on the turn's task the moment it
shows, first signal or not: the reply often goes on (the Expert tries
another way), so the keeper would read it only once the turn ends. Its words
name the app (``sign_ins``); the status is Working in the record, and the
views read such a task as needing the person while the chat runs. A task the
keeper left needing the person, or stuck, before a turn the person opened
(they answered, approved or connected) goes back to Working with it, as Home
already read it while the chat ran (``early_writes.sign_in_write``). The
keeper decides it after the turn as for any sign-in.

Each to-do list the turn streams also ticks the steps of the task the turn
works on (the one it started, else the chat's newest open task, as the
keeper ties it), so Home's count follows the chat card's during the reply.
A tick is the keeper's own merge (``signals.merge_steps``: a step only moves
forward) with the plain standing line it goes with, one version-checked
write, and nothing once the keeper has read past the turn's start. A turn
can start before the last turn's keeper has kept it (a queued message, an
answered card's wake): ticks wait until that keeper has read the rows saved
before the turn, so it never judges its turn against this turn's list.
"""

import asyncio
import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from prisma.enums import ExpertTaskOrigin

from backend.copilot.config import ChatConfig
from backend.copilot.model import ChatMessage, ChatSession, ChatSessionInfo
from backend.copilot.onboarding_interview import is_onboarding_interview
from backend.copilot.response_model import (
    StreamToolInputAvailable,
    StreamToolOutputAvailable,
)
from backend.copilot.service import strip_user_context_tags
from backend.copilot.tasks.early_writes import (
    EarlyWrite,
    TurnOpening,
    sign_in_write,
    tick_write,
)
from backend.copilot.tasks.gating import tasks_enabled, tasks_may_be_on
from backend.copilot.tasks.given import start_given_work
from backend.copilot.tasks.row_reads import picked_on_home
from backend.copilot.tasks.rows import SIGN_IN_TYPES, ToolCall, answered_call
from backend.copilot.tasks.sign_ins import app_named, sign_in_line
from backend.copilot.tasks.signals import (
    APPROVAL_TYPE,
    DELEGATE_TOOL,
    FOLLOWUP_TOOL,
    HANDOFF_TOOL,
    ONBOARDING_TOOL,
    QUESTION_TYPE,
    ROUTINE_TOOL,
    TODO_TOOL,
    TaskSignal,
    is_typed_by_customer,
    signal_of,
    start_message,
)
from backend.copilot.tasks.start import ChatRead, signal_task, start_for_signal
from backend.copilot.tasks.whose import keeps_tasks
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_models import ExpertTask, ExpertTaskStep
from backend.util.background import spawn_background_task

if TYPE_CHECKING:
    from backend.copilot.executor.utils import CoPilotExecutionEntry

logger = logging.getLogger(__name__)
config = ChatConfig()

QUESTION_TOOL = "ask_question"
# Tools whose call can start a task by itself: their input is kept for it.
_SIGNAL_TOOLS = frozenset(
    {
        TODO_TOOL,
        HANDOFF_TOOL,
        DELEGATE_TOOL,
        QUESTION_TOOL,
        ROUTINE_TOOL,
        FOLLOWUP_TOOL,
        ONBOARDING_TOOL,
    }
)
# Work given to another Expert: each starts a task, past the turn's first.
_GIVEN_AWAY = frozenset({HANDOFF_TOOL, DELEGATE_TOOL})
# Handed on past the turn's first signal: work given away, and to-do lists,
# whose ticks are saved on the turn's task. A sign-in is too, from any tool
# (``_asks_sign_in``).
_AFTER_START = _GIVEN_AWAY | {TODO_TOOL}
# Answers that wait on the person, from any tool (a gated call, a sign-in).
_WAIT_TYPES = (APPROVAL_TYPE, QUESTION_TYPE, *sorted(SIGN_IN_TYPES))
# Inputs of signal tools kept until their answer streams, newest kept.
_MAX_INPUTS = 32


class EarlyTaskStart:
    """One turn's watch for the signals that start a task."""

    def __init__(
        self,
        *,
        turn_id: str,
        read: ChatRead,
        flag: "asyncio.Task[bool]",
        kept_to: int = 0,
    ) -> None:
        self._turn_id = turn_id
        self._read = read
        self._kept_to = kept_to
        self._flag = flag
        self._inputs: OrderedDict[str, tuple[str, dict[str, Any]]] = OrderedDict()
        self._lock = asyncio.Lock()
        self._started = False
        self._task: ExpertTask | None = None

    @classmethod
    def for_turn(
        cls, entry: "CoPilotExecutionEntry", session: ChatSession
    ) -> "EarlyTaskStart | None":
        """The watch for *entry*'s turn in *session* as loaded at its start,
        with the flag read started in the background. None when the turn has
        no user, the chat keeps no tasks for it (``whose.keeps_tasks``: a
        team's chat, or a turn someone other than its creator sent), the chat
        is archived or an onboarding interview (whose questions are never a
        task), or tasks cannot be on for anyone."""
        if not entry.user_id or session.archived_at is not None:
            return None
        if not keeps_tasks(session, entry.user_id):
            return None
        if is_onboarding_interview(session):
            return None
        if not tasks_may_be_on():
            return None
        try:
            read = _turn_start(entry, session)
            kept_to = _before_turn(session)
        except Exception:
            logger.warning("Could not read the turn's start for tasks", exc_info=True)
            return None
        flag = spawn_background_task(
            tasks_enabled(entry.user_id), name=f"tasks-flag-{entry.turn_id[:8]}"
        )
        return cls(turn_id=entry.turn_id, read=read, flag=flag, kept_to=kept_to)

    def observe(self, chunk: object) -> None:
        """Take one chunk of the turn. Never raises and never waits."""
        try:
            self._observe(chunk)
        except Exception:
            logger.warning("Early task start skipped a chunk", exc_info=True)

    def _observe(self, chunk: object) -> None:
        if self._known_off():
            return
        if isinstance(chunk, StreamToolInputAvailable):
            if chunk.toolName in _SIGNAL_TOOLS:
                self._keep_input(chunk.toolCallId, chunk.toolName, chunk.input)
            return
        if not isinstance(chunk, StreamToolOutputAvailable):
            return
        kept = self._inputs.pop(chunk.toolCallId, None)
        name = chunk.toolName or (kept[0] if kept else "")
        if (
            self._started
            and name not in _AFTER_START
            and not _asks_sign_in(chunk.output)
        ):
            return
        if not _may_signal(name, chunk.output, chunk.success):
            return
        spawn_background_task(
            self._start(chunk.toolCallId, name, kept[1] if kept else {}, chunk.output),
            name=f"early-task-{self._turn_id[:8]}",
        )

    def _known_off(self) -> bool:
        flag = self._flag
        if not flag.done():
            return False
        return flag.cancelled() or flag.exception() is not None or not flag.result()

    def _keep_input(self, call_id: str, name: str, args: dict[str, Any]) -> None:
        self._inputs[call_id] = (name, args)
        while len(self._inputs) > _MAX_INPUTS:
            self._inputs.popitem(last=False)

    async def _start(
        self,
        call_id: str,
        name: str,
        args: Mapping[str, Any],
        output: str | Mapping[str, Any],
    ) -> None:
        limit = config.task_early_start_timeout_s
        try:
            async with asyncio.timeout(limit):
                # Shielded: the flag read is shared by every start of the turn.
                if not await asyncio.shield(self._flag):
                    return
                call = answered_call(
                    call_id,
                    name,
                    args,
                    sequence=self._read.last_sequence + 1,
                    answer=output,
                )
                signal = signal_of(call, True) if call.went_through else None
                if signal is None:
                    return
                async with self._lock:
                    if signal.origin == ExpertTaskOrigin.HANDOFF:
                        await start_for_signal(
                            self._read, [signal], turn_id=self._turn_id
                        )
                        return
                    if not self._started:
                        self._started = True
                        self._task = await self._start_here(signal)
                    if signal.origin == ExpertTaskOrigin.TODO_LIST and self._task:
                        self._task = await self._tick(self._task, signal.steps)
                    elif call.result_type in SIGN_IN_TYPES and self._task:
                        self._task = await self._ask_sign_in(self._task, call)
        except TimeoutError:
            logger.warning(
                f"Early task start gave up after {limit}s (turn "
                f"{self._turn_id[:8]}); the keeper starts it after the turn"
            )
        except (Exception, asyncio.CancelledError):
            logger.exception(f"Early task start failed (turn {self._turn_id[:8]})")

    async def _start_here(self, signal: TaskSignal) -> ExpertTask | None:
        """Start what the turn's first signal starts, and return the task
        the turn works on: the one it started, else the chat's newest open
        task (``start.signal_task``)."""
        session = self._read.session
        open_tasks = await expert_tasks_db().list_chat_tasks(
            session.session_id, session.user_id, open_only=True
        )
        started = await start_for_signal(
            self._read, [signal], turn_id=self._turn_id, open_tasks=open_tasks
        )
        return started or signal_task(open_tasks)

    async def _tick(self, task: ExpertTask, steps: list[ExpertTaskStep]) -> ExpertTask:
        """*task* with a to-do list's ticks saved."""
        return await self._write(
            task, lambda current: tick_write(current, steps, self._turn_id)
        )

    async def _ask_sign_in(self, task: ExpertTask, call: ToolCall) -> ExpertTask:
        """*task* waiting on the sign-in *call* asks for, by its app."""
        words = sign_in_line(app_named(call))
        opening = self._opening()
        return await self._write(
            task, lambda current: sign_in_write(current, words, opening)
        )

    def _opening(self) -> TurnOpening:
        """What opened the turn: whether the person typed its message (the
        newest row they typed is the turn's own), and picked it on Home."""
        typed = next(
            (
                row
                for row in self._read.rows
                if row.sequence is None or row.sequence > self._kept_to
            ),
            None,
        )
        return TurnOpening(
            turn_id=self._turn_id,
            kept_to=self._kept_to,
            typed=typed is not None,
            on_home=typed is not None and picked_on_home(typed),
        )

    async def _write(
        self, task: ExpertTask, write: Callable[[ExpertTask], EarlyWrite | None]
    ) -> ExpertTask:
        """*task* with what *write* makes of it saved; a lost write is tried
        once more on the task read again. Left as it is while the last turn's
        keeper has not yet read the rows saved before this turn (read again
        once until it has), so that keeper never judges its turn against this
        turn's writes; and once the keeper has read past the turn's start:
        the keeper kept the turn then."""
        db = expert_tasks_db()
        if task.last_sequence < self._kept_to:
            task = await db.get_expert_task(task.id, task.user_id) or task
            if task.last_sequence < self._kept_to:
                return task
        for _ in range(2):
            made = write(task)
            if made is None or task.last_sequence > self._read.last_sequence:
                return task
            changes, events = made
            written = await db.update_expert_task(
                task.id,
                task.user_id,
                expected_version=task.version,
                changes=changes,
                events=events,
            )
            if written is not None:
                return written
            task = await db.get_expert_task(task.id, task.user_id) or task
        return task


def _before_turn(session: ChatSession) -> int:
    """The newest saved row before the turn's own (its trailing user rows):
    a task whose keeper has not read this far is still the last turn's.
    Answered approvals and Home's answers are saved as user rows, so a turn
    they resume waits on no keeper for them."""
    rows = list(session.messages)
    while rows and rows[-1].role == "user":
        rows.pop()
    return max((row.sequence for row in rows if row.sequence is not None), default=0)


def _asks_sign_in(output: str | Mapping[str, Any]) -> bool:
    """Whether an answer asks the person to sign in or connect an account
    first: a type check, or a substring check on text, never a parse."""
    if isinstance(output, Mapping):
        return output.get("type") in SIGN_IN_TYPES
    return any(kind in output for kind in SIGN_IN_TYPES)


def _may_signal(name: str, output: str | Mapping[str, Any], success: bool) -> bool:
    """Whether an answer could start a task: a signal tool's, or one that
    waits on the person. A name and a substring check, never a parse: a page
    or file read can be large, and the turn waits on this."""
    if success and name in _SIGNAL_TOOLS:
        return True
    if isinstance(output, Mapping):
        return output.get("type") in _WAIT_TYPES
    return any(kind in output for kind in _WAIT_TYPES)


def _turn_start(entry: "CoPilotExecutionEntry", session: ChatSession) -> ChatRead:
    """What the chat held when the turn started: every row up to the highest
    saved one is read, the turn's own come after it, and the row the task
    starts from is the newest the person typed. The cached chat can lack the
    turn's own message, which the engine then adds: that message is the
    start then."""
    read_to = max(
        (row.sequence for row in session.messages if row.sequence is not None),
        default=0,
    )
    start = _turn_message(entry, session) or start_message(session.messages, read_to)
    info = ChatSessionInfo.model_validate(
        {field: getattr(session, field) for field in ChatSessionInfo.model_fields}
    )
    return ChatRead(
        session=info,
        rows=[start] if start is not None else [],
        fresh_from=read_to + 1,
        last_sequence=read_to,
    )


def _turn_message(
    entry: "CoPilotExecutionEntry", session: ChatSession
) -> ChatMessage | None:
    """The turn's own message, unsaved, when the loaded chat does not end on
    it; None when the chat already holds it or no person typed it."""
    if not entry.is_user_message or not entry.message.strip():
        return None
    if session.messages and session.messages[-1].role == "user":
        return None
    row = ChatMessage(
        role="user",
        content=strip_user_context_tags(entry.message),
        metadata=entry.message_metadata or None,
    )
    return row if is_typed_by_customer(row) else None


async def start_given_work_soon(
    user_id: str,
    *,
    from_session_id: str,
    child_session_id: str,
    prompt: str,
    turn_id: str | None,
) -> None:
    """Start the task of work just given to a thread the giving chat opened,
    in that thread (``given.start_given_work``). The delegation tool spawns
    it, never awaits it, as it sends the work. Never raises: with its own
    limit, the flag read first, and a failure logged; the giving chat's
    keeper, or the thread's own, starts the task after its turn."""
    limit = config.task_early_start_timeout_s
    try:
        async with asyncio.timeout(limit):
            if not await tasks_enabled(user_id):
                return
            await start_given_work(
                user_id,
                from_session_id=from_session_id,
                child_session_id=child_session_id,
                prompt=prompt,
                turn_id=turn_id,
            )
    except TimeoutError:
        logger.warning(
            f"Early task start gave up after {limit}s (work given to "
            f"{child_session_id[:8]}); a keeper starts it after its turn"
        )
    except (Exception, asyncio.CancelledError):
        logger.exception(
            f"Early task start failed (work given to {child_session_id[:8]})"
        )
