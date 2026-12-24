"""The turns of a delegated task, in a thread its user can go on in.

A task given to another expert runs in that expert's own chat, where the user writes
too. The delegator gets the rows from its task up to the first one that isn't
provably the task's own, and nothing after that: what the user types, and an approval
card or a background subtask of theirs, start turns that aren't the delegator's to
read, and later rows can be about both.
"""

from typing import Any

from pydantic import BaseModel

from backend.copilot.background_task import BACKGROUND_NOTICE_KEY, BACKGROUND_TASK_KEY
from backend.copilot.capabilities.dispatch import resolve_tool_dispatch
from backend.copilot.gate.held import (
    answered_review_id,
    answered_tool,
    is_answer_row,
    is_result_row,
    late_output,
)
from backend.copilot.hidden_rows import is_hidden_from_model
from backend.copilot.markers import is_failure_marker
from backend.copilot.model import CHAT_STATUS_IDLE, ChatMessage, ChatSession
from backend.copilot.pending_messages import REPORT_METADATA_KEY, is_report_row
from backend.copilot.tree import HELD_IN_TREES_KEY, TREE_KEY
from backend.copilot.turn_queue import is_refusal_note
from backend.util import json

from .expert_delegation import DELEGATED_TASK_KEY, SESSION_MESSAGE_OPENING
from .models import ResponseType
from .seen_capabilities import call_name_and_args

# The only tool that starts a background subtask.
_LAUNCHER = "run_sub_session"
# The tools that open a chat whose turn's end is reported back.
_DELEGATORS = (_LAUNCHER, "delegate_to_expert")


class DelegatedTurn(BaseModel):
    """The rows of the delegator's last task, once its thread went on without it."""

    messages: list[ChatMessage]
    # False when the task had no answer by then, or still waited for something.
    ended: bool
    # The first row that isn't the task's, when it is known.
    went_on: ChatMessage | None

    def thread_then(self, thread: ChatSession) -> ChatSession:
        """*thread* as it was when the task's rows ended."""
        return thread.model_copy(
            update={"messages": self.messages, "chat_status": CHAT_STATUS_IDLE}
        )


def delegated_turn(
    thread: ChatSession, delegator_id: str, task_id: str | None = None
) -> DelegatedTurn | None:
    """The delegator's task in *thread*, or None when all that follows is its own: the
    one *task_id* names, else the last one. Without messages, and not ended, when it
    is not among those loaded."""
    rows = thread.messages
    if not rows:
        return None
    start = _asked_at(rows, delegator_id, task_id)
    if start is None:
        return DelegatedTurn(messages=[], ended=False, went_on=None)
    task = _Task(tree=(rows[start].metadata or {}).get(TREE_KEY))
    for index in range(start + 1, len(rows)):
        row = rows[index]
        if _is_from(row, delegator_id):
            is_own = not _is_task(row, delegator_id)
        else:
            is_own = task.goes_on_with(row)
        if is_own:
            continue
        last = last_said(rows[start:index])
        return DelegatedTurn(
            messages=rows[start:index],
            ended=is_refusal_note(last)
            or is_failure_marker(last)
            or (_is_an_ending(last) and not task.waits_for_something),
            went_on=row,
        )
    return None


def last_said(rows: list[ChatMessage]) -> ChatMessage:
    """The last of *rows* that says or does something. What a model thought, what the
    platform tells the user and another chat's report can come after it."""
    said = [
        row
        for row in rows
        if row.role != "reasoning"
        and not is_hidden_from_model(row.metadata)
        and not is_report_row(row.metadata)
    ]
    return next((r for r in reversed(said) if r.content or r.tool_calls), rows[-1])


def task_message(
    thread: ChatSession, delegator_id: str, task_id: str | None = None
) -> ChatMessage | None:
    """The message that gave the task ``delegated_turn`` is about."""
    start = _asked_at(thread.messages, delegator_id, task_id)
    return thread.messages[start] if start is not None else None


def task_name(message: ChatMessage | None) -> str | None:
    """What names the task *message* gave. Older ones have no name."""
    name = (message.metadata or {}).get(DELEGATED_TASK_KEY) if message else None
    return name if isinstance(name, str) else None


class _Task(BaseModel):
    """What the task's rows so far opened, as the results of its calls name it."""

    tree: str | None
    # The tool of each call that can open a chat or start a background subtask.
    # Another tool's output can look like one that did.
    launches: dict[str, str] = {}
    # The chats it handed work to, which report how that went.
    chats: set[str] = set()
    # Approval cards whose call has not given its late result yet.
    cards: set[str] = set()
    # Background subtasks, and those that came back.
    subtasks: set[str] = set()
    came_back: set[str] = set()

    @property
    def waits_for_something(self) -> bool:
        return bool(self.cards or self.subtasks - self.came_back)

    def goes_on_with(self, row: ChatMessage) -> bool:
        """Whether *row* is provably the task's too. Asked once for each row, in
        order, as it notes what the row opened and closed. A row nobody typed counts
        as the task's, so a new kind of server note has to be told apart here."""
        metadata = row.metadata or {}
        if row.role == "tool":
            tool = self.launches.get(row.tool_call_id or "")
            self._note_opened(row.content or "", tool)
            return True
        if is_refusal_note(row):
            # The gate can't name the tree of a card whose envelope was lost.
            tree = metadata.get(TREE_KEY)
            return tree == self.tree or (tree is None and bool(self.cards))
        # A follow-up has both, a note that there is none only the first.
        if subtask := metadata.get(BACKGROUND_NOTICE_KEY) or metadata.get(
            BACKGROUND_TASK_KEY
        ):
            self.came_back.add(subtask)
            return subtask in self.subtasks
        if is_report_row(row.metadata):
            # One from a chat the user had work sent to is not the delegator's.
            return metadata[REPORT_METADATA_KEY].get("from_session_id") in self.chats
        if not is_answer_row(row):
            self.launches |= {
                call.get("id", ""): tool
                for call in row.tool_calls or []
                if (tool := _tool_of(call)) in _DELEGATORS
            }
            return row.role != "user"
        held_in = metadata.get(HELD_IN_TREES_KEY) or []
        # Two tasks of one delegating turn share a tree, so it has to be waiting for
        # that many cards as well.
        if not self.tree or not 0 < len(held_in) <= len(self.cards):
            return False
        if any(tree != self.tree for tree in held_in):
            return False
        return not is_result_row(row) or self._takes_result(row)

    def _takes_result(self, row: ChatMessage) -> bool:
        card = answered_review_id(row)
        if card not in self.cards:
            return False
        self.cards.remove(card)
        self._note_opened(late_output(row), answered_tool(row))
        return True

    def _note_opened(self, output: str, tool: str | None) -> None:
        result = json.loads(output, fallback=None)
        if not isinstance(result, dict):
            return
        # A call refused outright has the type of a held one, without a card.
        is_held = result.get("type") == ResponseType.APPROVAL_REQUIRED.value
        if is_held and (card := result.get("review_id")):
            self.cards.add(card)
            return
        if tool in _DELEGATORS and (chat := result.get("sub_session_id")):
            self.chats.add(chat)
        if tool == _LAUNCHER and (subtask := result.get(BACKGROUND_TASK_KEY)):
            self.subtasks.add(subtask)


def _tool_of(call: dict[str, Any]) -> str:
    """A saved call names the tool, or how it was reached."""
    name, args = call_name_and_args(call)
    dispatched = resolve_tool_dispatch(name, args)
    return dispatched.name if dispatched else name


def _asked_at(
    rows: list[ChatMessage], delegator_id: str, task_id: str | None
) -> int | None:
    """Where the delegator's task is. Before messages named their sender, it is the
    message that opened the thread."""
    asked = [index for index, row in enumerate(rows) if row.role == "user"]
    tasks = [index for index in asked if _is_task(rows[index], delegator_id)]
    if task_id is not None:
        named = [
            index
            for index in tasks
            if (rows[index].metadata or {}).get(DELEGATED_TASK_KEY) == task_id
        ]
        return named[0] if named else None
    if tasks:
        return tasks[-1]
    return asked[0] if asked and rows[asked[0]].sequence == 0 else None


def _is_task(row: ChatMessage, delegator_id: str) -> bool:
    """A task from before they were marked is told by not being a message sent
    with ``message_session``, which can land in anyone's turn."""
    if not _is_from(row, delegator_id):
        return False
    marked = (row.metadata or {}).get(DELEGATED_TASK_KEY)
    return bool(marked) or not (row.content or "").startswith(SESSION_MESSAGE_OPENING)


def _is_from(row: ChatMessage, session_id: str) -> bool:
    return (row.metadata or {}).get("from_session_id") == session_id


def _is_an_ending(row: ChatMessage) -> bool:
    return row.role == "assistant" and bool(row.content) and not row.tool_calls
