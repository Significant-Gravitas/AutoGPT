"""The turn a delegation asked for, in a thread its user can go on in.

A task given to another expert runs in that expert's own chat. A message the user
types there later starts a turn of their own, which is not the delegator's to
read.
"""

from itertools import takewhile

from pydantic import BaseModel

from backend.copilot.background_task import BACKGROUND_TASK_KEY
from backend.copilot.gate.held import (
    answered_review_id,
    is_answer_row,
    is_result_row,
)
from backend.copilot.model import CHAT_STATUS_IDLE, ChatMessage, ChatSession

from .expert_delegation import DELEGATED_TASK_KEY, SESSION_MESSAGE_OPENING


class DelegatedTurn(BaseModel):
    """The rows of the delegator's last task, once the user went on after it."""

    messages: list[ChatMessage]
    # False when the thread went on before an answer to the task, so what follows
    # can't be told apart.
    ended: bool
    # The message it went on with, when it is known.
    went_on: ChatMessage | None

    def thread_then(self, thread: ChatSession) -> ChatSession:
        """*thread* as it was when the turn ended."""
        return thread.model_copy(
            update={"messages": self.messages, "chat_status": CHAT_STATUS_IDLE}
        )


def delegated_turn(
    thread: ChatSession, delegator_id: str, *, runs_last: bool
) -> DelegatedTurn | None:
    """The delegator's turn in *thread*, or None when nobody went on after it.
    Without messages, and not ended, when its task is not among those loaded.

    *runs_last*: the turn registered last there is the delegator's, so a message
    the user typed before its answer was read by that turn.
    """
    rows = thread.messages
    start = _asked_at(rows, delegator_id)
    if start is None:
        if not rows:
            return None
        if not runs_last:
            return DelegatedTurn(messages=[], ended=False, went_on=None)
        # A turn so long that its task is no longer loaded: all of this is its own.
        start = -1
    for index in range(start + 1, len(rows)):
        row = rows[index]
        if row.role != "user" or _is_from(row, delegator_id):
            continue
        if is_answer_row(row) and (start < 0 or _carries_on(rows, start, index)):
            continue
        ended = index > 0 and _is_an_ending(rows[index - 1])
        if ended or not runs_last:
            return DelegatedTurn(
                messages=rows[max(start, 0) : index], ended=ended, went_on=row
            )
    return None


def _carries_on(rows: list[ChatMessage], start: int, index: int) -> bool:
    """Whether the answer row at *index* belongs to the turn that began at *start*.

    A wake or a background follow-up starts a turn, which is the task's only if
    the task opened every call it brings an answer to. A card or a background
    subtask of the user's can be answered after it too."""
    if is_result_row(rows[index]):
        return True
    after = rows[index + 1 :]
    results = takewhile(lambda row: row.role == "user", after)
    opened = [review for row in results if (review := answered_review_id(row))]
    if background := (rows[index].metadata or {}).get(BACKGROUND_TASK_KEY):
        opened = [background]
    if not opened:
        # Nothing said yet: whose answers it brings shows with its first row.
        return not any(row.role == "assistant" for row in after)
    told = [row.content or "" for row in rows[start:index] if row.role == "tool"]
    return all(any(call in result for result in told) for call in opened)


def _asked_at(rows: list[ChatMessage], delegator_id: str) -> int | None:
    """Where the delegator's last task is. Before messages named their sender, it
    is the message that opened the thread."""
    asked = [index for index, row in enumerate(rows) if row.role == "user"]
    tasks = [index for index in asked if _is_task(rows[index], delegator_id)]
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
