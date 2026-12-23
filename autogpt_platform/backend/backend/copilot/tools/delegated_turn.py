"""The turn a delegation asked for, in a thread its user can go on in.

A task given to another expert runs in that expert's own chat. A message the user
types there later starts a turn of their own, which is not the delegator's to
read.
"""

from pydantic import BaseModel

from backend.copilot.gate.held import is_answer_row
from backend.copilot.model import CHAT_STATUS_IDLE, ChatMessage, ChatSession

from .expert_delegation import DELEGATED_TASK_KEY


class DelegatedTurn(BaseModel):
    """The rows of the delegator's last task, once the user went on after it."""

    messages: list[ChatMessage]
    # False when the user's message came before an answer to the task, so what
    # follows can't be told apart.
    ended: bool
    # The message the user went on with, when it is known.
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
        if row.role != "user" or is_answer_row(row) or _is_from(row, delegator_id):
            continue
        ended = index > 0 and _is_an_ending(rows[index - 1])
        if ended or not runs_last:
            return DelegatedTurn(
                messages=rows[max(start, 0) : index], ended=ended, went_on=row
            )
    return None


def _asked_at(rows: list[ChatMessage], delegator_id: str) -> int | None:
    """Where the delegator's last task is. Before tasks were marked, one is a
    message of the delegator's that starts a turn: one that was sent into a
    running turn is part of that. Before messages named their sender, it is the
    message that opened the thread."""
    asked = [index for index, row in enumerate(rows) if row.role == "user"]
    sent = [
        index
        for index in asked
        if _is_from(rows[index], delegator_id) and _starts_a_turn(rows, index)
    ]
    if sent:
        return sent[-1]
    return asked[0] if asked and _opens_the_thread(rows, asked[0]) else None


def _is_from(row: ChatMessage, session_id: str) -> bool:
    return (row.metadata or {}).get("from_session_id") == session_id


def _starts_a_turn(rows: list[ChatMessage], index: int) -> bool:
    if (rows[index].metadata or {}).get(DELEGATED_TASK_KEY):
        return True
    if index == 0:
        return _opens_the_thread(rows, index)
    return _is_an_ending(rows[index - 1])


def _opens_the_thread(rows: list[ChatMessage], index: int) -> bool:
    return rows[index].sequence == 0


def _is_an_ending(row: ChatMessage) -> bool:
    return row.role == "assistant" and bool(row.content) and not row.tool_calls
