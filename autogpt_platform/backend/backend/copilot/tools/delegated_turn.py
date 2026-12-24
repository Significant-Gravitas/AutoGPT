"""The turn a delegation asked for, in a thread its user can go on in.

A task given to another expert runs in that expert's own chat. A message the user
types there later starts a turn of their own, which is not the delegator's to
read.
"""

from itertools import takewhile
from typing import Literal

from pydantic import BaseModel

from backend.copilot.background_task import BACKGROUND_TASK_KEY
from backend.copilot.gate.held import (
    answered_review_id,
    is_answer_row,
    is_result_row,
    late_output,
)
from backend.copilot.markers import is_failure_marker
from backend.copilot.model import CHAT_STATUS_IDLE, ChatMessage, ChatSession
from backend.copilot.turn_queue import is_refusal_note
from backend.util import json

from .expert_delegation import DELEGATED_TASK_KEY, SESSION_MESSAGE_OPENING
from .models import ResponseType

Owner = Literal["task", "other", "unclear"]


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
        ended = index > 0 and _is_an_ending(rows[index - 1])
        if is_answer_row(row):
            owner = "task" if start < 0 else _whose_answer(rows, start, index)
            goes_on = owner == "task"
            ended = ended and owner == "other"
        else:
            goes_on = runs_last and not ended
        if not goes_on:
            return DelegatedTurn(
                messages=rows[max(start, 0) : index], ended=ended, went_on=row
            )
    return None


def _whose_answer(rows: list[ChatMessage], start: int, index: int) -> Owner:
    """Whose turn the answer row at *index* belongs to, for the task at *start*.

    A wake or a background follow-up starts a turn, which can answer a card or
    bring back a background subtask of the user's too. One that brings something
    to both stays unclear."""
    if is_result_row(rows[index]):
        return "task"
    cards, work = _opened_by(rows[start:index])
    brought = list(takewhile(lambda row: row.role == "user", rows[index + 1 :]))
    own = [card in cards for card in _answered(brought)]
    if background := (rows[index].metadata or {}).get(BACKGROUND_TASK_KEY):
        own.append(background in work)
    if own:
        return "task" if all(own) else "unclear" if any(own) else "other"
    # Woken without a result: refused before it ran the card, or it is held again.
    if not cards - _answered(rows[start:index]):
        return "other"
    replies = takewhile(
        lambda row: row.role != "user", rows[index + 1 + len(brought) :]
    )
    if not any(map(_is_said, replies)):
        return "task"
    older, _ = _opened_by(rows[:start])
    only_the_task_waits = rows[0].sequence == 0 and not older - _answered(rows[:index])
    return "task" if only_the_task_waits else "unclear"


def _opened_by(turn: list[ChatMessage]) -> tuple[set[str], set[str]]:
    """The approval cards and the background subtasks the calls *turn* made
    opened, as their results name them. The late result of an approved call is a
    user row, which only the gate marks as one. It counts when the turn opened its
    card: a turn also takes up results of cards from before it."""
    cards: set[str] = set()
    work: set[str] = set()
    for row in turn:
        if row.role == "tool":
            output = row.content or ""
        elif answered_review_id(row) in cards:
            output = late_output(row)
        else:
            continue
        result = json.loads(output, fallback=None)
        if not isinstance(result, dict):
            continue
        card, task = result.get("review_id"), result.get(BACKGROUND_TASK_KEY)
        if result.get("type") == ResponseType.APPROVAL_REQUIRED.value and card:
            cards.add(str(card))
        if task:
            work.add(str(task))
    return cards, work


def _answered(rows: list[ChatMessage]) -> set[str]:
    return {review for row in rows if (review := answered_review_id(row))}


def _is_said(row: ChatMessage) -> bool:
    """Whether the model wrote *row*, not the platform to say how a turn ended."""
    return (
        row.role == "assistant"
        and not is_refusal_note(row)
        and not is_failure_marker(row)
    )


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
