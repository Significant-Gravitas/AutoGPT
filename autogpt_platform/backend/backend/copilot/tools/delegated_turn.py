"""The turns of a delegated task, in a thread its user can go on in.

A task given to another expert runs in that expert's own chat. A message the user
types there starts a turn of their own, and so can an approval card or a background
subtask of theirs. None of that is the delegator's to read.

Each row that starts a turn, or tells of one, names the tree of that turn
(``TREE_KEY``), which is the task's for all the task opens. A turn for cards of the
task and of the user runs in the tree of one of them, so what it opens is told by the
ids in the results of the task's calls, as are rows from before trees were kept.
"""

from itertools import groupby, takewhile
from typing import Literal

from pydantic import BaseModel

from backend.copilot.background_task import BACKGROUND_TASK_KEY
from backend.copilot.gate.held import (
    answered_review_id,
    is_answer_row,
    is_result_row,
    late_output,
)
from backend.copilot.model import CHAT_STATUS_IDLE, ChatMessage, ChatSession
from backend.copilot.tree import HELD_IN_TREES_KEY, TREE_KEY
from backend.copilot.turn_queue import is_refusal_note
from backend.util import json

from .expert_delegation import DELEGATED_TASK_KEY, SESSION_MESSAGE_OPENING
from .models import ResponseType

Owner = Literal["task", "other", "unclear"]


class DelegatedTurn(BaseModel):
    """The delegator's last task, in a thread that has turns of others after it."""

    # The rows of the task's own turns.
    messages: list[ChatMessage]
    # False without an answer: the task broke off, or can have gone on in a turn
    # that may be the user's.
    ended: bool
    # The thread's latest turn is the task's, so it can be running still.
    is_last: bool = False
    # Each stretch of its rows: the first, and the one it went on with, if any.
    stretches: list[tuple[ChatMessage, ChatMessage | None]] = []

    def thread_then(self, thread: ChatSession) -> ChatSession:
        """*thread* with the task's rows only."""
        return thread.model_copy(
            update={"messages": self.messages, "chat_status": CHAT_STATUS_IDLE}
        )


def delegated_turn(
    thread: ChatSession, delegator_id: str, *, runs_last: bool
) -> DelegatedTurn | None:
    """The delegator's task in *thread*, or None when nobody went on after it.
    Without messages, and not ended, when it is not among those loaded.

    *runs_last*: the turn registered last there is the delegator's, so a message
    the user typed before its answer was read by that turn.
    """
    rows = thread.messages
    start = _asked_at(rows, delegator_id)
    if start is None:
        if not rows:
            return None
        if not runs_last:
            return DelegatedTurn(messages=[], ended=False)
    owners = _owners(rows, start, delegator_id, runs_last)
    if all(owner == "task" for owner in owners):
        return None
    rows = rows[start or 0 :]
    own = [row for row, owner in zip(rows, owners) if owner == "task"]
    latest = next(owner for owner in reversed(owners) if owner != "other")
    stretches = []
    for owner, group in groupby(range(len(rows)), key=owners.__getitem__):
        indexes = list(group)
        if owner == "task":
            stretches.append(
                (rows[indexes[0]], next(iter(rows[indexes[-1] + 1 :]), None))
            )
    return DelegatedTurn(
        messages=own,
        ended=latest == "task" and _is_an_ending(own[-1]),
        is_last=owners[-1] == "task",
        stretches=stretches,
    )


def _owners(
    rows: list[ChatMessage], start: int | None, delegator_id: str, runs_last: bool
) -> list[Owner]:
    """Whose each row from the task on is. *start* is None when the task is
    further back than what is loaded, and its turn the last one."""
    first = start or 0
    tree = (rows[first].metadata or {}).get(TREE_KEY) if start is not None else None
    owners: list[Owner] = ["task"]
    turn: Owner = "task"
    for index in range(first + 1, len(rows)):
        row = rows[index]
        if is_refusal_note(row) and tree and _trees_of(row) == [tree]:
            # It can come after a message the user sent meanwhile.
            owners.append("task")
            continue
        if row.role == "user" and not _is_from(row, delegator_id):
            before = rows[index - 1]
            if is_result_row(row):
                # Taken up by the turn that runs, whoever started that.
                about = _whose(rows, [row], owners, first, tree)
                turn = "unclear" if (turn, about) == ("other", "task") else turn
            elif is_answer_row(row):
                rest = takewhile(lambda row: row.role == "user", rows[index + 1 :])
                brought = [row, *filter(is_result_row, rest)]
                if start is not None:
                    turn = _whose(rows, brought, owners, first, tree)
            elif _is_an_ending(before) or not runs_last:
                turn = "other"
        owners.append(turn)
    return owners


def _whose(
    rows: list[ChatMessage],
    about: list[ChatMessage],
    owners: list[Owner],
    first: int,
    tree: str | None,
) -> Owner:
    """Whose are the cards and the background work the rows *about* bring back."""
    mixed = "unclear" in owners
    opened = _opened_by(rows[first:], owners, tree, mixed)
    own: list[bool] = []
    # Cards a wake is for whose tree does not tell. Each needs a result that does.
    untold = 0
    for row in about:
        if task_id := _background(row):
            own.append(task_id in opened)
        elif is_result_row(row):
            by_tree = _is_by_tree(row, tree, mixed)
            untold -= by_tree is None
            own.append(
                answered_review_id(row) in opened if by_tree is None else by_tree
            )
        else:
            by_trees = [_is_the_tasks(each, tree, mixed) for each in _trees_of(row)]
            untold += by_trees.count(None)
            own += [each for each in by_trees if each is not None]
    if not own or untold > 0:
        return "unclear"
    return "task" if all(own) else "unclear" if any(own) else "other"


def _is_the_tasks(tree_id: str | None, tree: str | None, mixed: bool) -> bool | None:
    """Whether what was opened in *tree_id* is the task's, or None when that does not
    tell. Another tree always tells. The task's own does not once a turn was *mixed*,
    for cards of the user's too: it can have run in the task's tree."""
    if not tree_id or not tree:
        return None
    if tree_id != tree:
        return False
    return None if mixed else True


def _is_by_tree(row: ChatMessage, tree: str | None, mixed: bool) -> bool | None:
    """``_is_the_tasks`` for the one card a late result is of."""
    return _is_the_tasks(next(iter(_trees_of(row)), None), tree, mixed)


def _trees_of(row: ChatMessage) -> list[str | None]:
    metadata = row.metadata or {}
    if is_answer_row(row) and not _background(row):
        # A wake that waited in the queue also has the tree it starts in, which is
        # that of one of its cards only.
        return metadata.get(HELD_IN_TREES_KEY) or []
    return [metadata[TREE_KEY]] if metadata.get(TREE_KEY) else []


def _background(row: ChatMessage) -> str | None:
    return (row.metadata or {}).get(BACKGROUND_TASK_KEY)


def _opened_by(
    rows: list[ChatMessage], owners: list[Owner], tree: str | None, mixed: bool
) -> set[str]:
    """The approval cards and the background subtasks the task's calls opened, as
    their results name them. The late result of an approved call is a user row,
    which only the gate marks as one. It counts when the card is the task's,
    whichever turn took it up."""
    opened: set[str] = set()
    for row, owner in zip(rows, owners):
        if row.role == "tool" and owner == "task":
            output = row.content or ""
        elif is_result_row(row) and _is_by_tree(row, tree, mixed) is not False:
            if answered_review_id(row) not in opened:
                continue
            output = late_output(row)
        else:
            continue
        result = json.loads(output, fallback=None)
        if not isinstance(result, dict):
            continue
        if result.get("type") == ResponseType.APPROVAL_REQUIRED.value:
            opened.add(str(result.get("review_id")))
        elif result.get(BACKGROUND_TASK_KEY):
            opened.add(str(result[BACKGROUND_TASK_KEY]))
    return opened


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
