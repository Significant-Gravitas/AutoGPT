"""Whose turns keep tasks: only the chat's creator's, never in a team's chat.

A task is its creator's own (``ExpertTask.userId`` is the chat's creator), so
in a chat others take part in, a turn someone else sent touches no task, nor
does the chat such a turn delegates or hands work to (``keeps_no_tasks``),
though it is opened under that participant. A team's expert works alone in a
member's chat, and its routines run in chats nobody can reply in, so neither
keeps a task. The keeper, the start during the reply, the to-do note, both
engines' task switch for the turn and the processor
(``executor/processor._keeps_tasks``) all ask here.
"""

from datetime import datetime
from typing import Literal, TypedDict

from pydantic import ValidationError

from backend.copilot.model import ChatMessage, ChatSessionInfo, is_routine_run
from backend.copilot.trial_cost_context import TrialCostContext

# The usage a queued turn runs under, on every row ``turn_queue`` saves.
_QUEUED_ROW_KEY = "cost_context"
# On the user row a held call's answered card wakes the chat with
# (``gate/held.wake``), which only the chat's creator can send.
WAKE_ROW_KEY = "held_calls_answered"


def keeps_tasks(session: ChatSessionInfo, user_id: str | None) -> bool:
    """Whether a turn *user_id* sent in *session* may touch tasks: the chat's
    creator's own turn, in a chat that is neither with a team's expert nor a
    run of its routine, nor opened by a turn that kept no tasks."""
    if not user_id or session.user_id != user_id:
        return False
    metadata = session.metadata
    return not (
        metadata.team_expert or metadata.keeps_no_tasks or is_routine_run(metadata)
    )


class TaskKeeping(TypedDict, total=False):
    keeps_no_tasks: Literal[True]


def handed_over_task_keeping(session: ChatSessionInfo, user_id: str) -> TaskKeeping:
    """What to pass ``create_chat_session`` for a chat a turn *user_id* sent in
    *session* opens to delegate or hand work to: ``keeps_no_tasks`` only when
    that turn keeps none, so every other chat is created as before tasks."""
    if keeps_tasks(session, user_id):
        return {}
    return {"keeps_no_tasks": True}


def creators_turns(
    rows: list[ChatMessage],
    creator_id: str,
    *,
    turn_started: datetime | None = None,
    first_owner: str | None = None,
    own_row_id: str | None = None,
) -> list[ChatMessage]:
    """*rows* less every turn another participant of a shared chat sent.

    A turn runs from a user row that names its sender (``sender``) to the
    next one. A user row that names none (a follow-up sent while a turn ran)
    belongs to the turn it joins. Rows read before any user row belong to
    *first_owner*'s turn (the creator's when unknown). The turn being kept is
    the creator's own: its rows from *turn_started* on, up to another
    participant's named row, which opens a turn of theirs (after a Stop, the
    kept turn's end can fall after the next turn's rows); and from
    *own_row_id* on, the row it answers, saved before the turn began (a held
    call's wake names no sender).
    Another participant's turns skip the keeper, so the chat's reading point
    does not move past them, and none of their rows may start or tie the
    creator's task."""
    kept: list[ChatMessage] = []
    owner = first_owner
    kept_from = turn_started
    for row in rows:
        named = opener(row, creator_id)
        if own_row_id is not None and row.id == own_row_id:
            owner = creator_id
        elif named is not None:
            owner = named
            if owner != creator_id and _from(row, kept_from):
                kept_from = None
        if owner in (None, creator_id) or _from(row, kept_from):
            kept.append(row)
    return kept


def opener(row: ChatMessage, creator_id: str) -> str | None:
    """Who opens a turn at *row*: its sender (``sender``), or the chat's
    creator for a held call's wake, which names neither. None when the row
    opens no turn of its own (a reply, or a follow-up sent mid-turn)."""
    if row.role == "user" and (row.metadata or {}).get(WAKE_ROW_KEY):
        return creator_id
    return sender(row)


def sender(row: ChatMessage) -> str | None:
    """Who sent user row *row*, when the row says. The chat route names its
    author; a turn that waited in the queue is saved with none, as dev saves
    it, but runs under its sender's usage (``turn_queue.enqueue_turn`` stores
    it, and only the sender's own can be captured there)."""
    if row.role != "user":
        return None
    if row.author_user_id is not None:
        return row.author_user_id
    queued = (row.metadata or {}).get(_QUEUED_ROW_KEY)
    if queued is None:
        return None
    try:
        return TrialCostContext.model_validate(queued).user_id
    except ValidationError:
        return None


def _from(row: ChatMessage, moment: datetime | None) -> bool:
    if moment is None:
        return False
    return row.created_at is None or row.created_at >= moment
