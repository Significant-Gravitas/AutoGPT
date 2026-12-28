"""Whose turns keep tasks: only the chat's creator's, never in a team's chat.

A task is its creator's own (``ExpertTask.userId`` is the chat's creator), so
in a chat others take part in, a turn someone else sent touches no task. A
team's expert works alone in a member's chat, and its routines run in chats
nobody can reply in, so neither keeps a task. The keeper, the start during
the reply, the to-do note, both engines' task switch for the turn and the
processor (``executor/processor._keeps_tasks``) all ask here.
"""

from datetime import datetime

from backend.copilot.model import ChatMessage, ChatSessionInfo, is_routine_run


def keeps_tasks(session: ChatSessionInfo, user_id: str | None) -> bool:
    """Whether a turn *user_id* sent in *session* may touch tasks: the chat's
    creator's own turn, in a chat that is neither with a team's expert nor a
    run of its routine."""
    if not user_id or session.user_id != user_id:
        return False
    return not session.metadata.team_expert and not is_routine_run(session.metadata)


def creators_turns(
    rows: list[ChatMessage],
    creator_id: str,
    *,
    turn_started: datetime | None = None,
    first_owner: str | None = None,
) -> list[ChatMessage]:
    """*rows* less every turn another participant of a shared chat sent.

    A turn runs from a user row that names its sender to the next one. A user
    row with no author (a follow-up sent while a turn ran, or a turn that
    waited in the queue) belongs to the turn it joins. Rows read before any
    user row belong to *first_owner*'s turn (the creator's when unknown), and
    rows from *turn_started* on are the turn being kept, the creator's own.
    Another participant's turns skip the keeper, so the chat's reading point
    does not move past them, and none of their rows may start or tie the
    creator's task."""
    kept: list[ChatMessage] = []
    owner = first_owner
    for row in rows:
        if row.role == "user" and row.author_user_id is not None:
            owner = row.author_user_id
        if owner in (None, creator_id) or _from(row, turn_started):
            kept.append(row)
    return kept


def _from(row: ChatMessage, moment: datetime | None) -> bool:
    if moment is None:
        return False
    return row.created_at is None or row.created_at >= moment
