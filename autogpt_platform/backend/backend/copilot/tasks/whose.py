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

from backend.copilot.model import ChatMessage, ChatSessionInfo, is_routine_run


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


def creators_turns(
    rows: list[ChatMessage],
    creator_id: str,
    *,
    turn_started: datetime | None = None,
    first_owner: str | None = None,
    own_row_id: str | None = None,
) -> list[ChatMessage]:
    """*rows* less every turn another participant of a shared chat sent.

    A turn runs from a user row that names its sender to the next one. A user
    row with no author (a follow-up sent while a turn ran) belongs to the turn
    it joins. Rows read before any user row belong to *first_owner*'s turn
    (the creator's when unknown). The turn being kept is the creator's own:
    its rows from *turn_started* on, up to another participant's named row,
    which opens a turn of theirs (after a Stop, the kept turn's end can fall
    after the next turn's rows); and from *own_row_id* on, the row it
    answers, saved before the turn began, with no author on a row saved
    before the queue and a held call's wake named their sender.
    Another participant's turns skip the keeper, so the chat's reading point
    does not move past them, and none of their rows may start or tie the
    creator's task."""
    kept: list[ChatMessage] = []
    owner = first_owner
    kept_from = turn_started
    for row in rows:
        if own_row_id is not None and row.id == own_row_id:
            owner = creator_id
        elif row.role == "user" and row.author_user_id is not None:
            owner = row.author_user_id
            if owner != creator_id and _from(row, kept_from):
                kept_from = None
        if owner in (None, creator_id) or _from(row, kept_from):
            kept.append(row)
    return kept


def _from(row: ChatMessage, moment: datetime | None) -> bool:
    if moment is None:
        return False
    return row.created_at is None or row.created_at >= moment
