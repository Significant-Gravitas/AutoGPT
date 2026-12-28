"""Whose turns keep tasks: only the chat's creator's, never in a team's chat.

A task is its creator's own (``ExpertTask.userId`` is the chat's creator), so
in a chat others take part in, a turn someone else sent touches no task. A
team's expert works alone in a member's chat, and its routines run in chats
nobody can reply in, so neither keeps a task. The keeper, the start during
the reply and the to-do note ask here; the engines and the processor
(``executor/processor._keeps_tasks``) hold to the same rule before them.
"""

from backend.copilot.model import ChatSessionInfo, is_routine_run


def keeps_tasks(session: ChatSessionInfo, user_id: str | None) -> bool:
    """Whether a turn *user_id* sent in *session* may touch tasks: the chat's
    creator's own turn, in a chat that is neither with a team's expert nor a
    run of its routine."""
    if not user_id or session.user_id != user_id:
        return False
    return not session.metadata.team_expert and not is_routine_run(session.metadata)
