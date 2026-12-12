"""Which chats another chat opened, and whose task their work is.

Two kinds of thread carry ``delegated_by_session_id`` without having been
handed over for good:

- a subtask thread (``run_sub_session``) keeps its caller's Expert, and the
  chat that started it keeps the task (``works_for_another_chat``);
- a teammate's thread (``delegate_to_expert``, a new hire's first task) is a
  different Expert's: the work given there is that Expert's task, with a
  pointer in the chat that gave it (``is_teammate_thread``).

Kept apart from ``start`` so the review alert can ask it without importing
the keeper's start path, which reaches the approval gate.
"""

from backend.copilot.model import ChatSessionInfo


def works_for_another_chat(session: ChatSessionInfo) -> bool:
    """A subtask thread: the chat that started it keeps the task, so nothing
    here starts one. A handed-over chat and a teammate's thread own their
    work."""
    return _opened_by_another_chat(session) and (
        session.expert_id == session.metadata.delegated_by_expert_id
    )


def is_teammate_thread(session: ChatSessionInfo) -> bool:
    """A thread another chat delegated to a different Expert."""
    return _opened_by_another_chat(session) and (
        session.expert_id != session.metadata.delegated_by_expert_id
    )


def _opened_by_another_chat(session: ChatSessionInfo) -> bool:
    metadata = session.metadata
    return bool(
        metadata.delegated_by_session_id and not metadata.handed_off_from_expert_id
    )
