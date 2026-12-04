"""Whether a chat's work belongs to the chat that delegated it.

Kept apart from ``start`` so the review alert can ask it without importing
the keeper's start path, which reaches the approval gate.
"""

from backend.copilot.model import ChatSessionInfo


def works_for_another_chat(session: ChatSessionInfo) -> bool:
    """A delegated thread or a subtask: the chat that started it keeps the
    task, so nothing here starts one. A handed-over chat owns its work."""
    metadata = session.metadata
    return bool(
        metadata.delegated_by_session_id and not metadata.handed_off_from_expert_id
    )
