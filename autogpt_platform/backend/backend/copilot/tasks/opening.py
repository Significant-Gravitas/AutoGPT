"""The rows a task's start and title are read from: a chat's first row the
customer typed, and the work in a row another chat sent."""

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.signals import ask_text, is_typed_by_customer
from backend.data.db_accessors import chat_db

# The handed-over message is a child chat's first row; a few cover a kickoff.
_FIRST_ROWS = 5


async def first_typed_row(session_id: str, user_id: str) -> ChatMessage | None:
    """The first row the customer typed in the chat, among its first few."""
    page = await chat_db().get_chat_messages_paginated(
        session_id,
        limit=_FIRST_ROWS,
        user_id=user_id,
        after_sequence=0,
        before_sequence=_FIRST_ROWS,
    )
    if page is None:
        return None
    return next((row for row in page.messages if is_typed_by_customer(row)), None)


def work_text(row: ChatMessage) -> str:
    """The work in a row another chat sent, without the bracketed notes the
    platform puts in front of it ("[Delegated task from Otto, ...]",
    "[Context: ...]"); the row's own words when nothing else is left."""
    parts = [part.strip() for part in ask_text(row).split("\n\n")]
    while len(parts) > 1 and parts[0].startswith("[") and parts[0].endswith("]"):
        parts.pop(0)
    return "\n\n".join(parts).strip()
