"""What Otto is told about the people in a multiplayer chat.

Only a multiplayer chat gets this, at the very end of its system prompt, so
every other chat's prompt, and its cache, stays as it was.
"""

from backend.copilot.model import ChatSession
from backend.copilot.participants_db import ChatParticipant
from backend.data.db_accessors import chat_participants_db


async def multiplayer_supplement(session: ChatSession, sender_id: str | None) -> str:
    """Who is in the chat and who sent the message being answered; empty for
    a chat that is only its creator's."""
    if not session.is_multiplayer or not sender_id:
        return ""
    people = await chat_participants_db().list_chat_participants(session.session_id)
    sender = next((p for p in people if p.user_id == sender_id), None)
    roster = "\n".join(f"- {_line(person)}" for person in people)
    return (
        "\n\n## People in this chat\n"
        "Several people share this chat. Each message you answer runs as the "
        "person who sent it: their access, their connected accounts and their "
        "spending. Earlier messages may be from any of them, and everyone here "
        "reads your replies and anything you fetch.\n"
        f"{roster}\n"
        f"The message you are answering now is from {_name(sender)}."
    )


def _line(person: ChatParticipant) -> str:
    if person.role == "owner":
        return f"{_name(person)} (started this chat)"
    return _name(person)


def _name(person: ChatParticipant | None) -> str:
    if person is None:
        return "someone who has since left this chat"
    return person.name or person.email or "someone in this chat"
