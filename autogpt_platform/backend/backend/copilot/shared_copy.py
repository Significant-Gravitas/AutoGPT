"""Share a chat with people as a new multiplayer chat.

A private chat can hold things only its creator should see, so it is never
opened to others in place. Sharing it makes a new chat in the same
organization and team, which starts with as much of the history as the person
sharing chooses: all of it, from one of the user messages on, or none.

Copied user messages lose the context the server put in front of them (the
creator's profile, memory and working directory): that was written for the
creator, and in the new chat it would read as if it described whoever asks.
Reports from the creator's other chats are left out for the same reason.
"""

from collections import Counter
from typing import Any, Literal
from uuid import uuid4

from prisma.models import ChatMessage as PrismaChatMessage
from prisma.types import ChatMessageWhereInput
from pydantic import BaseModel

from backend.copilot import db as chat_db
from backend.copilot import participants_db
from backend.copilot.db import MAX_LOADED_CHAT_MESSAGES
from backend.copilot.model import ChatMessage, ChatSessionInfo
from backend.copilot.pending_messages import is_report_row
from backend.copilot.service import strip_injected_context_for_display

History = Literal["all", "from_message", "none"]


class HistoryChoiceError(ValueError):
    """The history asked for can't start a shared chat."""


class SharedCopyPreview(BaseModel):
    message_count: int
    tools_used: dict[str, int]


async def preview_shared_copy(
    session_id: str, history: History, from_sequence: int | None
) -> SharedCopyPreview:
    """What the people added would see: how many messages, and which tools
    produced results in them (a connected account's tool shows up here)."""
    rows = await _history(session_id, history, from_sequence)
    tools = Counter(
        call["function"]["name"]
        for row in rows
        for call in ChatMessage.from_db(row).tool_calls or []
        if isinstance(call.get("function"), dict) and call["function"].get("name")
    )
    return SharedCopyPreview(message_count=len(rows), tools_used=dict(tools))


async def share_as_copy(
    source: ChatSessionInfo,
    shared_by: str,
    user_ids: list[str],
    history: History,
    from_sequence: int | None,
) -> str:
    """The new multiplayer chat's id. Raises HistoryChoiceError, or
    participants_db.ChatFullError when that many people can't join."""
    if len(set(user_ids) - {shared_by}) + 1 > participants_db.MAX_CHAT_PARTICIPANTS:
        raise participants_db.ChatFullError(
            f"A chat holds at most {participants_db.MAX_CHAT_PARTICIPANTS} people."
        )
    rows = await _history(source.session_id, history, from_sequence)
    session_id = str(uuid4())
    await chat_db.create_chat_session(
        session_id,
        shared_by,
        organization_id=source.organization_id,
        team_id=source.team_id,
    )
    if source.title:
        await chat_db.update_chat_session_title(session_id, shared_by, source.title)
    if rows:
        await chat_db.add_chat_messages_batch(
            session_id,
            [_copied(ChatMessage.from_db(row), source.user_id) for row in rows],
            start_sequence=0,
        )
    await participants_db.add_chat_participants(
        session_id, shared_by, shared_by, user_ids
    )
    return session_id


async def _history(
    session_id: str, history: History, from_sequence: int | None
) -> list[PrismaChatMessage]:
    if history == "none":
        return []
    where: ChatMessageWhereInput = {"sessionId": session_id}
    if history == "from_message":
        # Starting on a user message keeps every tool result after its call.
        start = await PrismaChatMessage.prisma().find_first(
            where={"sessionId": session_id, "sequence": from_sequence, "role": "user"}
        )
        if from_sequence is None or start is None or _is_report(start):
            raise HistoryChoiceError("Start from one of the messages people sent.")
        where["sequence"] = {"gte": from_sequence}
    rows = await PrismaChatMessage.prisma().find_many(
        where=where, order={"sequence": "asc"}, take=MAX_LOADED_CHAT_MESSAGES + 1
    )
    if len(rows) > MAX_LOADED_CHAT_MESSAGES:
        raise HistoryChoiceError(
            "That is too much history to share. Start from a later message."
        )
    return [row for row in rows if not _is_report(row)]


def _is_report(row: PrismaChatMessage) -> bool:
    return isinstance(row.metadata, dict) and is_report_row(row.metadata)


def _copied(message: ChatMessage, creator_id: str) -> dict[str, Any]:
    is_user = message.role == "user"
    content = message.content
    if is_user and content is not None:
        content = strip_injected_context_for_display(content)
    return {
        "role": message.role,
        "content": content,
        "name": message.name,
        "tool_call_id": message.tool_call_id,
        "refusal": message.refusal,
        "tool_calls": message.tool_calls,
        "function_call": message.function_call,
        "duration_ms": message.duration_ms,
        "model": message.model,
        "author_user_id": (message.author_user_id or creator_id) if is_user else None,
    }
