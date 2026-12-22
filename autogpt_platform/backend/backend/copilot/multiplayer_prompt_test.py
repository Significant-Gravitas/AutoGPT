"""What a multiplayer chat's turn is told, and what it keeps out."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.graphiti.multiplayer import MULTIPLAYER_MEMORY_OFF
from backend.copilot.model import ChatSession
from backend.copilot.multiplayer_prompt import multiplayer_supplement
from backend.copilot.participants_db import ChatParticipant
from backend.copilot.sdk.service import _graphiti_enabled
from backend.copilot.tools.graphiti_forget import (
    MemoryForgetConfirmTool,
    MemoryForgetSearchTool,
)
from backend.copilot.tools.graphiti_search import MemorySearchTool
from backend.copilot.tools.graphiti_store import MemoryStoreTool


def _session(multiplayer: bool) -> ChatSession:
    session = ChatSession.new("alice", dry_run=False)
    session.is_multiplayer = multiplayer
    return session


def _person(user_id: str, name: str | None, role: str = "member") -> ChatParticipant:
    return ChatParticipant(
        user_id=user_id,
        role="owner" if role == "owner" else "member",
        name=name,
        email=f"{user_id}@example.invalid",
        joined_at=datetime.now(UTC),
    )


@pytest.mark.asyncio
async def test_a_multiplayer_turn_is_told_who_is_here_and_who_is_asking():
    people = [_person("alice", "Alice", "owner"), _person("bob", "Bob")]
    lookup = MagicMock(list_chat_participants=AsyncMock(return_value=people))
    with patch(
        "backend.copilot.multiplayer_prompt.chat_participants_db", return_value=lookup
    ):
        text = await multiplayer_supplement(_session(True), "bob")

    assert "- Alice (started this chat)\n- Bob" in text
    assert text.endswith("The message you are answering now is from Bob.")


@pytest.mark.asyncio
async def test_a_chat_that_is_only_its_creators_gets_nothing_added():
    lookup = MagicMock(list_chat_participants=AsyncMock())
    with patch(
        "backend.copilot.multiplayer_prompt.chat_participants_db", return_value=lookup
    ):
        assert await multiplayer_supplement(_session(False), "alice") == ""

    lookup.list_chat_participants.assert_not_awaited()


def test_personal_memory_is_off_in_a_multiplayer_chat():
    assert _graphiti_enabled("alice", _session(False))
    assert not _graphiti_enabled("alice", _session(True))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, args",
    [
        (MemorySearchTool(), {"query": "plans"}),
        (MemoryStoreTool(), {"content": "a fact"}),
        (MemoryForgetSearchTool(), {"query": "plans"}),
        (MemoryForgetConfirmTool(), {"edge_ids": ["e1"]}),
    ],
)
async def test_memory_tools_refuse_in_a_multiplayer_chat(tool, args):
    result = await tool._execute("alice", _session(True), **args)

    assert result.message == MULTIPLAYER_MEMORY_OFF
