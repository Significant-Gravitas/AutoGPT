"""The earliest user message is loaded even when the chat window starts later."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from prisma.models import ChatMessage as PrismaChatMessage

from backend.copilot.db import get_first_user_message_in_session


def _row() -> PrismaChatMessage:
    return PrismaChatMessage(
        id="msg-1",
        createdAt=datetime.now(UTC),
        sessionId="sess-1",
        role="user",
        content="<env_context>\nallowed_root: /work/one\n</env_context>\nhi",
        sequence=1,
        toolCalls=None,
        name=None,
        toolCallId=None,
        refusal=None,
        functionCall=None,
    )


@pytest.mark.asyncio
async def test_the_first_user_message_is_the_earliest_one():
    find_first = AsyncMock(return_value=_row())
    with patch.object(
        PrismaChatMessage,
        "prisma",
        return_value=AsyncMock(find_first=find_first),
    ):
        message = await get_first_user_message_in_session("sess-1")

    assert message is not None
    assert message.sequence == 1
    find_first.assert_awaited_once_with(
        where={"sessionId": "sess-1", "role": "user"},
        order={"sequence": "asc"},
    )


@pytest.mark.asyncio
async def test_a_chat_with_no_user_message_has_no_first_message():
    with patch.object(
        PrismaChatMessage,
        "prisma",
        return_value=AsyncMock(find_first=AsyncMock(return_value=None)),
    ):
        assert await get_first_user_message_in_session("sess-1") is None
