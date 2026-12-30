"""Whose turn a read that starts mid-turn is in (``keeper._owner_before``)."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from pytest_mock import MockerFixture

from backend.copilot.model import ChatMessage, ChatSessionInfo
from backend.copilot.tasks import keeper
from backend.copilot.tasks.keeper import TurnEnd
from backend.copilot.tasks.whose import WAKE_ROW_KEY
from backend.copilot.trial_cost_context import TrialCostContext

BASE = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
CREATOR = "creator-1"
GUEST = "guest-1"


def _row(sequence: int, role: str, **fields: object) -> ChatMessage:
    return ChatMessage(
        id=f"msg-{sequence}",
        role=role,
        content=f"row {sequence}",
        sequence=sequence,
        created_at=BASE + timedelta(seconds=sequence),
        **fields,
    )


def _queued(sequence: int, sender: str) -> ChatMessage:
    """A user row as the queue saves it: no author, its sender in the usage
    it runs under."""
    attribution = TrialCostContext(user_id=sender, trial_id=None)
    return _row(
        sequence,
        "user",
        metadata={"cost_context": attribution.model_dump(mode="json")},
    )


def _chat() -> MagicMock:
    return MagicMock(spec=ChatSessionInfo, user_id=CREATOR, is_multiplayer=True)


def _turn() -> TurnEnd:
    return MagicMock(spec=TurnEnd, session_id="chat-1", user_id=CREATOR)


@pytest.fixture
def earlier_rows(mocker: MockerFixture):
    """The rows before the read, as one page."""

    def serve(rows: list[ChatMessage]) -> AsyncMock:
        page = MagicMock(messages=rows, has_more=False)
        chats = MagicMock(get_chat_messages_paginated=AsyncMock(return_value=page))
        mocker.patch.object(keeper, "chat_db", return_value=chats)
        return chats.get_chat_messages_paginated

    return serve


@pytest.mark.asyncio
async def test_a_read_inside_the_creators_queued_turn_is_theirs(earlier_rows):
    """The creator's queued row carries no author; the look-back must still
    find it, not the guest's named row before it."""
    earlier_rows(
        [
            _row(1, "user", author_user_id=GUEST),
            _row(2, "assistant"),
            _queued(3, CREATOR),
        ]
    )

    owner = await keeper._owner_before(_turn(), _chat(), [_row(4, "assistant")])

    assert owner == CREATOR


@pytest.mark.asyncio
async def test_a_read_inside_a_wake_is_the_creators(earlier_rows):
    earlier_rows(
        [
            _row(1, "user", author_user_id=GUEST),
            _row(2, "assistant"),
            _row(3, "user", metadata={WAKE_ROW_KEY: True}),
        ]
    )

    owner = await keeper._owner_before(_turn(), _chat(), [_row(4, "assistant")])

    assert owner == CREATOR


@pytest.mark.asyncio
async def test_a_read_inside_a_participants_turn_is_theirs(earlier_rows):
    earlier_rows([_row(1, "user", author_user_id=GUEST), _row(2, "assistant")])

    owner = await keeper._owner_before(_turn(), _chat(), [_row(3, "assistant")])

    assert owner == GUEST
