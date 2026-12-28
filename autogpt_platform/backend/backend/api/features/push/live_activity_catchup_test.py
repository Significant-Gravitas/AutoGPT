"""Tests for ending an activity whose turn ended before its token arrived."""

from datetime import datetime, timezone
from typing import Literal
from unittest.mock import AsyncMock

import pytest

from backend.api.features.push import live_activity_catchup
from backend.copilot.stream_registry import ActiveSession

STARTED_AT = 1_800_000_000.0


def turn(
    status: Literal["running", "completed", "failed"],
    *,
    created_at: float = STARTED_AT + 1,
    user_id: str = "user-1",
    cancelled: bool = False,
) -> ActiveSession:
    return ActiveSession(
        session_id="chat-1",
        user_id=user_id,
        tool_call_id="call-1",
        tool_name="chat",
        status=status,
        created_at=datetime.fromtimestamp(created_at, timezone.utc),
        cancelled=cancelled,
    )


@pytest.fixture
def finish(mocker) -> AsyncMock:
    return mocker.patch.object(
        live_activity_catchup, "finish_live_activities", new_callable=AsyncMock
    )


def read_turn(mocker, meta: ActiveSession | None) -> None:
    mocker.patch.object(
        live_activity_catchup.stream_registry,
        "get_session",
        new_callable=AsyncMock,
        return_value=meta,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "created_at"),
    [
        ("completed", STARTED_AT + 1),
        ("failed", STARTED_AT + 1),
        # The turn started a moment before the phone started the activity.
        ("completed", STARTED_AT - 1.5),
    ],
)
async def test_finishes_a_turn_that_ended_before_the_token(
    mocker, finish, status, created_at
):
    read_turn(mocker, turn(status, created_at=created_at))

    await live_activity_catchup.catch_up("user-1", "chat-1", STARTED_AT)

    finish.assert_awaited_once_with("user-1", "chat-1", status, False, "chat")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "meta",
    [
        None,
        turn("running"),
        # The turn on record is an older one; the phone's turn is still queued.
        turn("completed", created_at=STARTED_AT - 60),
        # A short turn just before: the phone's own has not started yet.
        turn("completed", created_at=STARTED_AT - 3),
        # Never another user's turn.
        turn("completed", user_id="user-2"),
    ],
)
async def test_leaves_the_activity_alone(mocker, finish, meta):
    read_turn(mocker, meta)

    await live_activity_catchup.catch_up("user-1", "chat-1", STARTED_AT)

    finish.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_stopped_turn_ends_as_stopped(mocker, finish):
    read_turn(mocker, turn("failed", cancelled=True))

    await live_activity_catchup.catch_up("user-1", "chat-1", STARTED_AT)

    finish.assert_awaited_once_with("user-1", "chat-1", "failed", True, "chat")


@pytest.mark.asyncio
async def test_a_failed_read_is_logged_not_raised(mocker, finish):
    mocker.patch.object(
        live_activity_catchup.stream_registry,
        "get_session",
        new_callable=AsyncMock,
        side_effect=ConnectionError("redis down"),
    )

    await live_activity_catchup.catch_up("user-1", "chat-1", STARTED_AT)

    finish.assert_not_awaited()
