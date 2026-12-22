"""Session lock reentry and endpoint cache repair."""

from contextlib import asynccontextmanager

import pytest
from pytest_mock import MockerFixture

from backend.copilot import model as chat_model
from backend.copilot.model import (
    ChatSession,
    get_chat_session,
    update_session_llm_endpoint,
)
from backend.util.exceptions import RedisError


@pytest.mark.asyncio
async def test_a_nested_session_read_reuses_the_lock_already_held(
    mocker: MockerFixture,
) -> None:
    acquires = 0

    class Lock:
        async def acquire(self, blocking: bool = True) -> bool:
            nonlocal acquires
            acquires += 1
            return True

        async def release(self) -> None:
            return None

    redis = mocker.MagicMock()
    redis.lock.return_value = Lock()
    mocker.patch(
        "backend.copilot.model.get_redis_async", mocker.AsyncMock(return_value=redis)
    )
    mocker.patch(
        "backend.copilot.model._get_session_from_cache",
        mocker.AsyncMock(return_value=None),
    )
    stored = ChatSession.new("user-1", dry_run=False, session_id="session-1")
    mocker.patch(
        "backend.copilot.model._get_session_from_db",
        mocker.AsyncMock(return_value=stored),
    )
    mocker.patch("backend.copilot.model.cache_chat_session", mocker.AsyncMock())
    mocker.patch(
        "backend.copilot.model.may_read_chat", mocker.AsyncMock(return_value=True)
    )

    async with chat_model._get_session_lock("session-1") as locked:
        assert locked
        loaded = await get_chat_session("session-1", "user-1")

    assert loaded is stored
    assert acquires == 1


@pytest.mark.asyncio
async def test_endpoint_cache_repair_fails_when_write_and_eviction_both_fail(
    mocker: MockerFixture,
) -> None:
    @asynccontextmanager
    async def acquired_lock(_session_id: str):
        yield True

    db = mocker.MagicMock()
    db.update_chat_session_llm_endpoint = mocker.AsyncMock(return_value=True)
    mocker.patch("backend.copilot.model.chat_db", return_value=db)
    mocker.patch("backend.copilot.model._get_session_lock", new=acquired_lock)
    mocker.patch(
        "backend.copilot.model._get_session_from_cache",
        mocker.AsyncMock(side_effect=RuntimeError("cache write failed")),
    )
    mocker.patch(
        "backend.copilot.model.invalidate_session_cache",
        mocker.AsyncMock(return_value=False),
    )

    with pytest.raises(RedisError, match="cached endpoint"):
        await update_session_llm_endpoint("session-1", "user-1", "ollama", "qwen3")
