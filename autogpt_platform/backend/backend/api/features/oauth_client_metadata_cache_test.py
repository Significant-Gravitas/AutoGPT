"""The Redis markers that say how long a client's metadata document, or its
refusal, stands."""

import asyncio
from typing import Optional

import pytest

from backend.api.features import oauth_client_metadata_cache
from backend.api.features.oauth_client_metadata_cache import (
    mark_fresh,
    recent_refusal,
    remember_refusal,
    still_fresh,
)

CLIENT_ID = "https://agents.example/oauth/client.json"


class _FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.expiries: dict[str, int] = {}

    async def exists(self, key: str) -> int:
        return int(key in self.values)

    async def get(self, key: str) -> Optional[str]:
        return self.values.get(key)

    async def set(self, key: str, value: str, ex: int) -> None:
        self.values[key] = value
        self.expiries[key] = ex


@pytest.mark.asyncio
async def test_a_fresh_copy_and_a_refusal_are_kept_apart(
    monkeypatch: pytest.MonkeyPatch,
):
    redis = _FakeRedis()

    async def connect() -> _FakeRedis:
        return redis

    monkeypatch.setattr(oauth_client_metadata_cache, "get_redis_async", connect)

    assert not await still_fresh(CLIENT_ID)
    assert await recent_refusal(CLIENT_ID) is None

    await remember_refusal(CLIENT_ID, "it answered HTTP 404", 300)

    assert await recent_refusal(CLIENT_ID) == "it answered HTTP 404"
    assert not await still_fresh(CLIENT_ID)
    await mark_fresh(CLIENT_ID, 600)
    assert await still_fresh(CLIENT_ID)
    assert sorted(redis.expiries.values()) == [300, 600]


@pytest.mark.asyncio
async def test_when_redis_cant_answer_the_document_is_fetched_again(
    monkeypatch: pytest.MonkeyPatch,
):
    async def unavailable() -> None:
        raise ConnectionError("Redis is down")

    monkeypatch.setattr(oauth_client_metadata_cache, "get_redis_async", unavailable)

    assert not await still_fresh(CLIENT_ID)
    assert await recent_refusal(CLIENT_ID) is None
    await mark_fresh(CLIENT_ID, 600)
    await remember_refusal(CLIENT_ID, "it answered HTTP 404", 300)


@pytest.mark.asyncio
async def test_a_connection_that_never_comes_counts_against_the_time_too(
    monkeypatch: pytest.MonkeyPatch,
):
    """A cold connection during an outage can wait through its own retries,
    and a consent page would wait on each of them."""

    async def never_connects() -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(oauth_client_metadata_cache, "get_redis_async", never_connects)
    monkeypatch.setattr(oauth_client_metadata_cache, "REDIS_TIMEOUT_SECONDS", 0.05)

    # The outer bound only stops a regression hanging the run.
    assert not await asyncio.wait_for(still_fresh(CLIENT_ID), timeout=10)
    assert await asyncio.wait_for(recent_refusal(CLIENT_ID), timeout=10) is None
    await asyncio.wait_for(mark_fresh(CLIENT_ID, 600), timeout=10)
