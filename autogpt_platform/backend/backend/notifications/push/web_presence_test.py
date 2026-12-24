"""Web tabs reporting that they are in use, read back as the user's presence."""

import time
from unittest.mock import AsyncMock

import pytest
from fakeredis.aioredis import FakeRedis

from backend.notifications.push import web_presence


@pytest.fixture
def redis(mocker) -> FakeRedis:
    fake = FakeRedis(decode_responses=True)
    mocker.patch.object(web_presence, "get_redis_async", AsyncMock(return_value=fake))
    return fake


@pytest.mark.asyncio
async def test_a_tab_in_use_makes_the_user_present_until_it_is_hidden(redis):
    await web_presence.report_web_tab("u1", "tab-a", active=True)
    await web_presence.report_web_tab("u1", "tab-b", active=True)
    assert await web_presence.is_active_on_web("u1")
    assert not await web_presence.is_active_on_web("u2")

    await web_presence.report_web_tab("u1", "tab-a", active=False)
    assert await web_presence.is_active_on_web("u1")

    await web_presence.report_web_tab("u1", "tab-b", active=False)
    assert not await web_presence.is_active_on_web("u1")


@pytest.mark.asyncio
async def test_a_tab_that_stopped_reporting_no_longer_counts(redis):
    stale = time.time() - web_presence.PRESENCE_TTL.total_seconds() - 1
    await redis.zadd("push:web_presence:u1", {"closed-tab": stale})

    assert not await web_presence.is_active_on_web("u1")

    # The next report drops the old tab, so the set does not grow.
    await web_presence.report_web_tab("u1", "tab-a", active=True)
    assert await redis.zrange("push:web_presence:u1", 0, -1) == ["tab-a"]


@pytest.mark.asyncio
async def test_an_unreadable_presence_lets_the_phone_ring(mocker):
    mocker.patch.object(
        web_presence, "get_redis_async", AsyncMock(side_effect=ConnectionError())
    )

    assert not await web_presence.is_active_on_web("u1")
