"""The expert admission lock serializes idle and owner turn admission."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.experts import idle_admit_lock


class _FakeRedis:
    """The four calls AsyncClusterLock makes, over a dict."""

    def __init__(self):
        self.keys: dict[str, str] = {}

    async def set(self, key, value, *, nx, ex):
        await asyncio.sleep(0)
        if nx and key in self.keys:
            return None
        self.keys[key] = value
        return True

    async def get(self, key):
        return self.keys.get(key)

    async def expire(self, key, _seconds):
        return key in self.keys

    async def eval(self, _script, _numkeys, key, owner):
        if self.keys.get(key) == owner:
            del self.keys[key]


@pytest.mark.asyncio
async def test_the_lock_is_held_and_released():
    lock = MagicMock()
    lock.owner_id = "owner"
    lock.try_acquire = AsyncMock(return_value="owner")
    lock.refresh = AsyncMock(return_value=True)
    lock.release = AsyncMock()
    with (
        patch.object(idle_admit_lock, "get_redis_async", AsyncMock()),
        patch.object(idle_admit_lock, "AsyncClusterLock", return_value=lock),
    ):
        async with idle_admit_lock.expert_admission_lock("user-1", "expert-1") as held:
            assert held is True
            assert await idle_admit_lock.admission_lock_still_held() is True
    lock.release.assert_awaited_once()
    lock.refresh.assert_awaited()


@pytest.mark.asyncio
async def test_a_lock_that_stays_taken_is_reported_as_not_held():
    lock = MagicMock()
    lock.owner_id = "owner"
    lock.try_acquire = AsyncMock(return_value="someone-else")
    lock.release = AsyncMock()
    with (
        patch.object(idle_admit_lock, "get_redis_async", AsyncMock()),
        patch.object(idle_admit_lock, "AsyncClusterLock", return_value=lock),
        patch.object(idle_admit_lock, "_WAIT_SECONDS", 0),
    ):
        async with idle_admit_lock.expert_admission_lock("user-1", "expert-1") as held:
            assert held is False
    lock.release.assert_not_awaited()


@pytest.mark.asyncio
async def test_two_admits_of_one_expert_never_hold_the_lock_together():
    together = asyncio.Barrier(2)
    inside = 0
    most_inside = 0

    async def admit():
        nonlocal inside, most_inside
        await together.wait()
        async with idle_admit_lock.expert_admission_lock("user-1", "expert-1") as held:
            assert held is True
            inside += 1
            most_inside = max(most_inside, inside)
            await asyncio.sleep(0.01)
            inside -= 1

    redis = _FakeRedis()
    with patch.object(
        idle_admit_lock, "get_redis_async", AsyncMock(return_value=redis)
    ):
        await asyncio.wait_for(asyncio.gather(admit(), admit()), timeout=10)

    assert most_inside == 1
    assert redis.keys == {}


@pytest.mark.asyncio
async def test_a_lost_lease_is_noticed_and_the_new_holder_is_left_alone():
    redis = _FakeRedis()
    with patch.object(
        idle_admit_lock, "get_redis_async", AsyncMock(return_value=redis)
    ):
        async with idle_admit_lock.expert_admission_lock("user-1", "expert-1"):
            (key,) = redis.keys
            redis.keys[key] = "someone-else"
            assert await idle_admit_lock.admission_lock_still_held() is False

    assert redis.keys == {key: "someone-else"}
