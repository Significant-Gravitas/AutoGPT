"""The expert admission lock serializes idle and owner turn admission."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.experts import idle_admit_lock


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
