from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest

from . import forget_marker


@pytest.mark.asyncio
async def test_a_forget_keeps_only_blocks_sent_ten_minutes_after_it_started(
    lock_redis,
) -> None:
    before = datetime.now(UTC)
    await forget_marker.note_forget("user-a")

    after = await forget_marker.keep_blocks_sent_after("user-a")

    assert after is not None
    assert before + timedelta(minutes=10) <= after
    assert after <= datetime.now(UTC) + timedelta(minutes=10)
    # Outlives every block it guards, or a long turn resumes a forgotten fact.
    lifetime = forget_marker.NOTE_LIFETIME.total_seconds()
    assert lock_redis.ttls["copilot:memory-forgot:user-a"] >= lifetime


@pytest.mark.asyncio
async def test_without_a_forget_only_blocks_older_than_a_day_go() -> None:
    await forget_marker.note_forget("user-a")

    after = await forget_marker.keep_blocks_sent_after("user-b")

    assert after is not None
    assert abs(after - (datetime.now(UTC) - timedelta(days=1))) < timedelta(minutes=1)


@pytest.mark.asyncio
async def test_a_note_older_than_a_day_counts_for_nothing(lock_redis) -> None:
    long_ago = datetime.now(UTC) - timedelta(days=3)
    lock_redis.values["copilot:memory-forgot:user-a"] = long_ago.isoformat()

    after = await forget_marker.keep_blocks_sent_after("user-a")

    assert after is not None
    assert abs(after - (datetime.now(UTC) - timedelta(days=1))) < timedelta(minutes=1)


@pytest.mark.asyncio
async def test_a_garbled_note_keeps_no_block(lock_redis) -> None:
    lock_redis.values["copilot:memory-forgot:user-a"] = "not a time"

    assert await forget_marker.keep_blocks_sent_after("user-a") is None


@pytest.mark.asyncio
async def test_a_note_that_cannot_be_read_keeps_no_block() -> None:
    down = AsyncMock(side_effect=ConnectionError("redis down"))

    with patch.object(forget_marker, "get_redis_async", down):
        assert await forget_marker.keep_blocks_sent_after("user-a") is None


@pytest.mark.asyncio
async def test_a_forget_that_cannot_be_noted_raises() -> None:
    down = AsyncMock(side_effect=ConnectionError("redis down"))

    with (
        patch.object(forget_marker, "get_redis_async", down),
        pytest.raises(forget_marker.ForgetNoteError),
    ):
        await forget_marker.note_forget("user-a")
