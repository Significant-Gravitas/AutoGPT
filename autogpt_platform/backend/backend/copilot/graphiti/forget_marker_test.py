from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest

from . import forget_marker
from .recall_fake_redis import FakeRedis, with_forget_record

_LONG_AGO = datetime.now(UTC) - timedelta(days=3)
_SPAN = forget_marker.RECALL_SPAN


@pytest.mark.asyncio
async def test_a_forget_keeps_out_every_block_while_it_runs(lock_redis) -> None:
    with_forget_record(lock_redis, "user-a", began=_LONG_AGO)

    async with forget_marker.forgetting("user-a"):
        assert await forget_marker.keep_blocks_sent_after("user-a") is None


@pytest.mark.asyncio
async def test_a_forget_keeps_out_blocks_sent_until_ten_minutes_after_it_ended(
    lock_redis,
) -> None:
    """A forget that ran half an hour keeps out what was recalled while it ran,
    not only what was sent ten minutes after it started."""
    with_forget_record(lock_redis, "user-a", began=_LONG_AGO)
    ended = datetime.now(UTC) - timedelta(minutes=2)
    started = ended - timedelta(minutes=30)
    clock = [started.isoformat(), ended.isoformat()]

    with patch.object(forget_marker, "_now", side_effect=clock):
        async with forget_marker.forgetting("user-a"):
            pass

    assert await forget_marker.keep_blocks_sent_after("user-a") == ended + _SPAN


@pytest.mark.asyncio
async def test_a_forget_whose_end_cannot_be_recorded_stays_running(
    lock_redis,
) -> None:
    with_forget_record(lock_redis, "user-a", began=_LONG_AGO)

    async with forget_marker.forgetting("user-a"):
        lock_redis.sadd = AsyncMock(side_effect=ConnectionError("redis down"))

    assert await forget_marker.keep_blocks_sent_after("user-a") is None


@pytest.mark.asyncio
async def test_a_record_write_that_fails_part_way_writes_nothing(lock_redis) -> None:
    """A running mark written without the record's expiry would outlive the
    forget that failed to start."""
    lock_redis.expire = AsyncMock(side_effect=ConnectionError("redis down"))

    with pytest.raises(forget_marker.ForgetNoteError):
        async with forget_marker.forgetting("user-a"):
            pass

    assert not lock_redis.sets.get(forget_marker._key("user-a"))


@pytest.mark.asyncio
async def test_a_forget_that_died_a_day_ago_still_keeps_blocks_out(
    lock_redis,
) -> None:
    """It may have retracted facts before it died; a block recalled before
    that is under a day old for a while yet."""
    died = datetime.now(UTC) - timedelta(hours=30)
    with_forget_record(lock_redis, "user-a", began=_LONG_AGO, running=[died])

    assert await forget_marker.keep_blocks_sent_after("user-a") is None


@pytest.mark.asyncio
async def test_a_forget_s_end_takes_out_the_ones_that_no_longer_count(
    lock_redis,
) -> None:
    now = datetime.now(UTC)
    old, recent = now - timedelta(days=3), now - timedelta(hours=30)
    with_forget_record(
        lock_redis,
        "user-a",
        began=now - timedelta(days=9),
        ended=[old, recent],
        running=[old, recent],
    )

    with patch.object(forget_marker, "_now", return_value=now.isoformat()):
        async with forget_marker.forgetting("user-a"):
            pass

    left = with_forget_record(
        FakeRedis(),
        "user-a",
        began=now - timedelta(days=9),
        ended=[recent, now],
        running=[recent],
    )
    assert lock_redis.sets == left.sets


@pytest.mark.asyncio
async def test_a_forget_ends_when_the_record_cannot_be_pruned(lock_redis) -> None:
    with_forget_record(lock_redis, "user-a", began=_LONG_AGO)

    async with forget_marker.forgetting("user-a"):
        read = lock_redis.smembers
        lock_redis.smembers = AsyncMock(side_effect=ConnectionError("redis down"))
    lock_redis.smembers = read

    assert await forget_marker.keep_blocks_sent_after("user-a") is not None


@pytest.mark.asyncio
async def test_a_record_redis_lost_keeps_no_block_until_its_new_one_has_run(
    lock_redis,
) -> None:
    """A forget the lost record held is gone with it, so the restore cannot
    tell a session sent before it; the new record keeps blocks out for as long
    as a recall takes to reach the session."""
    assert await forget_marker.keep_blocks_sent_after("user-a") is None

    after = await forget_marker.keep_blocks_sent_after("user-a")

    assert after is not None
    assert after >= datetime.now(UTC) + _SPAN - timedelta(minutes=1)


@pytest.mark.asyncio
async def test_without_a_forget_only_blocks_older_than_a_day_go(lock_redis) -> None:
    with_forget_record(lock_redis, "user-a", began=_LONG_AGO)
    with_forget_record(lock_redis, "user-b", began=_LONG_AGO)
    async with forget_marker.forgetting("user-a"):
        pass

    after = await forget_marker.keep_blocks_sent_after("user-b")

    assert after is not None
    assert abs(after - (datetime.now(UTC) - timedelta(days=1))) < timedelta(minutes=1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "member",
    [
        "ended|not a time",
        "ended|2026-12-01T12:00:00",
        "running|2026-12-01T12:00:00|x",
        "since|2026-12-01T12:00:00",
    ],
    ids=[
        "garbled",
        "ended-without-timezone",
        "running-without-timezone",
        "since-without-timezone",
    ],
)
async def test_a_damaged_record_keeps_no_block(lock_redis, member) -> None:
    with_forget_record(lock_redis, "user-a", began=_LONG_AGO)
    lock_redis.sets[forget_marker._key("user-a")].add(member)

    assert await forget_marker.keep_blocks_sent_after("user-a") is None


@pytest.mark.asyncio
async def test_a_record_that_cannot_be_read_keeps_no_block() -> None:
    down = AsyncMock(side_effect=ConnectionError("redis down"))

    with patch.object(forget_marker, "get_redis_async", down):
        assert await forget_marker.keep_blocks_sent_after("user-a") is None


@pytest.mark.asyncio
async def test_a_forget_that_cannot_be_recorded_raises_and_runs_nothing() -> None:
    down = AsyncMock(side_effect=ConnectionError("redis down"))
    ran = False

    with (
        patch.object(forget_marker, "get_redis_async", down),
        pytest.raises(forget_marker.ForgetNoteError),
    ):
        async with forget_marker.forgetting("user-a"):
            ran = True

    assert not ran
