from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from backend.data import expert_spend
from backend.data.redis_client import get_redis_async

# A Wednesday in ISO week 37; that week starts on Monday 2026-09-07.
WEDNESDAY = datetime(2026, 9, 9, 15, 30, tzinfo=timezone.utc)


class _OnWednesday(datetime):
    """``datetime`` whose ``now`` is WEDNESDAY, so every key a test writes and
    reads falls in one week and one day."""

    @classmethod
    def now(cls, tz=None):
        return WEDNESDAY


@pytest.fixture(autouse=True)
def on_wednesday(monkeypatch) -> None:
    """The counters' clock, pinned so a test's write and its expected key fall
    in the same week and day."""
    monkeypatch.setattr(expert_spend, "datetime", _OnWednesday)


def test_keys_bucket_by_window() -> None:
    assert expert_spend.spend_key("e", "week", WEDNESDAY) == "expert-spend:e:2026-W37"
    assert expert_spend.spend_key("e", "day", WEDNESDAY) == "expert-spend:e:2026-09-09"
    assert expert_spend.weekly_spend_key("e", WEDNESDAY) == "expert-spend:e:2026-W37"
    # 15:30 UTC is the 15:00 to 20:00 bucket (index 3).
    assert (
        expert_spend.spend_key("e", "fivehour", WEDNESDAY)
        == "expert-spend:e:2026-09-09-H3"
    )


@pytest.mark.parametrize(
    ("hour", "bucket_start", "bucket_end"),
    [
        (0, 0, 5),
        (4, 0, 5),
        (5, 5, 10),
        (14, 10, 15),
        (19, 15, 20),
        (23, 20, 24),
    ],
)
def test_five_hour_buckets_are_fixed_to_the_utc_day(
    hour: int, bucket_start: int, bucket_end: int
) -> None:
    now = datetime(2026, 9, 9, hour, 59, tzinfo=timezone.utc)
    day = datetime(2026, 9, 9, tzinfo=timezone.utc)

    assert expert_spend.window_start("fivehour", now) == day + timedelta(
        hours=bucket_start
    )
    assert expert_spend.window_end("fivehour", now) == day + timedelta(hours=bucket_end)


def test_adjacent_five_hour_buckets_have_different_keys() -> None:
    before = datetime(2026, 9, 9, 4, 59, tzinfo=timezone.utc)
    after = datetime(2026, 9, 9, 5, 0, tzinfo=timezone.utc)

    assert expert_spend.spend_key("e", "fivehour", before) != expert_spend.spend_key(
        "e", "fivehour", after
    )


def test_window_end_for_day_and_week() -> None:
    assert expert_spend.window_end("day", WEDNESDAY) == datetime(
        2026, 9, 10, tzinfo=timezone.utc
    )
    assert expert_spend.window_end("week", WEDNESDAY) == datetime(
        2026, 9, 14, tzinfo=timezone.utc
    )


def test_window_start_is_monday_or_midnight() -> None:
    assert expert_spend.window_start("week", WEDNESDAY) == datetime(
        2026, 9, 7, tzinfo=timezone.utc
    )
    assert expert_spend.window_start("day", WEDNESDAY) == datetime(
        2026, 9, 9, tzinfo=timezone.utc
    )


@pytest.mark.asyncio
async def test_add_spend_feeds_every_window(mocker) -> None:
    redis = MagicMock(incrbyfloat=AsyncMock(return_value=7.0), expire=AsyncMock())
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.add_weekly_spend("e", 7)

    assert [c.args for c in redis.incrbyfloat.await_args_list] == [
        (expert_spend.spend_key("e", "week"), 7),
        (expert_spend.spend_key("e", "day"), 7),
        (expert_spend.spend_key("e", "fivehour"), 7),
    ]


@pytest.mark.asyncio
async def test_reset_clears_every_window(mocker) -> None:
    redis = MagicMock(delete=AsyncMock())
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.reset_weekly_spend("e")

    redis.delete.assert_awaited_once_with(
        expert_spend.spend_key("e", "week"),
        expert_spend.spend_key("e", "day"),
        expert_spend.spend_key("e", "fivehour"),
    )


@pytest.mark.asyncio
async def test_reset_window_clears_only_that_window(mocker) -> None:
    redis = MagicMock(delete=AsyncMock())
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    assert await expert_spend.reset_window_spend("e", "fivehour") is True

    redis.delete.assert_awaited_once_with(expert_spend.spend_key("e", "fivehour"))


@pytest.mark.asyncio
async def test_reset_window_reports_a_redis_failure(mocker) -> None:
    redis = MagicMock(delete=AsyncMock(side_effect=ConnectionError("down")))
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    assert await expert_spend.reset_window_spend("e", "day") is False


@pytest.mark.asyncio
async def test_get_spend_reads_the_requested_window_and_clamps(mocker) -> None:
    redis = MagicMock(get=AsyncMock(return_value=b"-3"))
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    assert await expert_spend.get_spend("e", "day") == 0

    redis.get.assert_awaited_once_with(expert_spend.spend_key("e", "day"))


@pytest.mark.asyncio
async def test_get_spend_reads_the_bucket_of_the_clock_it_is_given(mocker) -> None:
    redis = MagicMock(get=AsyncMock(return_value=b"5"))
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))
    just_before_midnight = datetime(2026, 9, 9, 23, 59, 59, tzinfo=timezone.utc)

    assert await expert_spend.get_spend("e", "day", just_before_midnight) == 5

    redis.get.assert_awaited_once_with(
        expert_spend.spend_key("e", "day", just_before_midnight)
    )


@pytest.mark.asyncio
async def test_a_refund_never_drives_a_window_below_zero(mocker) -> None:
    """A refund reconciled after an owner reset (or in a later window than its
    charge) must not bank credit against new work."""
    redis = MagicMock(
        incrbyfloat=AsyncMock(side_effect=[-3.0, 2.0, -1.0]),
        set=AsyncMock(),
        expire=AsyncMock(),
    )
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.add_weekly_spend("e", -4)

    # Only the windows that went negative are floored.
    assert [c.args for c in redis.set.await_args_list] == [
        (expert_spend.spend_key("e", "week"), 0),
        (expert_spend.spend_key("e", "fivehour"), 0),
    ]


def test_a_refund_never_drives_a_window_below_zero_sync(mocker) -> None:
    redis = MagicMock()
    redis.incrbyfloat.side_effect = [-3.0, 2.0, -1.0]
    mocker.patch.object(expert_spend, "get_redis", return_value=redis)

    expert_spend.add_weekly_spend_sync("e", -4)

    assert [c.args for c in redis.set.call_args_list] == [
        (expert_spend.spend_key("e", "week"), 0),
        (expert_spend.spend_key("e", "fivehour"), 0),
    ]


@pytest.mark.asyncio
async def test_a_charge_is_never_floored(mocker) -> None:
    redis = MagicMock(
        incrbyfloat=AsyncMock(return_value=9.0), set=AsyncMock(), expire=AsyncMock()
    )
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.add_weekly_spend("e", 9)

    redis.set.assert_not_awaited()


@pytest.mark.asyncio
async def test_fractional_spend_accumulates_instead_of_rounding(mocker) -> None:
    """A chat turn under a credit must still count: it is added as a float and
    the whole-credit view rounds only the running total."""
    redis = MagicMock(incrbyfloat=AsyncMock(return_value=0.4), expire=AsyncMock())
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.add_weekly_spend("e", 0.4)

    assert [c.args for c in redis.incrbyfloat.await_args_list] == [
        (expert_spend.spend_key("e", "week"), 0.4),
        (expert_spend.spend_key("e", "day"), 0.4),
        (expert_spend.spend_key("e", "fivehour"), 0.4),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stored", "credits"),
    [
        # Part of a credit counts as a whole one, as billing charges it.
        (b"12.75", 13),
        (b"0.4", 1),
        (b"12", 12),
        # A float sum of exact amounts (0.2 + 2.2 + 0.6) is not a credit more.
        (b"3.0000000000000004", 3),
    ],
)
async def test_spend_reads_a_float_counter_as_whole_credits(
    mocker, stored: bytes, credits: int
) -> None:
    redis = MagicMock(get=AsyncMock(return_value=stored))
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    assert await expert_spend.get_spend("e", "week") == credits


@pytest.mark.asyncio
async def test_a_whole_charge_lands_after_a_fractional_one() -> None:
    """Against the stack's Redis: INCRBY refuses a key that holds a fraction,
    so a block charge after a sub-credit chat turn would be dropped."""
    expert_id = f"exp-{uuid4().hex}"
    try:
        await expert_spend.add_weekly_spend(expert_id, 0.4)
        await expert_spend.add_weekly_spend(expert_id, 5)
        assert await expert_spend.get_spend(expert_id, "week") == 6
        await expert_spend.add_weekly_spend(expert_id, 0.7)
        assert await expert_spend.get_spend(expert_id, "week") == 7
    finally:
        await (await get_redis_async()).delete(
            *(expert_spend.spend_key(expert_id, w) for w in expert_spend.ALL_WINDOWS)
        )
