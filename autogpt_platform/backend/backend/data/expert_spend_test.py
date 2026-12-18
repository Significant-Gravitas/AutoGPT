from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data import expert_spend

# A Wednesday in ISO week 37; that week starts on Monday 2026-09-07.
WEDNESDAY = datetime(2026, 9, 9, 15, 30, tzinfo=timezone.utc)


@pytest.fixture
def frozen_now(mocker):
    """Pin the module's clock so live-key tests cannot straddle a boundary."""

    class _Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return WEDNESDAY

    mocker.patch.object(expert_spend, "datetime", _Frozen)
    return WEDNESDAY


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
async def test_add_spend_feeds_every_window(mocker, frozen_now) -> None:
    redis = MagicMock(incrby=AsyncMock(return_value=7), expire=AsyncMock())
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.add_weekly_spend("e", 7)

    assert [c.args for c in redis.incrby.await_args_list] == [
        (expert_spend.spend_key("e", "week"), 7),
        (expert_spend.spend_key("e", "day"), 7),
        (expert_spend.spend_key("e", "fivehour"), 7),
    ]


@pytest.mark.asyncio
async def test_reset_clears_every_window(mocker, frozen_now) -> None:
    redis = MagicMock(delete=AsyncMock())
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.reset_weekly_spend("e")

    redis.delete.assert_awaited_once_with(
        expert_spend.spend_key("e", "week"),
        expert_spend.spend_key("e", "day"),
        expert_spend.spend_key("e", "fivehour"),
    )


@pytest.mark.asyncio
async def test_reset_window_clears_only_that_window(mocker, frozen_now) -> None:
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
async def test_get_spend_reads_the_requested_window_and_clamps(
    mocker, frozen_now
) -> None:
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
async def test_a_refund_never_drives_a_window_below_zero(mocker, frozen_now) -> None:
    """A refund reconciled after an owner reset (or in a later window than its
    charge) must not bank credit against new work."""
    redis = MagicMock(
        incrby=AsyncMock(side_effect=[-3, 2, -1]),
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


def test_a_refund_never_drives_a_window_below_zero_sync(mocker, frozen_now) -> None:
    redis = MagicMock()
    redis.incrby.side_effect = [-3, 2, -1]
    mocker.patch.object(expert_spend, "get_redis", return_value=redis)

    expert_spend.add_weekly_spend_sync("e", -4)

    assert [c.args for c in redis.set.call_args_list] == [
        (expert_spend.spend_key("e", "week"), 0),
        (expert_spend.spend_key("e", "fivehour"), 0),
    ]


@pytest.mark.asyncio
async def test_a_charge_is_never_floored(mocker, frozen_now) -> None:
    redis = MagicMock(
        incrby=AsyncMock(return_value=9), set=AsyncMock(), expire=AsyncMock()
    )
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.add_weekly_spend("e", 9)

    redis.set.assert_not_awaited()
