from datetime import datetime, timezone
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


def test_window_start_is_monday_or_midnight() -> None:
    assert expert_spend.window_start("week", WEDNESDAY) == datetime(
        2026, 9, 7, tzinfo=timezone.utc
    )
    assert expert_spend.window_start("day", WEDNESDAY) == datetime(
        2026, 9, 9, tzinfo=timezone.utc
    )


@pytest.mark.asyncio
async def test_add_spend_feeds_both_windows(mocker) -> None:
    redis = MagicMock(incrbyfloat=AsyncMock(), expire=AsyncMock())
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.add_weekly_spend("e", 7)

    assert [c.args for c in redis.incrbyfloat.await_args_list] == [
        (expert_spend.spend_key("e", "week"), 7),
        (expert_spend.spend_key("e", "day"), 7),
    ]


@pytest.mark.asyncio
async def test_reset_clears_both_windows(mocker) -> None:
    redis = MagicMock(delete=AsyncMock())
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.reset_weekly_spend("e")

    assert redis.delete.await_count == 2
    for window in ("week", "day"):
        key = expert_spend.spend_key("e", window)
        redis.delete.assert_any_await(key, f"{{{key}}}:contributions")


@pytest.mark.asyncio
async def test_get_spend_reads_the_requested_window_and_clamps(mocker) -> None:
    redis = MagicMock(get=AsyncMock(return_value=b"-3"))
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    assert await expert_spend.get_spend("e", "day") == 0

    redis.get.assert_awaited_once_with(expert_spend.spend_key("e", "day"))


@pytest.mark.asyncio
async def test_fractional_spend_accumulates_instead_of_rounding(mocker) -> None:
    """A chat turn under a credit must still count: it is added as a float and
    the whole-credit view rounds only the running total."""
    redis = MagicMock(incrbyfloat=AsyncMock(), expire=AsyncMock())
    mocker.patch.object(expert_spend, "get_redis_async", AsyncMock(return_value=redis))

    await expert_spend.add_weekly_spend("e", 0.4)

    assert [c.args for c in redis.incrbyfloat.await_args_list] == [
        (expert_spend.spend_key("e", "week"), 0.4),
        (expert_spend.spend_key("e", "day"), 0.4),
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
            expert_spend.spend_key(expert_id, "week"),
            expert_spend.spend_key(expert_id, "day"),
        )
