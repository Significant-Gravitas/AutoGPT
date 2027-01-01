from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import pytest_asyncio
from redis.crc import key_slot

from backend.data import expert_spend
from backend.data.redis_client import get_redis_async

# A Wednesday in ISO week 37; that week starts on Monday 2026-09-07.
WEDNESDAY = datetime(2026, 9, 9, 15, 30, tzinfo=timezone.utc)
# The 5-hour window WEDNESDAY falls in: windows run back to back from the
# Unix epoch, and 2026-09-09 15:00 UTC is 99,387 * 5 hours after it.
WEDNESDAY_WINDOW = datetime(2026, 9, 9, 15, tzinfo=timezone.utc)


class _Clock:
    """What the counters' clock reads; a test moves it to cross a window."""

    def __init__(self, now: datetime) -> None:
        self.now = now


@pytest.fixture(autouse=True)
def clock(monkeypatch) -> _Clock:
    """The counters' clock, pinned so a test's write and its expected key fall
    in the same week, day and 5-hour window until the test moves it."""
    pinned = _Clock(WEDNESDAY)

    class _Pinned(datetime):
        @classmethod
        def now(cls, tz=None):
            return pinned.now

    monkeypatch.setattr(expert_spend, "datetime", _Pinned)
    return pinned


@pytest_asyncio.fixture
async def expert_id() -> AsyncIterator[str]:
    """An expert of the test's own on the stack's Redis, and its keys gone
    when the test ends."""
    expert = f"exp-{uuid4().hex}"
    yield expert
    redis = await get_redis_async()
    async for key in redis.scan_iter(match=f"*{expert}*"):
        await redis.delete(key)


async def _spend(expert: str) -> dict[str, int]:
    return {
        window: await expert_spend.get_spend(expert, window)
        for window in expert_spend.ALL_WINDOWS
    }


def test_keys_bucket_by_window() -> None:
    assert expert_spend.spend_key("e", "week", WEDNESDAY) == "expert-spend:e:2026-W37"
    assert expert_spend.spend_key("e", "day", WEDNESDAY) == "expert-spend:e:2026-09-09"
    assert expert_spend.weekly_spend_key("e", WEDNESDAY) == "expert-spend:e:2026-W37"
    assert (
        expert_spend.spend_key("e", "fivehour", WEDNESDAY)
        == "expert-spend:e:5h-2026-09-09T15"
    )


def test_window_start_is_monday_or_midnight() -> None:
    assert expert_spend.window_start("week", WEDNESDAY) == datetime(
        2026, 9, 7, tzinfo=timezone.utc
    )
    assert expert_spend.window_start("day", WEDNESDAY) == datetime(
        2026, 9, 9, tzinfo=timezone.utc
    )


def test_window_end_for_day_and_week() -> None:
    assert expert_spend.window_end("day", WEDNESDAY) == datetime(
        2026, 9, 10, tzinfo=timezone.utc
    )
    assert expert_spend.window_end("week", WEDNESDAY) == datetime(
        2026, 9, 14, tzinfo=timezone.utc
    )


@pytest.mark.parametrize("hours", [0, 1, 4, 5, 9, 10, 23, 24, 47, 101])
def test_every_five_hour_window_is_five_hours_long(hours: int) -> None:
    """Every window is five hours, the last one of a UTC day included, and
    the windows follow one another with no gap or overlap."""
    now = WEDNESDAY_WINDOW + timedelta(hours=hours, minutes=59)

    start = expert_spend.window_start("fivehour", now)
    end = expert_spend.window_end("fivehour", now)

    assert end - start == timedelta(hours=5)
    assert start <= now < end
    assert (start - WEDNESDAY_WINDOW) % timedelta(hours=5) == timedelta(0)


def test_a_five_hour_window_runs_across_midnight() -> None:
    """24 is not a multiple of 5, so one window a day spans midnight UTC."""
    before = datetime(2026, 9, 9, 23, 30, tzinfo=timezone.utc)
    after = datetime(2026, 9, 10, 0, 30, tzinfo=timezone.utc)

    assert expert_spend.spend_key("e", "fivehour", before) == expert_spend.spend_key(
        "e", "fivehour", after
    )
    assert expert_spend.window_end("fivehour", before) == datetime(
        2026, 9, 10, 1, tzinfo=timezone.utc
    )


def test_adjacent_five_hour_windows_have_different_keys() -> None:
    end = expert_spend.window_end("fivehour", WEDNESDAY)

    assert expert_spend.spend_key(
        "e", "fivehour", end - timedelta(microseconds=1)
    ) != expert_spend.spend_key("e", "fivehour", end)


@pytest.mark.parametrize("window", expert_spend.ALL_WINDOWS)
def test_a_counter_and_its_reset_count_share_a_cluster_slot(window) -> None:
    """One script reads and writes both, which Redis Cluster allows only for
    keys on the same slot."""
    counter = expert_spend.spend_key(f"exp-{uuid4().hex}", window, WEDNESDAY)

    assert key_slot(expert_spend._resets_key(counter).encode()) == key_slot(
        counter.encode()
    )


@pytest.mark.asyncio
async def test_a_charge_lands_in_every_window(expert_id: str) -> None:
    await expert_spend.add_weekly_spend(expert_id, 7)

    assert await _spend(expert_id) == {"week": 7, "day": 7, "fivehour": 7}


@pytest.mark.asyncio
async def test_the_sync_writer_lands_in_every_window(expert_id: str) -> None:
    expert_spend.add_weekly_spend_sync(expert_id, 7)

    assert await _spend(expert_id) == {"week": 7, "day": 7, "fivehour": 7}


@pytest.mark.asyncio
async def test_a_whole_charge_lands_after_a_fractional_one(expert_id: str) -> None:
    """Redis refuses INCRBY on a key that holds a fraction, so a block charge
    after a sub-credit chat turn would be dropped."""
    await expert_spend.add_weekly_spend(expert_id, 0.4)
    await expert_spend.add_weekly_spend(expert_id, 5)
    assert await expert_spend.get_spend(expert_id, "week") == 6
    await expert_spend.add_weekly_spend(expert_id, 0.7)
    assert await expert_spend.get_spend(expert_id, "week") == 7


@pytest.mark.asyncio
async def test_a_refund_never_takes_a_window_below_zero(expert_id: str) -> None:
    """A refund bigger than the counter must not bank credit against new
    work: the next charge counts in full."""
    charge = await expert_spend.add_weekly_spend(expert_id, 3)
    await expert_spend.add_weekly_spend(expert_id, -10, refund_of=charge)
    assert await _spend(expert_id) == {"week": 0, "day": 0, "fivehour": 0}

    await expert_spend.add_weekly_spend(expert_id, 4)

    assert await _spend(expert_id) == {"week": 4, "day": 4, "fivehour": 4}


@pytest.mark.asyncio
async def test_a_refund_comes_off_every_window_its_charge_is_still_in(
    expert_id: str,
) -> None:
    charge = await expert_spend.add_weekly_spend(expert_id, 10)

    await expert_spend.add_weekly_spend(expert_id, -4, refund_of=charge)

    assert await _spend(expert_id) == {"week": 6, "day": 6, "fivehour": 6}


@pytest.mark.asyncio
async def test_a_refund_skips_a_window_reset_after_its_charge(
    expert_id: str, clock: _Clock
) -> None:
    """Charge, reset the daily window, charge again, then a refund for the
    first charge: the reset already cleared that charge from the day, so the
    day keeps counting the new one in full. The other windows take it."""
    charge = await expert_spend.add_weekly_spend(expert_id, 10)
    clock.now += timedelta(minutes=1)
    assert await expert_spend.reset_window_spend(expert_id, "day")
    clock.now += timedelta(minutes=1)
    await expert_spend.add_weekly_spend(expert_id, 5)

    await expert_spend.add_weekly_spend(expert_id, -4, refund_of=charge)

    assert await _spend(expert_id) == {"week": 11, "day": 5, "fivehour": 11}


@pytest.mark.asyncio
async def test_a_refund_skips_a_charge_its_reset_cleared_whatever_the_clocks_say(
    expert_id: str, clock: _Clock
) -> None:
    """The owner's Reset reads its clock, then a run is charged with a later
    clock, and the charge is counted before the Reset clears the window. The
    Reset cleared that charge, so a refund for it must leave the new work
    counted after the Reset alone, though the charge's clock is the later."""
    reset_clock = clock.now
    clock.now += timedelta(seconds=1)
    charge = await expert_spend.add_weekly_spend(expert_id, 10)
    clock.now = reset_clock
    assert await expert_spend.reset_window_spend(expert_id, "fivehour")
    clock.now += timedelta(seconds=2)
    await expert_spend.add_weekly_spend(expert_id, 5)

    await expert_spend.add_weekly_spend(expert_id, -4, refund_of=charge)

    assert await expert_spend.get_spend(expert_id, "fivehour") == 5


@pytest.mark.asyncio
async def test_a_refund_skips_a_window_that_rolled_over_after_its_charge(
    expert_id: str, clock: _Clock
) -> None:
    charge = await expert_spend.add_weekly_spend(expert_id, 10)
    # The same day and week, the next 5-hour window.
    clock.now = expert_spend.window_end("fivehour", clock.now) + timedelta(minutes=1)
    await expert_spend.add_weekly_spend(expert_id, 5)

    await expert_spend.add_weekly_spend(expert_id, -4, refund_of=charge)

    assert await _spend(expert_id) == {"week": 11, "day": 11, "fivehour": 5}


@pytest.mark.asyncio
async def test_a_refund_for_a_charge_after_the_reset_counts(
    expert_id: str, clock: _Clock
) -> None:
    assert await expert_spend.reset_window_spend(expert_id, "day")
    clock.now += timedelta(minutes=1)
    charge = await expert_spend.add_weekly_spend(expert_id, 5)

    await expert_spend.add_weekly_spend(expert_id, -2, refund_of=charge)

    assert await expert_spend.get_spend(expert_id, "day") == 3


@pytest.mark.asyncio
async def test_a_refund_without_its_charges_receipt_leaves_every_window_alone(
    expert_id: str, clock: _Clock
) -> None:
    """A run charged before its executor restarted is refunded by the next
    one, which has no receipt for the charge: nothing says which windows, if
    any, still hold it, so new spend in them keeps counting in full."""
    await expert_spend.add_weekly_spend(expert_id, 10)
    clock.now = expert_spend.window_end("fivehour", clock.now) + timedelta(minutes=1)
    await expert_spend.add_weekly_spend(expert_id, 5)

    await expert_spend.add_weekly_spend(expert_id, -4)

    assert await _spend(expert_id) == {"week": 15, "day": 15, "fivehour": 5}


@pytest.mark.asyncio
async def test_a_charge_no_counter_took_has_no_receipt(mocker) -> None:
    mocker.patch.object(
        expert_spend, "get_redis_async", AsyncMock(side_effect=ConnectionError("down"))
    )

    assert await expert_spend.add_weekly_spend("e", 5) is None


@pytest.mark.asyncio
async def test_resume_clears_every_window(expert_id: str) -> None:
    await expert_spend.add_weekly_spend(expert_id, 9)

    await expert_spend.reset_weekly_spend(expert_id)

    assert await _spend(expert_id) == {"week": 0, "day": 0, "fivehour": 0}


@pytest.mark.asyncio
async def test_a_reset_clears_only_its_own_window(expert_id: str) -> None:
    await expert_spend.add_weekly_spend(expert_id, 9)

    assert await expert_spend.reset_window_spend(expert_id, "fivehour") is True

    assert await _spend(expert_id) == {"week": 9, "day": 9, "fivehour": 0}


@pytest.mark.asyncio
async def test_a_reset_reports_a_redis_failure(mocker) -> None:
    mocker.patch.object(
        expert_spend, "get_redis_async", AsyncMock(side_effect=ConnectionError("down"))
    )

    assert await expert_spend.reset_window_spend("e", "day") is False


@pytest.mark.asyncio
async def test_a_failed_read_holds_up_no_work_and_is_shown_as_unknown(mocker) -> None:
    mocker.patch.object(
        expert_spend, "get_redis_async", AsyncMock(side_effect=ConnectionError("down"))
    )

    assert await expert_spend.get_spend("e", "day") == 0
    assert await expert_spend.read_spend("e", "day") is None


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
