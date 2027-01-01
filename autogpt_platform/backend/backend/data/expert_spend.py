"""Per-expert credit spend counters (issue #13717, SECRT-2599).

Redis is the hot-path store: billing increments on every charge that carries
an expert-attributed execution context, and the budget gate reads it before
starting a scheduled/triggered run. The durable source of truth remains
CreditTransaction joined through AgentGraphExecution.expertId — these
counters are a cache, safe to lose (a lost key under-counts one window's
spend, which only ever errs in the user's favor).

A chat turn's cost counts too, except for an expert a team owns: its limits are in
the organization's credits, which thinking doesn't use.

Every charge lands in three buckets: the ISO week the weekly budget
enforces, the UTC day, and a 5-hour window. The 5-hour windows run back to
back from the Unix epoch, so every one is exactly five hours long and their
start times move through the day. The optional daily and 5-hour limits and
the spend-approval window read from these.

A charge returns a ``SpendReceipt`` naming the counters it was counted in, so
the part of it given back later comes off those counters only (see
``add_weekly_spend``).
"""

import asyncio
import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, cast

from pydantic import BaseModel

from backend.data.redis_client import get_redis, get_redis_async

logger = logging.getLogger(__name__)

SpendWindow = Literal["week", "day", "fivehour"]

ALL_WINDOWS: tuple[SpendWindow, ...] = ("week", "day", "fivehour")

FIVE_HOURS = timedelta(hours=5)
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)

# Keys outlive the window they track so a just-rolled-over one is still
# readable for display.
_KEY_TTL_SECONDS: dict[SpendWindow, int] = {
    "week": 14 * 24 * 3600,
    "day": 2 * 24 * 3600,
    "fivehour": 2 * 24 * 3600,
}

# How long each spend may take that is read alone, once reading all at once failed.
READ_ALONE_SECONDS = 1.0

# KEYS[1] is a window's counter, KEYS[2] how many times an owner has reset
# it. ARGV is the credits to add, the counter's TTL, and for a refund the
# reset count its charge was counted under (empty for a charge). A refund is
# dropped when a reset has cleared its charge since. The floor is in the same
# script so a charge landing between a refund's decrement and the floor is
# never overwritten. Returns the reset count the write was counted under, or
# -1 for a dropped refund.
_ADD_SPEND = """
local resets = tonumber(redis.call('GET', KEYS[2]) or '0')
if ARGV[3] ~= '' and tonumber(ARGV[3]) ~= resets then
    return -1
end
if tonumber(redis.call('INCRBYFLOAT', KEYS[1], ARGV[1])) < 0 then
    redis.call('SET', KEYS[1], '0')
end
redis.call('EXPIRE', KEYS[1], ARGV[2])
return resets
"""

# Clears a counter and counts the reset in one step, so every charge is
# either cleared by the reset or counted after it, whatever the clocks of
# the processes involved say. ARGV[1] is the counter's TTL.
_RESET_SPEND = """
redis.call('DEL', KEYS[1])
redis.call('INCR', KEYS[2])
redis.call('EXPIRE', KEYS[2], ARGV[1])
return 1
"""


class SpendReceipt(BaseModel):
    """The counters a charge was counted in, each with the reset count it was
    counted under. A refund of the charge comes off these counters only, and
    only while they are still the current window and no reset has cleared
    the charge (``add_weekly_spend``). Charges and refunds made in the same
    process pass it along; nothing stores it."""

    counted: dict[str, int]


def spend_now() -> datetime:
    """The counters' clock. Whatever shows spend next to a window's reset
    time reads both at this one instant, so they describe the same window."""
    return datetime.now(timezone.utc)


def weekly_spend_key(expert_id: str, now: datetime | None = None) -> str:
    return spend_key(expert_id, "week", now)


def spend_key(expert_id: str, window: SpendWindow, now: datetime | None = None) -> str:
    now = now or spend_now()
    if window == "day":
        return f"expert-spend:{expert_id}:{now:%Y-%m-%d}"
    if window == "fivehour":
        return f"expert-spend:{expert_id}:5h-{window_start(window, now):%Y-%m-%dT%H}"
    year, week, _ = now.isocalendar()
    return f"expert-spend:{expert_id}:{year}-W{week:02d}"


def window_start(window: SpendWindow, now: datetime | None = None) -> datetime:
    """First instant of the bucket ``now`` falls in (UTC)."""
    now = now or spend_now()
    if window == "fivehour":
        return _EPOCH + (now - _EPOCH) // FIVE_HOURS * FIVE_HOURS
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if window == "day":
        return day
    return day - timedelta(days=day.weekday())


def window_end(window: SpendWindow, now: datetime | None = None) -> datetime:
    """First instant after the bucket ``now`` falls in (UTC): when the
    counter next starts from zero on its own."""
    start = window_start(window, now)
    if window == "fivehour":
        return start + FIVE_HOURS
    if window == "day":
        return start + timedelta(days=1)
    return start + timedelta(days=7)


async def add_weekly_spend(
    expert_id: str, amount: float, *, refund_of: SpendReceipt | None = None
) -> SpendReceipt | None:
    """Add *amount* credits to the expert's current week, day and 5-hour
    counters. It may be fractional (a chat turn that cost under a credit) or
    negative (a run settled for less than was charged up front).

    A charge returns its receipt, the counters it was counted in; None when
    none took it. A refund (negative *amount*) comes off only the counters in
    *refund_of*, its charge's receipt, that are still the current window and
    that no reset has cleared since: any other counter never held the charge,
    so taking the refund from it would hide new spend. Without a receipt a
    refund leaves every counter alone, since nothing says which of them, if
    any, holds its charge; they then count the refunded credits until the
    window ends. No counter goes below zero. Never raises — a metering failure
    must not fail the charge that triggered it."""
    if amount == 0:
        return None
    counted: dict[str, int] = {}
    try:
        redis = await get_redis_async()
        for key, args in _spend_writes(expert_id, amount, refund_of):
            resets = await cast(
                Any, redis.eval(_ADD_SPEND, 2, key, _resets_key(key), *args)
            )
            if int(resets) >= 0:
                counted[key] = int(resets)
    except Exception as e:
        logger.warning(
            f"Failed to record spend for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )
    return _receipt(amount, counted)


def add_weekly_spend_sync(expert_id: str, amount: float) -> SpendReceipt | None:
    """Sync variant for the pre-flight charge path (``charge_usage`` runs
    on a worker thread with the sync clients). Charges only; same receipt
    and never-raises contract."""
    if amount <= 0:
        return None
    counted: dict[str, int] = {}
    try:
        redis = get_redis()
        for key, args in _spend_writes(expert_id, amount, None):
            counted[key] = int(
                cast(Any, redis.eval(_ADD_SPEND, 2, key, _resets_key(key), *args))
            )
    except Exception as e:
        logger.warning(
            f"Failed to record spend for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )
    return _receipt(amount, counted)


async def reset_weekly_spend(expert_id: str) -> bool:
    """Zero every current counter (week, day and 5-hour). Called when the
    user resumes a paused expert: keeping the count would re-pause her on the
    next gate check, making Resume a no-op until the ISO week rolls over.
    Billing is unaffected — only the guardrail's counters restart. Every
    counter is tried even when another fails; returns False when any of them
    could not be reset, so the caller can tell the user to try again. Never
    raises."""
    return not await _reset(expert_id, ALL_WINDOWS)


async def reset_window_spend(expert_id: str, window: SpendWindow) -> bool:
    """Zero one window's counter (the per-limit reset button). Returns False
    when Redis failed so the caller can tell the user to retry. Billing is
    unaffected; only the guardrail restarts."""
    return not await _reset(expert_id, (window,))


async def approve_spend(expert_id: str, window: SpendWindow) -> bool:
    """Let an expert a team owns go on past the approval threshold for the rest
    of the current window, whichever member it works for. False when it could
    not be kept, so the caller can say to try again."""
    key = _approved_key(spend_key(expert_id, window))
    try:
        redis = await get_redis_async()
        await redis.set(key, "1", ex=_KEY_TTL_SECONDS[window])
    except Exception as e:
        logger.warning(
            f"Failed to approve spend for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )
        return False
    return True


async def spend_approved(
    expert_id: str, window: SpendWindow, now: datetime | None = None
) -> bool:
    """Whether more spend was approved in the window *now* falls in; False when
    that can't be read, as nobody is known to have said yes."""
    try:
        redis = await get_redis_async()
        key = _approved_key(spend_key(expert_id, window, now))
        return await redis.get(key) is not None
    except Exception as e:
        logger.warning(
            f"Failed to read the spend approval of expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )
        return False


async def get_weekly_spend(expert_id: str) -> int:
    return await get_spend(expert_id, "week")


async def get_spend(
    expert_id: str, window: SpendWindow, now: datetime | None = None
) -> int:
    """:func:`read_spend`, with 0 for one that can't be read (errs open — a gate
    must not block runs because Redis hiccuped)."""
    return await read_spend(expert_id, window, now) or 0


async def read_spend(
    expert_id: str, window: SpendWindow, now: datetime | None = None
) -> int | None:
    """Current-window spend in whole credits; None on any read failure, for
    whoever shows it. Clamped to non-negative, as a guard against any counter left
    below zero.

    Chat turns add fractions of a credit, and part of a credit counts as a
    whole one, as billing charges it (``credit_billing.credits_for``): 3.6
    credits read as 4, so a few cents of chat never show as nothing, and the
    budget gate can pause an expert up to a credit before its exact spend
    reaches the budget. The counter is rounded to a millionth of a credit
    first, so a float sum of
    exact amounts (0.2 + 2.2 + 0.6 is 3.0000000000000004) is not pushed up a
    whole credit by its last bit.
    """
    try:
        redis = await get_redis_async()
        return _whole_credits(await redis.get(spend_key(expert_id, window, now)))
    except Exception as e:
        logger.warning(
            f"Failed to read spend for expert #{expert_id}: " f"{type(e).__name__}: {e}"
        )
        return None


class WindowSpend(BaseModel):
    """What an expert has spent in a window, None when that can't be read, and whether
    more was approved in it."""

    spent: int | None = None
    approved: bool = False


async def read_spends(
    expert_ids: list[str], window: SpendWindow, now: datetime | None = None
) -> dict[str, WindowSpend]:
    """:func:`read_spend` and :func:`spend_approved` of all of them, read at once."""
    now = now or spend_now()
    spent = {expert_id: spend_key(expert_id, window, now) for expert_id in expert_ids}
    if not spent:
        return {}
    kept = await _read_kept([*spent.values(), *map(_approved_key, spent.values())])
    return {
        expert_id: WindowSpend(
            spent=_spent_of(kept[key], expert_id) if key in kept else None,
            approved=kept.get(_approved_key(key)) is not None,
        )
        for expert_id, key in spent.items()
    }


def _spent_of(counter: str | bytes | None, expert_id: str) -> int | None:
    """None for one that is no number, so that only this expert's spend is unknown."""
    try:
        return _whole_credits(counter)
    except (ValueError, OverflowError) as e:
        logger.warning(f"The spend kept for expert #{expert_id} is no number: {e}")
        return None


async def _read_kept(keys: list[str]) -> dict[str, str | bytes | None]:
    """What is kept under each of *keys*, without those that can't be read."""
    try:
        redis = await get_redis_async()
    except Exception as e:
        logger.warning(f"No spend can be read: {type(e).__name__}: {e}")
        return {}
    try:
        return dict(zip(keys, await redis.mget_nonatomic(keys)))
    except Exception as e:
        logger.warning(f"Failed to read spend at once: {type(e).__name__}: {e}")
    # A part of the cluster that is down fails all of them, so each is asked for alone.
    # With all of it down none answers, and nobody waits longer for many than for one.
    alone = await asyncio.gather(
        *(asyncio.wait_for(redis.get(key), READ_ALONE_SECONDS) for key in keys),
        return_exceptions=True,
    )
    read = {
        key: value
        for key, value in zip(keys, alone)
        if not isinstance(value, BaseException)
    }
    logger.warning(f"Read alone, {len(keys) - len(read)} of {len(keys)} gave no answer")
    return read


def _whole_credits(counter: str | bytes | None) -> int:
    return max(0, math.ceil(round(float(counter or 0), 6)))


async def get_reset_count(
    expert_id: str, window: SpendWindow, now: datetime | None = None
) -> int:
    """How many times the owner has reset the window *now* falls in, so far;
    0 on any read failure."""
    try:
        redis = await get_redis_async()
        value = await redis.get(_resets_key(spend_key(expert_id, window, now)))
        return int(value or 0)
    except Exception as e:
        logger.warning(
            f"Failed to read the {window} reset count for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )
        return 0


def _spend_writes(
    expert_id: str, amount: float, refund_of: SpendReceipt | None
) -> list[tuple[str, tuple[str, str, str]]]:
    """Each counter to write with its ``_ADD_SPEND`` arguments: every current
    window for a charge, and for a refund the current windows its charge's
    receipt names, with the reset count each was counted under."""
    now = spend_now()
    writes: list[tuple[str, tuple[str, str, str]]] = []
    for window in ALL_WINDOWS:
        key = spend_key(expert_id, window, now)
        ttl = str(_KEY_TTL_SECONDS[window])
        if amount > 0:
            writes.append((key, (repr(float(amount)), ttl, "")))
        elif refund_of is not None and key in refund_of.counted:
            resets = str(refund_of.counted[key])
            writes.append((key, (repr(float(amount)), ttl, resets)))
    return writes


def _receipt(amount: float, counted: dict[str, int]) -> SpendReceipt | None:
    """A charge's receipt; a refund, or a charge no counter took, has none."""
    if amount <= 0 or not counted:
        return None
    return SpendReceipt(counted=counted)


async def _reset(expert_id: str, windows: tuple[SpendWindow, ...]) -> list[SpendWindow]:
    """Reset each of *windows*' current counters, one ``_RESET_SPEND`` step
    each, trying every one even when another fails. Returns the windows that
    could not be reset (all of them when Redis can't be reached)."""
    now = spend_now()
    try:
        redis = await get_redis_async()
    except Exception as e:
        logger.warning(
            f"Failed to reset spend for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )
        return list(windows)
    failed: list[SpendWindow] = []
    for window in windows:
        key = spend_key(expert_id, window, now)
        ttl = str(_KEY_TTL_SECONDS[window])
        try:
            await cast(Any, redis.eval(_RESET_SPEND, 2, key, _resets_key(key), ttl))
        except Exception as e:
            logger.warning(
                f"Failed to reset {window} spend for expert #{expert_id}: "
                f"{type(e).__name__}: {e}"
            )
            failed.append(window)
    return failed


def _approved_key(counter_key: str) -> str:
    """Where an approval to spend more in the counter's window lives."""
    return f"{{{counter_key}}}:approved"


def _resets_key(counter_key: str) -> str:
    """Where the counter's reset count lives. The braces make the counter's
    whole key the hash tag, so both keys share one cluster slot and one
    script can read and write them. It lives as long as the counter, longer
    than the window, so it can't expire while the window is current."""
    return f"{{{counter_key}}}:resets"
