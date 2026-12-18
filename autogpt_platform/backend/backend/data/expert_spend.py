"""Per-expert credit spend counters (issue #13717, SECRT-2599).

Redis is the hot-path store: billing increments on every charge that carries
an expert-attributed execution context, and the budget gate reads it before
starting a scheduled/triggered run. The durable source of truth remains
CreditTransaction joined through AgentGraphExecution.expertId — these
counters are a cache, safe to lose (a lost key under-counts one window's
spend, which only ever errs in the user's favor).

Every charge lands in three buckets: the ISO week the weekly budget
enforces, the UTC day, and a 5-hour window. The 5-hour windows run back to
back from the Unix epoch, so every one is exactly five hours long and their
start times move through the day. The optional daily and 5-hour limits and
the spend-approval window read from these.
"""

import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, cast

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

# KEYS[1] is a window's counter, KEYS[2] when an owner last reset it. ARGV is
# the credits to add, the counter's TTL, and for a refund the time of the
# charge it gives back (epoch seconds, empty when unknown). A refund for a
# charge made before the reset is dropped: the reset already cleared it. The
# floor is in the same script so a charge landing between a refund's
# decrement and the floor is never overwritten.
_ADD_SPEND = """
if ARGV[3] ~= '' then
    local reset_at = redis.call('GET', KEYS[2])
    if reset_at and tonumber(reset_at) >= tonumber(ARGV[3]) then
        return 0
    end
end
if tonumber(redis.call('INCRBYFLOAT', KEYS[1], ARGV[1])) < 0 then
    redis.call('SET', KEYS[1], '0')
end
redis.call('EXPIRE', KEYS[1], ARGV[2])
return 1
"""

_RESET_SPEND = """
redis.call('DEL', KEYS[1])
redis.call('SET', KEYS[2], ARGV[1], 'EX', ARGV[2])
return 1
"""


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
    expert_id: str, amount: float, *, charged_at: datetime | None = None
) -> None:
    """Add *amount* credits to the expert's current week, day and 5-hour
    counters. It may be fractional (a chat turn that cost under a credit) or
    negative (a run settled for less than was charged up front).

    A refund given *charged_at*, when its charge was made, leaves alone any
    window that has rolled over or been reset since: that window never counted
    the charge, so taking the refund from it would hide new spend. No counter
    goes below zero. Never raises — a metering failure must not fail the
    charge that triggered it."""
    if amount == 0:
        return
    try:
        redis = await get_redis_async()
        for key, args in _spend_writes(expert_id, amount, charged_at):
            await cast(Any, redis.eval(_ADD_SPEND, 2, key, _reset_key(key), *args))
    except Exception as e:
        logger.warning(
            f"Failed to record spend for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )


def add_weekly_spend_sync(expert_id: str, amount: float) -> None:
    """Sync variant for the pre-flight charge path (``charge_usage`` runs
    on a worker thread with the sync clients). Same never-raises contract."""
    if amount == 0:
        return
    try:
        redis = get_redis()
        for key, args in _spend_writes(expert_id, amount, None):
            redis.eval(_ADD_SPEND, 2, key, _reset_key(key), *args)
    except Exception as e:
        logger.warning(
            f"Failed to record spend for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )


async def reset_weekly_spend(expert_id: str) -> None:
    """Zero every current counter (week, day and 5-hour). Called when the
    user resumes a paused expert: keeping the count would re-pause her on the
    next gate check, making Resume a no-op until the ISO week rolls over.
    Billing is unaffected — only the guardrail's counters restart. Never
    raises; on failure the user can simply resume again."""
    try:
        await _reset(expert_id, ALL_WINDOWS)
    except Exception as e:
        logger.warning(
            f"Failed to reset spend for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )


async def reset_window_spend(expert_id: str, window: SpendWindow) -> bool:
    """Zero one window's counter (the per-limit reset button). Returns False
    when Redis failed so the caller can tell the user to retry. Billing is
    unaffected; only the guardrail restarts."""
    try:
        await _reset(expert_id, (window,))
        return True
    except Exception as e:
        logger.warning(
            f"Failed to reset {window} spend for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )
        return False


async def get_weekly_spend(expert_id: str) -> int:
    return await get_spend(expert_id, "week")


async def get_spend(
    expert_id: str, window: SpendWindow, now: datetime | None = None
) -> int:
    """Current-window spend in whole credits; 0 on any read failure (errs
    open — a gate must not block runs because Redis hiccuped). Clamped to
    non-negative, for a counter a writer from before the floor left below
    zero.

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
        value = await redis.get(spend_key(expert_id, window, now))
        if value is None:
            return 0
        return max(0, math.ceil(round(float(value), 6)))
    except Exception as e:
        logger.warning(
            f"Failed to read spend for expert #{expert_id}: " f"{type(e).__name__}: {e}"
        )
        return 0


def _spend_writes(
    expert_id: str, amount: float, charged_at: datetime | None
) -> list[tuple[str, tuple[str, str, str]]]:
    """Each current window's key with its ``_ADD_SPEND`` arguments. A refund
    skips a window whose bucket has turned over since its charge."""
    now = spend_now()
    refund_of = charged_at if amount < 0 else None
    writes: list[tuple[str, tuple[str, str, str]]] = []
    for window in ALL_WINDOWS:
        key = spend_key(expert_id, window, now)
        if refund_of is not None and spend_key(expert_id, window, refund_of) != key:
            continue
        ttl = str(_KEY_TTL_SECONDS[window])
        writes.append((key, (repr(float(amount)), ttl, _epoch_seconds(refund_of))))
    return writes


async def _reset(expert_id: str, windows: tuple[SpendWindow, ...]) -> None:
    now = spend_now()
    redis = await get_redis_async()
    for window in windows:
        key = spend_key(expert_id, window, now)
        ttl = str(_KEY_TTL_SECONDS[window])
        await cast(
            Any,
            redis.eval(_RESET_SPEND, 2, key, _reset_key(key), _epoch_seconds(now), ttl),
        )


def _reset_key(counter_key: str) -> str:
    """Where the counter's last reset time lives. The braces make the
    counter's whole key the hash tag, so both keys share one cluster slot and
    one script can read and write them."""
    return f"{{{counter_key}}}:reset"


def _epoch_seconds(moment: datetime | None) -> str:
    return "" if moment is None else f"{moment.timestamp():.6f}"
