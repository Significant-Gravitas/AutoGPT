"""Per-expert credit spend counters (issue #13717, SECRT-2599).

Redis is the hot-path store: billing increments on every charge that carries
an expert-attributed execution context, and the budget gate reads it before
starting a scheduled/triggered run. The durable source of truth remains
CreditTransaction joined through AgentGraphExecution.expertId — these
counters are a cache, safe to lose (a lost key under-counts one window's
spend, which only ever errs in the user's favor).

Every charge lands in three buckets: the ISO week the weekly budget
enforces, the UTC day, and a fixed 5-hour bucket of the UTC day (00:00,
05:00, 10:00, 15:00, 20:00; the last one is 4 hours long). The optional
daily and 5-hour limits and the spend-approval window read from these.
"""

import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Literal

from backend.data.redis_client import get_redis, get_redis_async

logger = logging.getLogger(__name__)

SpendWindow = Literal["week", "day", "fivehour"]

ALL_WINDOWS: tuple[SpendWindow, ...] = ("week", "day", "fivehour")

FIVE_HOUR_BUCKET_HOURS = 5

# Keys outlive the window they track so a just-rolled-over one is still
# readable for display.
_KEY_TTL_SECONDS = {
    "week": 14 * 24 * 3600,
    "day": 2 * 24 * 3600,
    "fivehour": 2 * 24 * 3600,
}


def weekly_spend_key(expert_id: str, now: datetime | None = None) -> str:
    return spend_key(expert_id, "week", now)


def spend_key(expert_id: str, window: SpendWindow, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    if window == "day":
        return f"expert-spend:{expert_id}:{now:%Y-%m-%d}"
    if window == "fivehour":
        bucket = now.hour // FIVE_HOUR_BUCKET_HOURS
        return f"expert-spend:{expert_id}:{now:%Y-%m-%d}-H{bucket}"
    year, week, _ = now.isocalendar()
    return f"expert-spend:{expert_id}:{year}-W{week:02d}"


def window_start(window: SpendWindow, now: datetime | None = None) -> datetime:
    """First instant of the bucket ``now`` falls in (UTC)."""
    now = now or datetime.now(timezone.utc)
    day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if window == "day":
        return day
    if window == "fivehour":
        hour = now.hour - now.hour % FIVE_HOUR_BUCKET_HOURS
        return day + timedelta(hours=hour)
    return day - timedelta(days=day.weekday())


def window_end(window: SpendWindow, now: datetime | None = None) -> datetime:
    """First instant after the bucket ``now`` falls in (UTC): when the
    counter next starts from zero on its own."""
    now = now or datetime.now(timezone.utc)
    start = window_start(window, now)
    if window == "day":
        return start + timedelta(days=1)
    if window == "fivehour":
        return min(
            start + timedelta(hours=FIVE_HOUR_BUCKET_HOURS),
            start.replace(hour=0) + timedelta(days=1),
        )
    return start + timedelta(days=7)


async def add_weekly_spend(expert_id: str, amount: float) -> None:
    """Add *amount* credits (may be negative for refund reconciliation, and
    fractional for chat turns that cost under a credit) to the expert's
    current week, day and 5-hour counters. Never raises — a metering failure
    must not fail the charge that triggered it."""
    if amount == 0:
        return
    try:
        redis = await get_redis_async()
        for window in ALL_WINDOWS:
            key = spend_key(expert_id, window)
            # Always the float increment: Redis refuses INCRBY on a key that
            # already holds a fraction, which would drop a block charge that
            # lands after a sub-credit chat turn. INCRBYFLOAT accepts both.
            total = await redis.incrbyfloat(key, amount)
            if amount < 0 and total < 0:
                # A refund for a charge made before this window began (or
                # before an owner reset it) must not bank credit against
                # new work: floor the counter at zero.
                await redis.set(key, 0)
            await redis.expire(key, _KEY_TTL_SECONDS[window])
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
        for window in ALL_WINDOWS:
            key = spend_key(expert_id, window)
            total = redis.incrbyfloat(key, amount)
            if amount < 0 and total < 0:
                redis.set(key, 0)
            redis.expire(key, _KEY_TTL_SECONDS[window])
    except Exception as e:
        logger.warning(
            f"Failed to record spend for expert #{expert_id}: "
            f"{type(e).__name__}: {e}"
        )


async def reset_weekly_spend(expert_id: str) -> None:
    """Zero every current counter (week, day and 5-hour). Called when the user resumes a paused
    expert: keeping the count would re-pause her on the next gate check,
    making Resume a no-op until the ISO week rolls over. Billing is
    unaffected — only the guardrail's counters restart. Never raises; on
    failure the user can simply resume again."""
    try:
        redis = await get_redis_async()
        await redis.delete(*(spend_key(expert_id, w) for w in ALL_WINDOWS))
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
        redis = await get_redis_async()
        await redis.delete(spend_key(expert_id, window))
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
    non-negative: a refund reconciled in a later window than its charge
    decrements the new counter and could otherwise go below zero.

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
