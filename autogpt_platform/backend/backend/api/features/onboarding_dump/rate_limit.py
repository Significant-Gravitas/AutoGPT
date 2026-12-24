"""Bound new prepayment personalization work; saved drafts and retries stay usable."""

import asyncio
import hashlib
import logging
from collections.abc import Awaitable
from datetime import UTC, datetime
from typing import NamedTuple, cast

from fastapi import HTTPException
from prisma.enums import SubscriptionTier

from backend.copilot.onboarding_interview import INTERVIEW_TURN_CAP
from backend.data.redis_client import AsyncRedisClient, get_redis_async
from backend.data.redis_helpers import as_str
from backend.data.user import get_user_subscription_tier
from backend.monitoring.instrumentation import (
    record_onboarding_voice_refusal,
    record_rate_limit_hit,
)
from backend.util.platform_payment import is_platform_payment_enabled
from backend.util.settings import BehaveAs, Settings

logger = logging.getLogger(__name__)
settings = Settings()

# Documented in docs/platform/rate-limits.md: update it with any change here.
HOURLY_ATTEMPTS = 10
DAILY_ATTEMPTS = 30
REDIS_TIMEOUT_SECONDS = 0.25

# An onboarding interview's turns, counted apart from personalization
# attempts: its kickoff, every reply and the hand-off would spend a long
# interview's share of those in one sitting. Sized from the reply cap: the
# whole interview and a few resends in an hour, twice the cap in a day. The
# counters are the person's, not an interview's, so they bound the turns of
# every interview the person holds, one started over included; the cap still
# ends each one.
INTERVIEW_HOURLY_TURNS = INTERVIEW_TURN_CAP + 4
INTERVIEW_DAILY_TURNS = 2 * INTERVIEW_TURN_CAP

# What one account may spend on onboarding voice calls is a dollar budget
# that never comes back with time (``VOICE_INTERVIEW_USER_BUDGET_USD``): every
# call and its transcript add to the account's spend, kept on one key for a
# year after its last addition. A call starts while at least
# ``VOICE_MIN_CALL_USD`` of it is left, about an ordinary three-minute call,
# so no call starts that could only run for seconds; the relay caps the call
# at what is left. The start route reads the spend and counts nothing, and
# counts the start itself on the start budget (``_voice_start_budget``).
VOICE_MIN_CALL_USD = 0.10
VOICE_SPEND_TTL_S = 365 * 86400
VOICE_BUDGET_SPENT = "voice_budget_spent"

# Both counters share a cluster slot. Rejection changes neither counter, and
# admission checks/increments both atomically across API workers. A refusal
# answers the wait before another; negative when the day's window refused it
# (the day's window always ends at or after the hour's).
_ADMIT = """
local hourly = tonumber(redis.call('GET', KEYS[1]) or '0')
local daily = tonumber(redis.call('GET', KEYS[2]) or '0')
local retry_after = 0
if hourly >= tonumber(ARGV[1]) then retry_after = tonumber(ARGV[3]) end
if daily >= tonumber(ARGV[2]) then
    return -math.max(retry_after, tonumber(ARGV[4]))
end
if retry_after > 0 then return retry_after end
if redis.call('INCR', KEYS[1]) == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[3])
end
if redis.call('INCR', KEYS[2]) == 1 then
    redis.call('EXPIRE', KEYS[2], ARGV[4])
end
return 0
"""

# The admission's check alone: the wait before another, as the admission
# answers it, or 0, counting nothing.
_CHECK = """
local hourly = tonumber(redis.call('GET', KEYS[1]) or '0')
local daily = tonumber(redis.call('GET', KEYS[2]) or '0')
local retry_after = 0
if hourly >= tonumber(ARGV[1]) then retry_after = tonumber(ARGV[3]) end
if daily >= tonumber(ARGV[2]) then
    return -math.max(retry_after, tonumber(ARGV[4]))
end
return retry_after
"""


class _Budget(NamedTuple):
    scope: str
    hourly: int
    daily: int
    route: str
    unavailable: str
    exhausted: str
    # Counted on every subscription tier, not only for someone with no plan.
    all_tiers: bool = False


_PERSONALIZATION = _Budget(
    scope="personalization",
    hourly=HOURLY_ATTEMPTS,
    daily=DAILY_ATTEMPTS,
    route="/api/onboarding/personalization",
    unavailable="Personalization is temporarily unavailable. Your progress is saved; please retry shortly.",
    exhausted="You have made several personalization attempts. Your progress is saved; please try again later.",
)

_INTERVIEW = _Budget(
    scope="interview",
    hourly=INTERVIEW_HOURLY_TURNS,
    daily=INTERVIEW_DAILY_TURNS,
    route="/api/onboarding/interview",
    unavailable="The interview is temporarily unavailable. Your progress is saved; please retry shortly.",
    exhausted="You have sent a lot of messages in a short time. Your progress is saved; please try again later.",
    all_tiers=True,
)


class _VoiceBudget(NamedTuple):
    scope: str
    route: str
    unavailable: str
    # The start budget's refusal: a wait, then another start.
    starts_exhausted: str
    # The account's voice budget's refusal: no wait brings it back.
    spent: str
    all_tiers: bool = True


_VOICE_INTERVIEW = _VoiceBudget(
    scope="voice_interview",
    route="/api/onboarding/brain-dump/interview/voice",
    unavailable="Voice calls are temporarily unavailable. Your progress is saved; please retry shortly.",
    starts_exhausted="You have started several voice calls. Your progress is saved; you can type instead, or call again later.",
    spent="You have used your voice time with Otto. Your progress is saved; you can type instead.",
)


# The windowed budget whose refusals are counted as voice refusals, by window.
_VOICE_START_SCOPE = "voice_start"


async def enforce_personalization_budget(user_id: str) -> None:
    await _enforce(user_id, _PERSONALIZATION)


async def enforce_interview_turn_budget(user_id: str) -> None:
    """Admit one onboarding interview turn, its kickoff included.

    The personalization budget's rules on the interview's own counters,
    except that it applies on every subscription tier where the platform
    takes payment: a turn past it is a 429 with Retry-After, and a budget
    that cannot be read is a 503 rather than a turn nobody counted.
    """
    await _enforce(user_id, _INTERVIEW)


async def check_interview_turn_budget(user_id: str) -> None:
    """Refuse as :func:`enforce_interview_turn_budget` would, counting
    nothing: for a step that must know a turn would be admitted before it
    changes anything."""
    await _enforce(user_id, _INTERVIEW, script=_CHECK)


def _voice_start_budget() -> _Budget:
    """A person's starts of an onboarding voice call, counted apart from
    what their calls spend: each start opens a room and a token for it,
    whether or not its call ever goes live (``VOICE_INTERVIEW_HOURLY_STARTS``,
    ``VOICE_INTERVIEW_DAILY_STARTS``)."""
    return _Budget(
        scope=_VOICE_START_SCOPE,
        hourly=settings.config.voice_interview_hourly_starts,
        daily=settings.config.voice_interview_daily_starts,
        route=_VOICE_INTERVIEW.route,
        unavailable=_VOICE_INTERVIEW.unavailable,
        exhausted=_VOICE_INTERVIEW.starts_exhausted,
        all_tiers=True,
    )


async def enforce_voice_start_budget(user_id: str) -> None:
    """Count one start of an onboarding voice call against the person's
    start budget, on every tier where the platform takes payment: one past
    it is a 429 with Retry-After, and a budget that cannot be read is a 503.
    Counted when the start goes ahead, so a start refused for another reason
    costs nothing."""
    await _enforce(user_id, _voice_start_budget())


async def enforce_voice_call_budget(user_id: str) -> None:
    """Refuse an onboarding voice call when the account has too little of its
    voice budget left, counting nothing; what calls spend is added as they
    spend it (:func:`add_voice_spend`). On every subscription tier where the
    platform takes payment, a call that cannot start is a 429 with no
    ``Retry-After``, as no wait brings the budget back; its detail carries
    the code :data:`VOICE_BUDGET_SPENT`. A spend that cannot be read is a
    503."""
    try:
        if not await _requires_budget(user_id, _VOICE_INTERVIEW):
            return
        spent = await asyncio.wait_for(
            _read_voice_spend(user_id), timeout=REDIS_TIMEOUT_SECONDS
        )
    except Exception as exc:
        logger.warning(f"Onboarding voice budget unavailable: {exc}")
        raise HTTPException(
            status_code=503,
            detail=_VOICE_INTERVIEW.unavailable,
            headers={"Retry-After": "30"},
        ) from exc

    if voice_budget_admits(_voice_left(spent)):
        return
    record_rate_limit_hit(_VOICE_INTERVIEW.route, user_id)
    record_onboarding_voice_refusal(_VOICE_INTERVIEW.scope, "lifetime")
    raise HTTPException(
        status_code=429,
        detail={"code": VOICE_BUDGET_SPENT, "message": _VOICE_INTERVIEW.spent},
    )


def voice_budget_admits(left: float) -> bool:
    """Whether a call may start with *left* of the account's voice budget:
    while enough is left for an ordinary call, or the whole budget when it is
    smaller than that. A budget of 0 admits none."""
    budget = settings.config.voice_interview_user_budget_usd
    return left > 0 and left >= min(VOICE_MIN_CALL_USD, budget)


async def voice_budget_left(redis: AsyncRedisClient, user_id: str) -> float | None:
    """What *user_id*'s account has left of its voice budget, read with
    *redis*, the caller's client; None where the budget does not apply."""
    if not await _requires_budget(user_id, _VOICE_INTERVIEW):
        return None
    return _voice_left(await voice_spend_usd(redis, user_id))


def voice_spend_key(user_id: str) -> str:
    """The key holding what *user_id*'s account has spent on voice calls,
    in a cluster slot of the person's own, as their other budget keys."""
    identity = hashlib.sha256(user_id.encode()).hexdigest()
    return f"onboarding:voice_spend:{{{identity}}}"


async def add_voice_spend(redis: AsyncRedisClient, user_id: str, usd: float) -> None:
    """Add *usd* to what *user_id*'s account has spent on voice calls, kept
    for a year after its latest addition. Added everywhere; only the start
    route and the relay's cap decide where the budget applies."""
    key = voice_spend_key(user_id)
    pipe = redis.pipeline(transaction=True)
    pipe.incrbyfloat(key, usd)
    pipe.expire(key, VOICE_SPEND_TTL_S)
    await pipe.execute()


async def voice_spend_usd(redis: AsyncRedisClient, user_id: str) -> float:
    """What *user_id*'s account has spent on voice calls."""
    raw = as_str(await redis.get(voice_spend_key(user_id)))
    return float(raw) if raw else 0.0


async def _read_voice_spend(user_id: str) -> float:
    return await voice_spend_usd(await get_redis_async(), user_id)


def _voice_left(spent: float) -> float:
    # Rounded, so a spend of 0.40 out of 0.50 leaves 0.10, not a hair under.
    left = settings.config.voice_interview_user_budget_usd - spent
    return max(round(left, 6), 0.0)


async def _enforce(user_id: str, budget: _Budget, *, script: str = _ADMIT) -> None:
    try:
        if not await _requires_budget(user_id, budget):
            return
        retry_after = await asyncio.wait_for(
            _admit(user_id, budget, script), timeout=REDIS_TIMEOUT_SECONDS
        )
    except Exception as exc:
        logger.warning(f"Onboarding {budget.scope} admission unavailable: {exc}")
        raise HTTPException(
            status_code=503,
            detail=budget.unavailable,
            headers={"Retry-After": "30"},
        ) from exc

    if retry_after:
        record_rate_limit_hit(budget.route, user_id)
        if budget.scope == _VOICE_START_SCOPE:
            record_onboarding_voice_refusal(
                budget.scope, "day" if retry_after < 0 else "hour"
            )
        raise HTTPException(
            status_code=429,
            detail=budget.exhausted,
            headers={"Retry-After": str(abs(retry_after))},
        )


async def _requires_budget(user_id: str, budget: _Budget | _VoiceBudget) -> bool:
    if settings.config.behave_as == BehaveAs.LOCAL:
        return False
    if not budget.all_tiers:
        try:
            tier = await get_user_subscription_tier(user_id)
        except ValueError:
            tier = SubscriptionTier.NO_TIER
        if tier != SubscriptionTier.NO_TIER:
            return False
    return is_platform_payment_enabled()


async def _admit(user_id: str, budget: _Budget, script: str) -> int:
    hourly_key, daily_key, hourly_ttl, daily_ttl = _budget_windows(
        user_id, datetime.now(UTC), budget.scope
    )
    redis = await get_redis_async()
    return await cast(
        Awaitable[int],
        redis.eval(
            script,
            2,
            hourly_key,
            daily_key,
            str(budget.hourly),
            str(budget.daily),
            str(hourly_ttl),
            str(daily_ttl),
        ),
    )


def _budget_windows(
    user_id: str, now: datetime, scope: str = _PERSONALIZATION.scope
) -> tuple[str, str, int, int]:
    identity = hashlib.sha256(user_id.encode()).hexdigest()
    prefix = f"onboarding:{scope}:{{{identity}}}"
    timestamp = int(now.timestamp())
    return (
        f"{prefix}:hour:{timestamp // 3600}",
        f"{prefix}:day:{timestamp // 86400}",
        3600 - timestamp % 3600,
        86400 - timestamp % 86400,
    )
