"""CoPilot rate limiting based on generation cost.

Uses Redis fixed-window counters to track per-user USD spend (stored as
microdollars, matching ``PlatformCostLog.cost_microdollars``) with
configurable daily and weekly limits. Daily windows reset at midnight UTC;
weekly windows reset at ISO week boundary (Monday 00:00 UTC). In a team
organization a member's counters are their own there (``team_org_id``), apart
from their personal ones; see ``backend.data.entitlement_limits``.

Failure-mode policy:

* Enforcement path (:func:`check_rate_limit`) **fails closed** — if Redis
  is unreachable we raise :class:`RateLimitUnavailable` so the API layer
  returns HTTP 503. A brown-out must not let a user bypass their
  daily / weekly USD cap. Trials whose lifetime cap makes both windows
  redundant use their durable trial counter instead of Redis.
* Observability paths (:func:`get_usage_status`, the reset-count
  read/write helpers, the recording path :func:`record_cost_usage`) keep
  fail-open / best-effort semantics — losing a usage gauge or a single
  cost increment is preferable to 500-ing the request, and the
  authoritative cap is re-checked on the next turn.
* Reset paths (:func:`reset_user_usage`, :func:`reset_daily_usage`,
  :func:`acquire_reset_lock`) re-raise / return ``False`` so billed reset
  operations cannot silently no-op.

Storing microdollars rather than tokens means the counter already reflects
real model pricing (including cache discounts and provider surcharges), so
this module carries no pricing table — the cost comes from OpenRouter's
``usage.cost`` field (baseline), the Claude Agent SDK's reported total
cost (SDK path), web_search tool calls, and the prompt-simulation harness.

Boundary with the credit wallet
===============================

Microdollars (this module) and credits (``backend.data.block_cost_config``)
are intentionally separate budgets:

* **Credits** are the user-facing prepaid wallet. Every block invocation
  that has a ``BlockCost`` entry decrements credits — this is what the
  user buys, tops up, and sees on the billing page.  Marketplace blocks
  may also charge credits to block creators. The credit charge is a flat
  per-run amount sourced from ``BLOCK_COSTS``.  Copilot ``run_block``
  calls go through this path too: block execution bills the user's
  credit wallet, not this counter.
* **Microdollars** meter AutoGPT's **operator-side infrastructure cost**
  for the copilot **LLM turn itself** — the real USD we spend on the
  baseline model, Claude Agent SDK runs, the web_search tool, and the
  prompt simulator. They gate the chat loop so a single user can't burn
  the daily / weekly infra budget driving the chat regardless of their
  credit balance. BYOK runs (user supplied their own API key) do **not**
  decrement this counter — the user is paying the provider, not us.

A future option is to unify these into one wallet; until then the
boundary above is the contract.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import TYPE_CHECKING, Literal, TypeVar

from prisma.models import User as PrismaUser
from pydantic import BaseModel, Field
from redis.exceptions import RedisClusterException, RedisError

from backend.copilot.config import ChatConfig
from backend.copilot.limit_tracking import (
    BlockedSurface,
    LimitReading,
    refills_at,
    track_chat_blocked,
    track_limit_exceeded,
    usd,
)
from backend.copilot.trial_cost_context import capture_cost_context
from backend.copilot.trial_reads import forget_usage_state, shared_trial_read
from backend.copilot.usage_activation import (
    UsageActivationUnavailable,
    get_ready_usage_state,
    usage_keys,
)
from backend.copilot.usage_state import (
    LimitWindow,
    UsageState,
    WindowReading,
    usage_verdict,
)
from backend.data.db_accessors import credit_db, user_db
from backend.data.posthog_lifecycle_sync import schedule_posthog_lifecycle_sync
from backend.data.redis_client import AsyncRedisClient, get_redis_async
from backend.data.subscription_trial import TrialState
from backend.data.user import get_user_by_id
from backend.util.cache import cached

# Re-exported: callers raise and catch it from here.
from backend.util.exceptions import UserPaywalledError as UserPaywalledError
from backend.util.feature_flag import Flag, get_feature_flag_value
from backend.util.platform_payment import is_platform_payment_enabled

if TYPE_CHECKING:
    import stripe

    from backend.data.subscription_trial import TrialState

logger = logging.getLogger(__name__)

_chat_config = ChatConfig()

# "copilot:cost" (not the legacy "copilot:usage") so stale token-based
# counters are not misread as microdollars.
_USAGE_KEY_PREFIX = "copilot:cost"


# ---------------------------------------------------------------------------
# Subscription tier definitions
# ---------------------------------------------------------------------------


class SubscriptionTier(str, Enum):
    """Subscription tiers with increasing cost allowances.

    Mirrors the ``SubscriptionTier`` enum in ``schema.prisma``.
    Once ``prisma generate`` is run, this can be replaced with::

        from prisma.enums import SubscriptionTier
    """

    NO_TIER = "NO_TIER"
    TRIAL = "TRIAL"
    BASIC = "BASIC"
    PRO = "PRO"
    MAX = "MAX"
    BUSINESS = "BUSINESS"
    ENTERPRISE = "ENTERPRISE"


# Default multiplier applied to the base cost limits (from LD / config) for each
# tier. Used as the fallback when the LD flag ``copilot-tier-multipliers`` is
# unset or unparseable — see ``get_tier_multipliers``.  PRO and MAX are the two
# self-serve plans; their multipliers set what those plans allow. Float-typed
# so LD-provided fractional multipliers (e.g. 8.5×) compose naturally; the
# eventual ``int(base * multiplier)`` in ``get_global_rate_limits`` keeps the
# downstream microdollar math integer.
_DEFAULT_TIER_MULTIPLIERS: dict[SubscriptionTier, float] = {
    # NO_TIER is the explicit "no active Stripe subscription" state —
    # multiplier 0.0 collapses the per-period limit to int(base * 0) = 0, so
    # all rate-limited routes (CoPilot chat, Otto) refuse with 429
    # before any business logic runs. This is the backend half of the
    # paywall (the frontend modal nudges UI users; this gate enforces
    # server-side regardless of client). BASIC is not sold today and stays on
    # the base limits.
    SubscriptionTier.NO_TIER: 0.0,
    SubscriptionTier.TRIAL: 0.0,
    SubscriptionTier.BASIC: 1.0,
    SubscriptionTier.PRO: 1.25,
    SubscriptionTier.MAX: 10.6667,
    SubscriptionTier.BUSINESS: 60.0,
    SubscriptionTier.ENTERPRISE: 60.0,
}

# Public re-export retained for backward compatibility with call-sites / tests
# that historically read ``TIER_MULTIPLIERS`` directly.  New code should prefer
# ``get_tier_multipliers`` so LD overrides are honoured.
TIER_MULTIPLIERS = _DEFAULT_TIER_MULTIPLIERS

DEFAULT_TIER = SubscriptionTier.NO_TIER


# Per-tier workspace storage caps in MB. NO_TIER keeps the same baseline as
# BASIC so users who cancel retain a small quota and see a real overage cap,
# while PostHog can still tune tiers without a deploy.
_DEFAULT_TIER_WORKSPACE_STORAGE_MB: dict[SubscriptionTier, int] = {
    SubscriptionTier.NO_TIER: 250,  # 250 MB
    SubscriptionTier.TRIAL: 250,
    SubscriptionTier.BASIC: 250,  # 250 MB
    SubscriptionTier.PRO: 1024,  # 1 GB
    SubscriptionTier.MAX: 5 * 1024,  # 5 GB
    SubscriptionTier.BUSINESS: 15 * 1024,  # 15 GB
    SubscriptionTier.ENTERPRISE: 15 * 1024,  # 15 GB
}


@cached(ttl_seconds=60, maxsize=1, cache_none=False)
async def _fetch_tier_multipliers_flag() -> dict[SubscriptionTier, float] | None:
    """Fetch the ``copilot-tier-multipliers`` LD flag and parse it.

    Returns a sparse ``{tier: multiplier}`` map built from whichever keys are
    valid in the flag payload, or ``None`` when the flag is unset / invalid /
    LD is unavailable.  ``cache_none=False`` avoids pinning a transient LD
    failure for a full minute — the next call retries.

    The LD value is expected to be a JSON object keyed by tier enum name
    (``{"BASIC": 1, "PRO": 5, "BUSINESS": 20.5}``).  Unknown tier keys and
    non-numeric / non-positive values are skipped; callers merge whatever
    survives into :data:`_DEFAULT_TIER_MULTIPLIERS`.
    """
    raw = await get_feature_flag_value(
        Flag.COPILOT_TIER_MULTIPLIERS.value, "system", None
    )
    if raw is None:
        return None
    if not isinstance(raw, dict):
        logger.warning(
            "Invalid LD value for copilot-tier-multipliers (expected JSON object): %r",
            raw,
        )
        return None

    parsed: dict[SubscriptionTier, float] = {}
    for key, value in raw.items():
        try:
            tier = SubscriptionTier(key)
        except ValueError:
            continue
        try:
            multiplier = float(value)
        except (TypeError, ValueError):
            continue
        if multiplier <= 0:
            continue
        parsed[tier] = multiplier
    return parsed or None


@cached(ttl_seconds=60, maxsize=1, cache_none=False)
async def _fetch_cost_limits_flag() -> dict[str, int] | None:
    """Fetch the ``copilot-cost-limits`` LD flag and parse it.

    Returns a sparse ``{"daily": int, "weekly": int}`` map built from whichever
    keys are valid in the flag payload, or ``None`` when the flag is unset /
    invalid / LD is unavailable.  Callers merge whatever survives into their
    config defaults (see :func:`get_global_rate_limits`).

    The LD value is expected to be a JSON object keyed by window name
    (``{"daily": 625000, "weekly": 3125000}``).  Non-int / negative values
    are skipped so a broken key degrades to the config default instead of
    wiping out the limit.
    """
    raw = await get_feature_flag_value(Flag.COPILOT_COST_LIMITS.value, "system", None)
    if raw is None:
        return None
    if not isinstance(raw, dict):
        logger.warning(
            "Invalid LD value for copilot-cost-limits (expected JSON object): %r",
            raw,
        )
        return None

    parsed: dict[str, int] = {}
    for key in ("daily", "weekly"):
        if key not in raw:
            continue
        value = raw[key]
        # Strict int check — booleans are subclasses of int in Python, and we
        # don't want to coerce strings like "100" or floats like 1.9 silently
        # into a rate-limit cap. Docstring says "non-int values are skipped".
        if isinstance(value, bool) or not isinstance(value, int):
            logger.warning(
                "Invalid LD value for copilot-cost-limits[%s]: %r", key, value
            )
            continue
        if value < 0:
            logger.warning(
                "Negative LD value for copilot-cost-limits[%s]: %r", key, value
            )
            continue
        parsed[key] = value
    return parsed or None


async def get_tier_multipliers() -> dict[str, float]:
    """Return the effective ``{tier_value: multiplier}`` map.

    Honours the ``copilot-tier-multipliers`` LD flag when set; missing tiers
    inherit :data:`_DEFAULT_TIER_MULTIPLIERS`.  Unparseable flag values or LD
    fetch failures fall back to the defaults without raising.

    Keys are the tier enum string values (``"BASIC"``, ``"PRO"``, …) rather
    than the enum itself so callers holding ``prisma.enums.SubscriptionTier``
    don't hit a spurious mismatch against this module's local mirror.

    The flag is evaluated system-wide — per-tier multipliers are a global knob.
    If per-cohort overrides are ever needed, add a user_id parameter here and
    thread it through ``_fetch_tier_multipliers_flag`` to LD.
    """
    try:
        override = await _fetch_tier_multipliers_flag()
    except Exception:
        # LD SDK / Redis / network failures here are best-effort — fall back.
        logger.warning("get_tier_multipliers: LD lookup failed", exc_info=True)
        override = None
    merged: dict[SubscriptionTier, float] = dict(_DEFAULT_TIER_MULTIPLIERS)
    if override:
        merged.update(override)
    return {tier.value: multiplier for tier, multiplier in merged.items()}


@cached(ttl_seconds=60, maxsize=1, cache_none=False)
async def _fetch_workspace_storage_limits_flag() -> dict[SubscriptionTier, int] | None:
    """Fetch the ``copilot-tier-workspace-storage-limits`` LD flag and parse it.

    Returns a sparse ``{tier: megabytes}`` map built from whichever keys are
    valid in the flag payload, or ``None`` when the flag is unset / invalid /
    LD is unavailable. Callers merge whatever survives into
    :data:`_DEFAULT_TIER_WORKSPACE_STORAGE_MB`.

    The LD value is expected to be a JSON object keyed by tier enum name
    (``{"NO_TIER": 250, "PRO": 1024, "BUSINESS": 15360}``). Non-int or
    negative values are skipped so a broken key degrades to the code default
    instead of wiping out the limit.
    """
    raw = await get_feature_flag_value(
        Flag.COPILOT_TIER_WORKSPACE_STORAGE_LIMITS.value, "system", None
    )
    if raw is None:
        return None
    if not isinstance(raw, dict):
        logger.warning(
            "Invalid LD value for copilot-tier-workspace-storage-limits "
            "(expected JSON object): %r",
            raw,
        )
        return None

    parsed: dict[SubscriptionTier, int] = {}
    for key, value in raw.items():
        try:
            tier = SubscriptionTier(key)
        except ValueError:
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            logger.warning(
                "Invalid LD value for copilot-tier-workspace-storage-limits[%s]: %r",
                key,
                value,
            )
            continue
        if value <= 0:
            logger.warning(
                "Non-positive LD value for copilot-tier-workspace-storage-limits[%s]: %r",
                key,
                value,
            )
            continue
        parsed[tier] = value
    return parsed or None


async def get_workspace_storage_limits_mb() -> dict[str, int]:
    """Return the effective ``{tier_value: megabytes}`` workspace limit map.

    Honours the ``copilot-tier-workspace-storage-limits`` LD flag when set;
    missing tiers inherit :data:`_DEFAULT_TIER_WORKSPACE_STORAGE_MB`.
    Unparseable flag values or LD fetch failures fall back to the defaults.
    """
    try:
        override = await _fetch_workspace_storage_limits_flag()
    except Exception:
        logger.warning(
            "get_workspace_storage_limits_mb: LD lookup failed", exc_info=True
        )
        override = None

    merged: dict[SubscriptionTier, int] = dict(_DEFAULT_TIER_WORKSPACE_STORAGE_MB)
    if override:
        merged.update(override)
    return {tier.value: megabytes for tier, megabytes in merged.items()}


class UsageWindow(BaseModel):
    """Usage within a single time window.

    ``used`` and ``limit`` are in microdollars (1 USD = 1_000_000).
    """

    used: int
    limit: int = Field(
        description="Maximum microdollars of spend allowed in this window. "
        "0 means no spend allowed (the user is over-cap immediately); a "
        "negative value means no cap is configured for this window (the "
        "self-hosted default) and projects to ``None`` in the public model."
    )
    resets_at: datetime


class CoPilotUsageStatus(BaseModel):
    """Current usage status for a user across all windows.

    Internal representation used by server-side code that needs to compare
    usage against limits (e.g. the reset-credits endpoint).  The public API
    returns ``CoPilotUsagePublic`` instead so that raw spend and limit
    figures never leak to clients.
    """

    daily: UsageWindow
    weekly: UsageWindow
    tier: SubscriptionTier = DEFAULT_TIER
    reset_cost: int = Field(
        default=0,
        description="Credit cost (in cents) to reset the daily limit. 0 = feature disabled.",
    )
    # A lifetime trial already shows a spent allowance as a full weekly
    # window; a trial whose period caps are tighter than its allowance doesn't.
    trial_spent: bool = False
    # The weekly window holds the trial's lifetime allowance rather than a
    # weekly cap: it doesn't refill, and ``resets_at`` is the trial's end.
    weekly_is_trial_allowance: bool = False


class UsageWindowPublic(BaseModel):
    """Public view of a usage window — only the percentage and reset time.

    Hides the raw spend and the cap so clients cannot derive per-turn cost
    or reverse-engineer platform margins.  ``percent_used`` is capped at 100.
    """

    percent_used: float = Field(
        ge=0.0,
        le=100.0,
        description="Percentage of the window's allowance used (0-100). "
        "Clamped at 100 when over the cap.",
    )
    resets_at: datetime


class CoPilotUsagePublic(BaseModel):
    """Current usage status for a user — public (client-safe) shape."""

    daily: UsageWindowPublic | None = Field(
        default=None,
        description="Null when no daily cap is configured (unlimited).",
    )
    weekly: UsageWindowPublic | None = Field(
        default=None,
        description="Null when no weekly cap is configured (unlimited).",
    )
    tier: SubscriptionTier = DEFAULT_TIER
    reset_cost: int = Field(
        default=0,
        description="Credit cost (in cents) to reset the daily limit. 0 = feature disabled.",
    )
    state: UsageState = Field(
        default="ok",
        description="'exhausted' when a turn can't start now (a capped window "
        "or the trial allowance is used up), 'low' from 80% of the tightest "
        "window (where the meters turn amber), otherwise 'ok'.",
    )
    limiting_window: LimitWindow | None = Field(
        default=None,
        description="The limit behind a 'low' or 'exhausted' state: the "
        "used-up window that refills last, 'trial' for the trial allowance, "
        "or the fullest window when 'low'. Null when 'ok'.",
    )
    resets_at: datetime | None = Field(
        default=None,
        description="When the limiting window refills. Null when 'ok', for "
        "the trial allowance, and for a window that allows nothing (no plan), "
        "none of which refill.",
    )

    @classmethod
    def from_status(cls, status: CoPilotUsageStatus) -> "CoPilotUsagePublic":
        """Project the internal status onto the client-safe schema."""

        def window(w: UsageWindow) -> UsageWindowPublic | None:
            if w.limit < 0:
                # Negative limit = no cap configured for this window (the
                # self-hosted default, see ChatConfig) → hide the window
                # from the UI rather than divide-by-negative.
                return None
            if w.limit == 0:
                # Limit of 0 means "no spend allowed" — surface as fully
                # exhausted so the UI shows the user as blocked instead
                # of silently treating it as null/unlimited (which was
                # the source of the original autopilot paywall bypass).
                return UsageWindowPublic(
                    percent_used=100.0,
                    resets_at=w.resets_at,
                )
            # When at/over the cap, snap to exactly 100.0 so the UI's
            # rounded display and its exhaustion check (`percent_used >= 100`)
            # agree. Without this, e.g. 99.95% would render as "100% used"
            # via Math.round but fail the exhaustion check, leaving the
            # reset button hidden while the bar appears full.
            if w.used >= w.limit:
                pct = 100.0
            else:
                pct = round(100.0 * w.used / w.limit, 1)
                if status.tier == SubscriptionTier.TRIAL:
                    pct = min(pct, 99.9)
            return UsageWindowPublic(
                percent_used=pct,
                resets_at=w.resets_at,
            )

        daily, weekly = window(status.daily), window(status.weekly)
        readings = [
            reading
            for reading in (
                _reading("daily", status.daily, daily),
                _reading("weekly", status.weekly, weekly),
            )
            if reading is not None
        ]
        verdict = usage_verdict(
            readings,
            weekly_is_trial_allowance=status.weekly_is_trial_allowance,
            trial_spent=status.trial_spent,
        )
        return cls(
            daily=daily,
            weekly=weekly,
            tier=status.tier,
            reset_cost=status.reset_cost,
            state=verdict.state,
            limiting_window=verdict.limiting_window,
            resets_at=verdict.resets_at,
        )


def _reading(
    name: Literal["daily", "weekly"],
    window: UsageWindow,
    public: UsageWindowPublic | None,
) -> WindowReading | None:
    """A capped window as its meter shows it; None when it has no cap."""
    if public is None:
        return None
    return WindowReading(
        window=name,
        percent_used=public.percent_used,
        exhausted=window.used >= window.limit,
        resets_at=window.resets_at,
        refills=window.limit > 0,
    )


class RateLimitExceeded(Exception):
    """Raised when a user exceeds their CoPilot usage limit.

    ``reading`` is where the account stood against the limit (tier, and spend
    and cap in dollars), for analytics; ``refills_at`` is ``resets_at`` when
    the window refills, and None for a trial or a window that allows nothing.
    """

    def __init__(
        self,
        window: LimitWindow,
        resets_at: datetime,
        *,
        reading: LimitReading | None = None,
    ):
        self.window: LimitWindow = window
        self.resets_at = resets_at
        self.reading = reading or LimitReading()
        self.refills_at = refills_at(window, resets_at, self.reading)
        delta = resets_at - datetime.now(UTC)
        total_secs = delta.total_seconds()
        if total_secs <= 0:
            time_str = "now"
        else:
            hours = int(total_secs // 3600)
            minutes = int((total_secs % 3600) // 60)
            time_str = f"{hours}h {minutes}m" if hours > 0 else f"{minutes}m"
        super().__init__(
            f"You've reached your {window} usage limit. Resets in {time_str}."
        )


RateLimitUnavailable = UsageActivationUnavailable


class PlanChangedDuringRead(RateLimitUnavailable):
    """The plan the limits were read for isn't the user's any more: it changed
    between the two reads. Nothing is broken, so reading both again answers."""

    def __init__(self):
        super().__init__("Subscription changed while resolving usage limits")


_USAGE_READ_ATTEMPTS = 3
_Reading = TypeVar("_Reading")


async def read_under_one_plan(read: Callable[[], Awaitable[_Reading]]) -> _Reading:
    """What *read* finds, limits and usage both, read again when the plan
    changes between the two. Raises ``PlanChangedDuringRead`` if it keeps
    changing."""
    for _ in range(_USAGE_READ_ATTEMPTS - 1):
        try:
            return await read()
        except PlanChangedDuringRead:
            continue
    return await read()


async def get_usage_status(
    user_id: str,
    daily_cost_limit: int,
    weekly_cost_limit: int,
    rate_limit_reset_cost: int = 0,
    tier: SubscriptionTier = DEFAULT_TIER,
    fail_closed: bool = False,
    *,
    team_org_id: str | None = None,
) -> CoPilotUsageStatus:
    """Get current usage status for a user.

    Args:
        user_id: The user's ID.
        daily_cost_limit: Max microdollars of spend per day. 0 means no spend
            allowed (over-cap immediately).
        weekly_cost_limit: Max microdollars of spend per week. 0 means no
            spend allowed (over-cap immediately).
        rate_limit_reset_cost: Credit cost (cents) to reset daily limit (0 = disabled).
        tier: The user's rate-limit tier (included in the response).
        fail_closed: Raise ``RateLimitUnavailable`` when the counters can't be
            read, instead of reporting no usage. For callers that act on the
            figures rather than show them.
        team_org_id: The team organization whose plan sets the limits and
            ``tier`` (``backend.data.entitlement``): the user's own tier and
            trial don't apply, and the counters are theirs in that
            organization. None for the user's own plan and counters.

    Returns:
        CoPilotUsageStatus with current usage and limits in microdollars.
    """
    now = datetime.now(UTC)
    # In a team organization the counters are the member's own there, and
    # their personal plan, its activation and their trial don't come in.
    state = None if team_org_id else await get_ready_usage_state(user_id)
    generation = state.generation if state is not None else None
    if state is not None and await _effective_usage_tier(user_id, state.tier) != tier:
        raise PlanChangedDuringRead()
    if daily_cost_limit == 0 and weekly_cost_limit == 0:
        # No plan, or the trial is over: nothing can be spent, so the
        # counters don't matter. An ended trial still has its stale TRIAL
        # state here, which reports it as a spent trial rather than no plan.
        return _no_allowance_status(
            now,
            tier,
            trial_ended=state is not None and state.tier == SubscriptionTier.TRIAL,
        )
    d_key, w_key = usage_keys(user_id, generation, now, team_org_id)
    daily_used = 0
    weekly_used = 0
    try:
        redis = await get_redis_async()
        daily_raw, weekly_raw = await asyncio.gather(
            redis.get(d_key),
            redis.get(w_key),
        )
        daily_used = int(daily_raw or 0)
        weekly_used = int(weekly_raw or 0)
    except (
        RedisError,
        RedisClusterException,
        ConnectionError,
        OSError,
        ValueError,
    ) as exc:
        if generation is not None or fail_closed:
            raise RateLimitUnavailable("Paid usage state is unavailable") from exc
        logger.warning("Redis unavailable for usage status, returning zeros")

    weekly_reset = _weekly_reset_time(now=now)
    trial_spent = False
    weekly_is_trial_allowance = False
    if tier == SubscriptionTier.TRIAL:
        trial = await _subscription_trial(user_id)
        trial_spent = _trial_spent(trial)
        if trial and _trial_uses_total_budget(
            trial, daily_cost_limit, weekly_cost_limit
        ):
            # The client's weekly gauge also gates sending: it must retain
            # lifetime exhaustion after calendar resets and exclude beta spend.
            daily_used = min(daily_used, trial.cost_microdollars)
            weekly_used = trial.cost_microdollars
            weekly_cost_limit = trial.offer.total_cost_limit
            weekly_reset = trial.ends_at or now
            weekly_is_trial_allowance = True

    return CoPilotUsageStatus(
        daily=UsageWindow(
            used=daily_used,
            limit=daily_cost_limit,
            resets_at=_daily_reset_time(now=now),
        ),
        weekly=UsageWindow(
            used=weekly_used,
            limit=weekly_cost_limit,
            resets_at=weekly_reset,
        ),
        tier=tier,
        reset_cost=0 if tier == SubscriptionTier.TRIAL else rate_limit_reset_cost,
        trial_spent=trial_spent,
        weekly_is_trial_allowance=weekly_is_trial_allowance,
    )


def _no_allowance_status(
    now: datetime, tier: SubscriptionTier, *, trial_ended: bool
) -> CoPilotUsageStatus:
    return CoPilotUsageStatus(
        daily=UsageWindow(used=0, limit=0, resets_at=_daily_reset_time(now=now)),
        weekly=UsageWindow(used=0, limit=0, resets_at=_weekly_reset_time(now=now)),
        tier=tier,
        reset_cost=0,
        trial_spent=trial_ended,
    )


def _trial_spent(trial: "TrialState | None") -> bool:
    """No trial turn may start: the trial is over or its allowance is used.

    The same conditions :func:`check_rate_limit` refuses a trial turn on.
    """
    return (
        trial is None
        or not trial.active
        or trial.cost_microdollars >= trial.offer.total_cost_limit
    )


async def get_remaining_usd_budget(
    user_id: str,
    daily_cost_limit: int,
    weekly_cost_limit: int,
    floor_usd: float = 0.5,
    *,
    expected_tier: SubscriptionTier | str | None = None,
    team_org_id: str | None = None,
) -> float:
    """Return the user's remaining USD spend cap for the current windows.

    The result is the smaller of ``daily_remaining`` and ``weekly_remaining``
    expressed in USD.  Used to size the SDK's per-query ``max_budget_usd``
    so the in-CLI "wrap up gracefully" reminder fires earlier when the
    user is close to their actual cap, and to feed the baseline path's
    per-turn budget hint via :func:`build_budget_ctx`.

    Trials whose daily and weekly caps are at least their total cap use
    the durable lifetime remainder directly, independent of Redis windows.

    A limit of ``0`` is treated as "no spend allowed" — remaining = 0
    on that window; callers should not pass 0 expecting it to mean "no
    cap". A negative limit means that window has no cap (the self-hosted
    default); when both windows are uncapped the result is ``inf``.

    Failure modes:
        * Redis brown-out → ``floor_usd`` for Redis-backed windows (so callers
          using the value as a soft hint don't pretend the user has full budget;
          the pre-turn gate has already failed closed at 503 in this case,
          so we only land here from observability paths).  A caller that
          must tell "unknown" from "$0.00 left" passes a negative floor.

    Args:
        user_id: The user's ID.
        daily_cost_limit: Daily cap in microdollars. 0 = no spend allowed
            on this window; negative = no cap on this window.
        weekly_cost_limit: Weekly cap in microdollars. 0 = no spend allowed
            on this window; negative = no cap on this window.
        floor_usd: Lower bound on the returned value (USD).  Avoids
            handing the SDK a degenerate ``$0`` budget that would refuse
            to start a turn.  Set to ``0.0`` when the caller wants a
            faithful "no remaining budget" signal instead of a floor.
        team_org_id: The team organization whose plan sets the limits, so the
            user's own tier and trial don't apply and the counters are theirs
            in that organization.
    """
    # In a team organization the counters are the member's own there, and
    # their personal plan, its activation and their trial don't come in.
    state = None if team_org_id else await get_ready_usage_state(user_id)
    if (
        state is not None
        and expected_tier is not None
        and await _effective_usage_tier(user_id, state.tier) != expected_tier
    ):
        raise PlanChangedDuringRead()
    trial = None
    if state is not None and state.tier == SubscriptionTier.TRIAL:
        trial = await _subscription_trial(user_id)
        if trial is None or not trial.active:
            return 0.0
        if _trial_uses_total_budget(trial, daily_cost_limit, weekly_cost_limit):
            return (
                max(0, trial.offer.total_cost_limit - trial.cost_microdollars)
                / 1_000_000
            )
    now = datetime.now(UTC)
    d_key, w_key = usage_keys(
        user_id, state.generation if state is not None else None, now, team_org_id
    )
    try:
        redis = await get_redis_async()
        daily_raw, weekly_raw = await asyncio.gather(
            redis.get(d_key),
            redis.get(w_key),
        )
        daily_used = int(daily_raw or 0)
        weekly_used = int(weekly_raw or 0)
    except (RedisError, RedisClusterException, ConnectionError, OSError, ValueError):
        logger.warning("Redis unavailable for remaining-budget lookup, returning floor")
        return floor_usd

    # ``>= 0`` (not ``> 0``): a limit of 0 is "no spend allowed", so the
    # remaining is 0 on that window. Mirrors check_rate_limit's semantics:
    # only an explicitly negative limit (the self-hosted "no cap" sentinel)
    # skips a window, so an uncapped deployment resolves to float(inf).
    remaining_microdollars = float("inf")
    if daily_cost_limit >= 0:
        remaining_microdollars = min(
            remaining_microdollars, max(0, daily_cost_limit - daily_used)
        )
    if weekly_cost_limit >= 0:
        remaining_microdollars = min(
            remaining_microdollars, max(0, weekly_cost_limit - weekly_used)
        )
    remaining_usd = (
        remaining_microdollars / 1_000_000.0
        if remaining_microdollars != float("inf")
        else float("inf")
    )
    if trial:
        return min(
            remaining_usd,
            max(0, trial.offer.total_cost_limit - trial.cost_microdollars) / 1_000_000,
        )
    return max(floor_usd, remaining_usd)


async def build_budget_ctx(
    user_id: str | None,
    default_daily_cost_limit: int,
    default_weekly_cost_limit: int,
) -> str:
    """Build the inner content for an ``<budget_context>`` block.

    Returns the *inner* text — the caller (``inject_user_context``)
    wraps it in the ``<budget_context>`` tag.  Combines the tier-limit
    lookup (``get_global_rate_limits``) and the remaining-USD lookup
    (``get_remaining_usd_budget``) so callers don't have to compose
    them by hand on every turn.

    Returns ``""`` when:
        * no ``user_id`` is available,
        * the user has 0 remaining budget (they shouldn't be here — the
          paywall dep raises 402 first — but defend against drift),
        * Redis is unavailable (we'd rather emit nothing than a
          misleading ``$0.00`` hint — the pre-turn gate already fails
          closed at 503 in that case).
    """
    if not user_id:
        return ""
    daily_limit, weekly_limit, _tier = await get_global_rate_limits(
        user_id,
        default_daily_cost_limit,
        default_weekly_cost_limit,
    )
    remaining = await get_remaining_usd_budget(
        user_id=user_id,
        daily_cost_limit=daily_limit,
        weekly_cost_limit=weekly_limit,
        # 0.0 here is a sentinel meaning "Redis brown-out / no value" —
        # we map it back to "" below so the model doesn't see a
        # misleading $0.00 hint when our metrics are degraded.
        floor_usd=0.0,
        expected_tier=_tier,
    )
    if remaining == float("inf") or remaining <= 0.0:
        return ""
    return (
        f"Approximate remaining USD budget for this user: ${remaining:.2f}.\n"
        "Pace your tool use and reasoning depth so the response stays "
        "within this envelope."
    )


async def no_allowance_reading(
    user_id: str, tier: SubscriptionTier
) -> tuple[Literal["trial", "weekly"], LimitReading]:
    """The limit that stops an account whose windows allow nothing, and the
    reading to report with it.

    An ended trial (its usage state still reads ``TRIAL``) is the trial's
    allowance, used up; anything else is no plan, which reads as a weekly
    window of nothing. Neither refills.
    """
    state = await get_ready_usage_state(user_id)
    if state.tier == SubscriptionTier.TRIAL:
        return "trial", LimitReading(tier=state.tier.value, cap=0.0)
    return "weekly", LimitReading(tier=tier.value, cap=0.0)


async def platform_spend_refusal(
    user_id: str | None, *, surface: BlockedSurface
) -> str | None:
    """Why a call billed to the platform's own key may not run for *user_id* now.

    Turn admission checks the allowance once per turn; a tool call or a dry run
    that pays a provider itself asks again right before each call. Fails closed
    when the allowance can't be read. ``None`` means the call may run. A
    refusal sends ``chat_blocked`` for *surface*.
    """
    if not user_id:
        return None
    daily, weekly, tier = await get_global_rate_limits(
        user_id,
        _chat_config.daily_cost_limit_microdollars,
        _chat_config.weekly_cost_limit_microdollars,
    )
    if daily == 0 and weekly == 0:
        await _track_no_allowance(user_id, tier, surface)
        return "Your plan has no usage allowance for this right now."
    try:
        await check_rate_limit(
            user_id=user_id,
            daily_cost_limit=daily,
            weekly_cost_limit=weekly,
            expected_tier=tier,
        )
    except RateLimitExceeded as e:
        track_limit_exceeded(user_id, e, surface=surface)
        return str(e)
    except RateLimitUnavailable:
        logger.warning(
            f"Usage limits unreadable for user {user_id}; refusing platform spend",
            exc_info=True,
        )
        return "Usage limits can't be checked right now. Retry shortly."
    return None


async def _track_no_allowance(
    user_id: str, tier: SubscriptionTier, surface: BlockedSurface
) -> None:
    """``chat_blocked`` for a call refused because nothing is allowed, as the
    turn gate names it. Never raises: the refusal stands either way."""
    try:
        limit, reading = await no_allowance_reading(user_id, tier)
    except Exception:
        logger.warning("Could not read the usage state for chat_blocked", exc_info=True)
        limit, reading = "weekly", LimitReading(tier=tier.value, cap=0.0)
    track_chat_blocked(
        user_id, limit=limit, outcome="refused", surface=surface, reading=reading
    )


async def check_rate_limit(
    user_id: str,
    daily_cost_limit: int,
    weekly_cost_limit: int,
    *,
    skip_daily: bool = False,
    expected_tier: SubscriptionTier | str | None = None,
    team_org_id: str | None = None,
) -> None:
    """Check if user is within rate limits.

    Raises :class:`RateLimitExceeded` when the user is at-or-over their cap
    and :class:`RateLimitUnavailable` when Redis is unreachable so the
    caller must fail closed (HTTP 503) — the daily/weekly USD caps are
    real money and cannot be bypassed by a Redis brown-out.

    Trials whose period caps are at least their lifetime cap use the durable
    trial counter alone. Their remaining allowance survives Redis outages,
    and resetting Redis cannot replenish their lifetime budget.

    A limit of ``0`` means "no spend allowed", not "unlimited". A negative
    limit disables that window's check entirely — the explicit "no cap"
    sentinel that self-hosted distributions export (see ChatConfig) — so
    an uncapped window never raises. Routes that want to skip rate-limiting
    entirely should not call this function. Entitlement is enforced
    upstream by ``backend.data.entitlement`` (the ``enforce_payment_paywall``
    route dependency), so this function is purely about per-window USD usage.
    ``team_org_id`` names the team organization whose plan sets the limits:
    the user's own tier and trial don't apply, and the counters are theirs in
    that organization.

    ``skip_daily`` skips the daily-cap check; the weekly cap still
    applies. Used by the dream pass so a user with a busy interactive
    day still gets their nightly background pass — dream rolls under
    the weekly account ceiling instead.

    This is a pre-turn soft check. The authoritative usage counter is updated
    by ``record_cost_usage()`` after the turn completes. Under concurrency,
    two parallel turns may both pass this check against the same snapshot.
    This is acceptable because cost-based limits are approximate by nature
    (the exact cost is unknown until after generation).
    """
    now = datetime.now(UTC)
    if team_org_id is not None:
        # The organization's plan sets the limits and its tier (*expected_tier*)
        # is the one a refusal reads; the counters are the member's own there.
        # Their personal plan, its activation and their trial don't come in.
        d_key, w_key = usage_keys(user_id, None, now, team_org_id)
        tier = _tier_name(expected_tier)
    else:
        state = await get_ready_usage_state(user_id)
        if (
            expected_tier is not None
            and await _effective_usage_tier(user_id, state.tier) != expected_tier
        ):
            raise PlanChangedDuringRead()
        d_key, w_key = usage_keys(user_id, state.generation, now)
        tier = state.tier.value
        if state.tier == SubscriptionTier.TRIAL:
            trial = await _subscription_trial(user_id)
            if trial is None or not trial.active:
                raise RateLimitExceeded("trial", now, reading=LimitReading(tier=tier))
            if trial.cost_microdollars >= trial.offer.total_cost_limit:
                raise RateLimitExceeded(
                    "trial",
                    trial.ends_at or now,
                    reading=LimitReading(
                        tier=tier,
                        used=usd(trial.cost_microdollars),
                        cap=usd(trial.offer.total_cost_limit),
                    ),
                )
            if _trial_uses_total_budget(trial, daily_cost_limit, weekly_cost_limit):
                return
    if (skip_daily or daily_cost_limit < 0) and weekly_cost_limit < 0:
        return
    try:
        redis = await get_redis_async()
        daily_raw, weekly_raw = await asyncio.gather(
            redis.get(d_key),
            redis.get(w_key),
        )
        daily_used = int(daily_raw or 0)
        weekly_used = int(weekly_raw or 0)
    except (
        RedisError,
        RedisClusterException,
        ConnectionError,
        OSError,
        ValueError,
    ) as exc:
        # RedisClusterException covers SlotNotCoveredError raised during a
        # GKE rolling restart (it does NOT inherit from RedisError, only
        # from Exception, so it would otherwise bubble up as a 500 — which
        # is exactly the brown-out scenario this PR is meant to handle).
        # ValueError covers a corrupt non-numeric counter value (partial
        # write or wrong-type SET). Same spirit either way: we cannot prove
        # the user is under their cap, so fail closed.
        logger.warning("Rate limit state unreadable, rejecting request: %s", exc)
        raise RateLimitUnavailable() from exc

    # ``>= 0`` (not ``> 0``): a limit of 0 means "no spend allowed", and
    # any usage at or above 0 is over-cap. The previous ``> 0`` check
    # silently treated 0 as unlimited, which collided with the multiplier-
    # collapse semantics of :func:`get_global_rate_limits` and produced
    # the autopilot paywall bypass. Only an explicitly negative limit — the
    # self-hosted "no cap" sentinel — skips a window.
    #
    # Weekly first: with both windows used up, the user is blocked until the
    # one that refills last, and the weekly window never refills before the
    # daily one (on Sundays they refill together).
    if weekly_cost_limit >= 0 and weekly_used >= weekly_cost_limit:
        raise RateLimitExceeded(
            "weekly",
            _weekly_reset_time(now=now),
            reading=LimitReading(
                tier=tier, used=usd(weekly_used), cap=usd(weekly_cost_limit)
            ),
        )

    if not skip_daily and daily_cost_limit >= 0 and daily_used >= daily_cost_limit:
        raise RateLimitExceeded(
            "daily",
            _daily_reset_time(now=now),
            reading=LimitReading(
                tier=tier, used=usd(daily_used), cap=usd(daily_cost_limit)
            ),
        )


def _trial_uses_total_budget(
    trial: "TrialState", daily_cost_limit: int, weekly_cost_limit: int
) -> bool:
    """Redundant window caps must not count spending from before the trial."""
    return (
        daily_cost_limit >= trial.offer.total_cost_limit
        and weekly_cost_limit >= trial.offer.total_cost_limit
    )


async def reset_daily_usage(
    user_id: str, daily_cost_limit: int = 0, *, team_org_id: str | None = None
) -> bool:
    """Reset a user's daily cost usage counter in Redis.

    Called after a user pays credits to extend their daily limit.
    Also reduces the weekly usage counter by ``daily_cost_limit`` microdollars
    (clamped to 0) so the user effectively gets one extra day's worth of
    weekly capacity.

    Args:
        user_id: The user's ID.
        daily_cost_limit: The configured daily cost limit in microdollars.
            When positive, the weekly counter is reduced by this amount.
        team_org_id: Reset the user's counters in this team organization
            instead of their own.

    Returns False if Redis is unavailable so the caller can handle
    compensation (fail-closed for billed operations, unlike the read-only
    rate-limit checks which fail-open).
    """
    now = datetime.now(UTC)
    try:
        redis = await get_redis_async()

        d_key, w_key = await _counters_of(user_id, now, team_org_id)

        # Daily and weekly keys hash to different cluster slots, so cross-key
        # MULTI/EXEC is not available. Issue the writes sequentially — the
        # failure mode (daily deleted, weekly not decremented) is a
        # best-effort refund budget that the read path already tolerates.
        await redis.delete(d_key)
        if daily_cost_limit > 0:
            await _decr_counter_floor_zero(redis, w_key, daily_cost_limit)

        logger.info("Reset daily usage for user %s", user_id[:8])
        return True
    except (
        RedisError,
        RedisClusterException,
        ConnectionError,
        OSError,
        UsageActivationUnavailable,
    ):
        logger.warning("Redis unavailable for resetting daily usage")
        return False


_RESET_LOCK_PREFIX = "copilot:reset_lock"
_RESET_COUNT_PREFIX = "copilot:reset_count"


async def acquire_reset_lock(user_id: str, ttl_seconds: int = 10) -> bool:
    """Acquire a short-lived lock to serialize rate limit resets per user."""
    try:
        redis = await get_redis_async()
        key = f"{_RESET_LOCK_PREFIX}:{user_id}"
        return bool(await redis.set(key, "1", nx=True, ex=ttl_seconds))
    except (RedisError, RedisClusterException, ConnectionError, OSError) as exc:
        logger.warning("Redis unavailable for reset lock, rejecting reset: %s", exc)
        return False


async def release_reset_lock(user_id: str) -> None:
    """Release the per-user reset lock."""
    try:
        redis = await get_redis_async()
        await redis.delete(f"{_RESET_LOCK_PREFIX}:{user_id}")
    except (RedisError, RedisClusterException, ConnectionError, OSError):
        pass  # Lock will expire via TTL


async def get_daily_reset_count(user_id: str) -> int | None:
    """Get how many times the user has reset today.

    Returns None when Redis is unavailable so callers can fail-closed
    for billed operations (as opposed to failing open for read-only
    rate-limit checks).
    """
    now = datetime.now(UTC)
    try:
        redis = await get_redis_async()
        key = f"{_RESET_COUNT_PREFIX}:{user_id}:{now.strftime('%Y-%m-%d')}"
        val = await redis.get(key)
        return int(val or 0)
    except (RedisError, RedisClusterException, ConnectionError, OSError, ValueError):
        # ValueError: corrupt non-numeric counter — fail-closed for billed
        # resets (returning None makes the caller refuse the billed reset).
        logger.warning("Redis unavailable for reading daily reset count")
        return None


async def increment_daily_reset_count(user_id: str) -> None:
    """Increment and track how many resets this user has done today."""
    now = datetime.now(UTC)
    try:
        redis = await get_redis_async()
        key = f"{_RESET_COUNT_PREFIX}:{user_id}:{now.strftime('%Y-%m-%d')}"
        pipe = redis.pipeline(transaction=True)
        pipe.incr(key)
        seconds_until_reset = int((_daily_reset_time(now=now) - now).total_seconds())
        pipe.expire(key, max(seconds_until_reset, 1))
        await pipe.execute()
    except (RedisError, RedisClusterException, ConnectionError, OSError):
        logger.warning("Redis unavailable for tracking reset count")


async def record_cost_usage(
    user_id: str,
    cost_microdollars: int,
    *,
    skip_daily: bool = False,
) -> None:
    """Record a user's generation spend against daily and weekly counters.

    ``cost_microdollars`` is the real generation cost reported by the
    provider (OpenRouter's ``usage.cost`` or the Claude Agent SDK's
    ``total_cost_usd`` converted to microdollars). Because the provider
    cost already reflects model pricing and cache discounts, this function
    carries no pricing table or weighting — it just increments counters.

    The counters and the trial are the ones the usage attribution in force
    names (``trial_cost_context``), else the user's own: work in a team
    organization counts in the user's counters there and never toward their
    personal trial.

    Args:
        user_id: The user's ID.
        cost_microdollars: Spend to record in microdollars (1 USD = 1_000_000).
            Non-positive values are ignored.
        skip_daily: When True, only the weekly counter is incremented. Used
            by the dream pass so background work doesn't eat the user's
            interactive daily budget. Dream still counts toward the weekly
            cap so a user can't dream-pass their way out of an account-wide
            spend ceiling.
    """
    cost_microdollars = max(0, cost_microdollars)
    if cost_microdollars <= 0:
        return
    context = await capture_cost_context(user_id)
    if context.trial_id is not None:
        await credit_db().record_subscription_trial_cost(
            user_id, cost_microdollars, trial_id=context.trial_id
        )

    logger.info(
        "Recording copilot spend: %d microdollars (skip_daily=%s)",
        cost_microdollars,
        skip_daily,
    )

    now = datetime.now(UTC)
    d_key, w_key = usage_keys(user_id, context.generation, now, context.team_org_id)
    daily_ttl = max(int((_daily_reset_time(now=now) - now).total_seconds()), 1)
    weekly_ttl = max(int((_weekly_reset_time(now=now) - now).total_seconds()), 1)
    try:
        redis = await get_redis_async()
        # Daily and weekly keys hash to different cluster slots — cross-slot
        # MULTI/EXEC is not supported, so each counter gets its own
        # single-key transaction. Per-counter INCRBY+EXPIRE atomicity is the
        # invariant that matters; the two counters are independent budgets.
        if not skip_daily:
            await _incr_counter_atomic(redis, d_key, cost_microdollars, daily_ttl)
        await _incr_counter_atomic(redis, w_key, cost_microdollars, weekly_ttl)
    except (RedisError, RedisClusterException, ConnectionError, OSError):
        logger.warning(
            "Redis unavailable for recording cost usage (microdollars=%d)",
            cost_microdollars,
        )


async def _incr_counter_atomic(
    redis: AsyncRedisClient, key: str, delta: int, ttl_seconds: int
) -> None:
    """INCRBY + EXPIRE on a single key inside a MULTI/EXEC transaction."""
    pipe = redis.pipeline(transaction=True)
    pipe.incrby(key, delta)
    pipe.expire(key, ttl_seconds)
    await pipe.execute()


# Atomic DECRBY + floor-to-zero so a concurrent INCRBY from record_cost_usage
# cannot be lost. DELETE on underflow also avoids leaving a zero-valued key
# with no TTL, which the non-atomic set-with-keepttl variant could do.
_DECR_FLOOR_ZERO_SCRIPT = """
local value = redis.call("DECRBY", KEYS[1], ARGV[1])
if value < 0 then
    redis.call("DEL", KEYS[1])
    return 0
end
return value
"""


async def _decr_counter_floor_zero(
    redis: AsyncRedisClient, key: str, delta: int
) -> None:
    """Atomically DECRBY ``delta`` on ``key`` and DEL on underflow.

    DEL on underflow avoids leaving a zero-valued key without a TTL, so the
    next INCRBY in ``record_cost_usage`` re-seeds both the value and the
    expiry in one shot.
    """
    await redis.eval(_DECR_FLOOR_ZERO_SCRIPT, 1, key, delta)


class _UserNotFoundError(Exception):
    """Raised when a user record is missing or has no subscription tier.

    Raising (rather than returning ``DEFAULT_TIER``) prevents ``@cached``
    from persisting the fallback, which would otherwise keep serving NO_TIER
    for up to the TTL after the user's real tier is set.
    """


@cached(maxsize=1000, ttl_seconds=300, shared_cache=True)
async def _fetch_user_tier(user_id: str) -> SubscriptionTier:
    """Fetch the user's rate-limit tier, cached across pods.

    Only successful lookups are cached. Missing users raise
    ``_UserNotFoundError`` so ``@cached`` never stores the fallback.

    Distinguishes "row genuinely missing" (``user_db().get_user_by_id``
    raises ``ValueError``) from "transient DB / Prisma error" (other
    exceptions propagate as-is). Without this distinction a Supabase
    blip would silently degrade every paying user to NO_TIER and
    ``enforce_payment_paywall`` would 402 them — contradicting its
    503-on-blip contract.
    """
    try:
        user = await user_db().get_user_by_id(user_id)
    except ValueError:
        # ValueError = "User not found" per get_user_by_id's contract.
        raise _UserNotFoundError(user_id)
    if user.subscription_tier:
        return SubscriptionTier(user.subscription_tier)
    raise _UserNotFoundError(user_id)


async def _subscription_trial(user_id: str) -> TrialState | None:
    """The user's trial; one read serves every check inside ``trial_reads_shared``."""
    return await shared_trial_read(
        user_id, lambda: credit_db().get_subscription_trial(user_id)
    )


_STRIPE_RECONCILE_PREFIX = "stripe_reconcile:"
_STRIPE_RECONCILE_TTL = 300  # seconds — matches the tier cache TTL


async def _maybe_reconcile_stripe_tier(user_id: str) -> bool:
    """Gate a lazy Stripe subscription check to at most once per 5 min per user.

    Sets a Redis NX key before calling Stripe so concurrent requests don't
    all fan out simultaneously. The key is deleted on transient errors so
    the next request can retry. Returns True when a subscription was found
    and synced (tier was updated in DB + cache cleared).

    The DB work routes through ``credit_db()`` so the reconcile also works
    from Prisma-less processes (scheduler-server, copilot-executor), where
    a direct ``backend.data.credit`` call would raise
    ``ClientNotConnectedError``.
    """
    gate_key = f"{_STRIPE_RECONCILE_PREFIX}{user_id}"
    try:
        redis = await get_redis_async()
        if not await redis.set(gate_key, "1", nx=True, ex=_STRIPE_RECONCILE_TTL):
            return False  # already checked recently
    except Exception as exc:
        logger.warning(
            "stripe_reconcile: redis gate unavailable for %s: %s", user_id[:8], exc
        )
        return False

    try:
        return await credit_db().reconcile_stripe_tier_for_user(user_id)
    except Exception as exc:
        logger.warning("stripe_reconcile: check failed for %s: %s", user_id[:8], exc)
        try:
            await redis.delete(gate_key)
        except Exception:
            pass
        return False


async def get_user_tier(user_id: str) -> SubscriptionTier:
    """Read tier and activation readiness together, without the tier cache."""
    state = await get_ready_usage_state(user_id)
    tier = SubscriptionTier(state.tier)
    if tier == SubscriptionTier.TRIAL:
        return await _effective_usage_tier(user_id, tier)
    if tier == SubscriptionTier.NO_TIER and await _maybe_reconcile_stripe_tier(user_id):
        # The reconcile wrote the tier: read it again rather than the
        # request's shared copy from before.
        forget_usage_state(user_id)
        return SubscriptionTier((await get_ready_usage_state(user_id)).tier)
    return tier


async def _effective_usage_tier(
    user_id: str, tier: SubscriptionTier
) -> SubscriptionTier:
    if tier == SubscriptionTier.TRIAL:
        trial = await _subscription_trial(user_id)
        if trial is None or not trial.active:
            return SubscriptionTier.NO_TIER
    return tier


# Expose cache management on the public function so callers (including tests)
# never need to reach into the private ``_fetch_user_tier``.
get_user_tier.cache_clear = _fetch_user_tier.cache_clear  # type: ignore[attr-defined]
get_user_tier.cache_delete = _fetch_user_tier.cache_delete  # type: ignore[attr-defined]


async def get_workspace_storage_limit_bytes(user_id: str) -> int:
    """Return the workspace storage cap in bytes for the user's own tier.

    Callers outside ``backend.data.entitlement_limits`` use its org-aware
    ``get_workspace_storage_limit_bytes(user_id, org_id)`` instead.
    """
    return await storage_limit_bytes_for_tier(await get_user_tier(user_id))


async def storage_limit_bytes_for_tier(tier: SubscriptionTier) -> int:
    """The workspace storage cap in bytes that *tier* gives one person."""
    limits_mb = await get_workspace_storage_limits_mb()
    tier_key = getattr(tier, "value", str(tier))
    fallback_mb = limits_mb.get(
        DEFAULT_TIER.value,
        _DEFAULT_TIER_WORKSPACE_STORAGE_MB[DEFAULT_TIER],
    )
    mb = limits_mb.get(tier_key, fallback_mb)
    return mb * 1024 * 1024


async def set_user_tier(user_id: str, tier: SubscriptionTier) -> None:
    """Persist the user's rate-limit tier to the database.

    Invalidates the caches that expose ``subscription_tier`` so the change
    takes effect immediately, and syncs the PostHog person, which carries the
    tier, in the background. If the user has an active Stripe subscription
    on a mismatched price, emits a WARNING; Stripe remains the billing
    source of truth and the next webhook will reconcile the DB tier.

    Raises:
        prisma.errors.RecordNotFoundError: If the user does not exist.
    """
    await PrismaUser.prisma().update(
        where={"id": user_id},
        data={"subscriptionTier": tier.value},
    )
    get_user_tier.cache_delete(user_id)  # type: ignore[attr-defined]
    get_user_by_id.cache_delete(user_id)  # type: ignore[attr-defined]
    schedule_posthog_lifecycle_sync(user_id)

    # Fire-and-forget drift check so admin bulk ops don't wait on Stripe.
    asyncio.ensure_future(_drift_check_background(user_id, tier))


async def _drift_check_background(user_id: str, tier: SubscriptionTier) -> None:
    """Run the Stripe drift check in the background, logging rather than raising."""
    try:
        await asyncio.wait_for(
            _warn_if_stripe_subscription_drifts(user_id, tier),
            timeout=5.0,
        )
        logger.debug(
            "set_user_tier: drift check completed for user=%s admin_tier=%s",
            user_id,
            tier.value,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "set_user_tier: drift check timed out for user=%s admin_tier=%s",
            user_id,
            tier.value,
        )
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception(
            "set_user_tier: drift check background task failed for"
            " user=%s admin_tier=%s",
            user_id,
            tier.value,
        )


async def _warn_if_stripe_subscription_drifts(
    user_id: str, new_tier: SubscriptionTier
) -> None:
    """Emit a WARNING when an admin tier override leaves an active Stripe
    subscription on a mismatched price."""
    # Local import: breaks a credit <-> rate_limit circular at module load.
    from backend.data.credit import _get_active_subscription, get_subscription_price_id

    try:
        user = await get_user_by_id(user_id)
        if not getattr(user, "stripe_customer_id", None):
            return
        sub = await _get_active_subscription(user.stripe_customer_id)
        if sub is None:
            return
        items = sub["items"].data
        if not items:
            return
        price = items[0].price
        current_price_id = price if isinstance(price, str) else price.id
        # Inside the try/except: an LD SDK failure here must not turn a
        # best-effort diagnostic into a 500 after the DB write committed.
        # Match either cycle so a yearly subscriber on the right tier doesn't
        # spuriously trigger the drift warning.
        expected_monthly, expected_yearly = await asyncio.gather(
            get_subscription_price_id(new_tier, "monthly"),
            get_subscription_price_id(new_tier, "yearly"),
        )
    except Exception:
        logger.debug(
            "_warn_if_stripe_subscription_drifts: drift lookup failed for"
            " user=%s; skipping drift warning",
            user_id,
            exc_info=True,
        )
        return
    if current_price_id and current_price_id in (expected_monthly, expected_yearly):
        return
    logger.warning(
        "Admin tier override will drift from Stripe: user=%s admin_tier=%s"
        " stripe_sub=%s stripe_price=%s expected_prices=(monthly=%s, yearly=%s)"
        " — the next customer.subscription.updated webhook will reconcile the"
        " DB tier back to whatever Stripe has; cancel or modify the Stripe"
        " subscription if you intended the admin override to stick.",
        user_id,
        new_tier.value,
        sub.id,
        current_price_id,
        expected_monthly,
        expected_yearly,
    )


async def get_stripe_sweep_revert_warning(
    user_id: str, tier: SubscriptionTier
) -> str | None:
    """Explain when the Stripe reconciliation sweep would undo an admin grant.

    The sweep treats every user who has a Stripe customer (other than
    ENTERPRISE) as Stripe-billed and sets their tier from the live
    subscription: the tier of the subscription's price, NO_TIER when there is
    no active or trialing subscription. Two admin grants are therefore
    reverted on the next sweep, silently:

    - a paid tier on a user with a customer but no subscription (an old
      top-up, a canceled plan) goes back to NO_TIER;
    - a tier that differs from the user's live subscription (MAX granted to a
      PRO payer) goes back to the subscription's tier.

    Returns a message for the admin in either case, None when the grant is
    safe. A subscription whose price is not in the configured tier map (a
    trial enrollment, an unknown price) yields None: what the sweep does with
    it depends on state this check cannot see, so it stays quiet rather than
    guess.

    Raises on Stripe/DB failure; the caller decides how to degrade.
    """
    if tier in (SubscriptionTier.NO_TIER, SubscriptionTier.ENTERPRISE):
        return None
    # Local import: breaks a credit <-> rate_limit circular at module load.
    from backend.data.credit import _get_active_subscription, build_price_to_tier_map

    user = await get_user_by_id(user_id)
    if not user.stripe_customer_id:
        return None
    sub = await _get_active_subscription(user.stripe_customer_id)
    if sub is None:
        logger.warning(
            "Admin tier grant will be reverted by the Stripe sweep: user=%s"
            " admin_tier=%s stripe_customer=%s has no active subscription",
            user_id,
            tier.value,
            user.stripe_customer_id,
        )
        return (
            "This user already has a Stripe customer with no active subscription. "
            "The Stripe reconciliation sweep treats such accounts as Stripe-billed "
            f"and will revert this {tier.value} grant to NO_TIER within "
            f"{_sweep_interval_text()}. Use ENTERPRISE for a plan Stripe must not "
            "manage, or give the user a real Stripe subscription."
        )
    stripe_tier = (await build_price_to_tier_map()).get(_subscription_price_id(sub))
    if stripe_tier is None or stripe_tier == tier:
        return None
    logger.warning(
        "Admin tier grant will be reverted by the Stripe sweep: user=%s"
        " admin_tier=%s stripe_customer=%s stripe_sub=%s is on %s",
        user_id,
        tier.value,
        user.stripe_customer_id,
        sub.id,
        stripe_tier.value,
    )
    return (
        f"This user has an active Stripe subscription on {stripe_tier.value}. "
        "The Stripe reconciliation sweep sets the tier from that subscription "
        f"and will revert this {tier.value} grant to {stripe_tier.value} within "
        f"{_sweep_interval_text()}. Use ENTERPRISE for a plan Stripe must not "
        "manage, or change the user's Stripe subscription instead."
    )


def _subscription_price_id(sub: "stripe.Subscription") -> str:
    items = sub["items"].data
    if not items:
        return ""
    price = items[0].price
    return price if isinstance(price, str) else price.id


def _sweep_interval_text() -> str:
    from backend.util.settings import Config

    hours = Config().stripe_tier_reconcile_interval_hours
    return f"{hours} hour{'s' if hours != 1 else ''}"


async def get_global_rate_limits(
    user_id: str,
    config_daily: int,
    config_weekly: int,
) -> tuple[int, int, SubscriptionTier]:
    """Resolve global rate limits from PostHog, falling back to config.

    Values are microdollars. The base limits (from the flag or config) are
    multiplied by the user's tier multiplier so that higher tiers receive
    proportionally larger allowances.

    Args:
        user_id: User ID for LD flag evaluation context.
        config_daily: Fallback daily cost limit (microdollars) from ChatConfig.
        config_weekly: Fallback weekly cost limit (microdollars) from ChatConfig.

    Returns:
        (daily_cost_limit, weekly_cost_limit, tier) — limits in microdollars.

    The user's own tier; callers outside ``backend.data.entitlement_limits``
    use its org-aware ``get_global_rate_limits`` instead.
    """
    tier = await get_user_tier(user_id)
    return await rate_limits_for_tier(user_id, tier, config_daily, config_weekly)


async def rate_limits_for_tier(
    user_id: str,
    tier: SubscriptionTier,
    config_daily: int,
    config_weekly: int,
) -> tuple[int, int, SubscriptionTier]:
    """The daily and weekly limits *tier* gives *user_id*, in microdollars.

    A trial's limits are the user's own trial offer; an ended trial gives
    nothing. ``NO_TIER`` gives nothing while ``ENABLE_PLATFORM_PAYMENT`` is on.
    """
    try:
        override = await _fetch_cost_limits_flag()
    except Exception:
        logger.warning("get_global_rate_limits: LD lookup failed", exc_info=True)
        override = None
    override = override or {}
    daily = override.get("daily", config_daily)
    weekly = override.get("weekly", config_weekly)

    # Apply tier multiplier — resolved through LD (copilot-tier-multipliers)
    # so multipliers can be tuned without a deploy. Falls back to the defaults
    # when LD is unavailable. NO_TIER+paywall is gated upstream by
    # ``enforce_payment_paywall`` (HTTP 402 before this is reached); the
    # only NO_TIER path that gets here is a deployment with payment off, which
    # falls back to BASIC limits.
    if tier == SubscriptionTier.TRIAL:
        trial = await _subscription_trial(user_id)
        if trial is None or not trial.active:
            return 0, 0, SubscriptionTier.NO_TIER
        return trial.offer.daily_cost_limit, trial.offer.weekly_cost_limit, tier
    multipliers = await get_tier_multipliers()
    multiplier = multipliers.get(tier.value, 1.0)
    if tier == SubscriptionTier.NO_TIER and not is_platform_payment_enabled():
        multiplier = multipliers.get(SubscriptionTier.BASIC.value, 1.0)
    if multiplier != 1.0:
        # Cast back to int to preserve the microdollar integer contract
        # downstream — fractional LD multipliers (e.g. 8.5×) truncate at the
        # last microdollar, which is well below any meaningful precision.
        daily = int(daily * multiplier) if daily >= 0 else daily
        weekly = int(weekly * multiplier) if weekly >= 0 else weekly

    return daily, weekly, tier


async def reset_user_usage(
    user_id: str, *, reset_weekly: bool = False, team_org_id: str | None = None
) -> None:
    """Reset a user's usage counters.

    Always deletes the daily Redis key.  When *reset_weekly* is ``True``,
    the weekly key is deleted as well. With *team_org_id* these are the
    user's counters in that team organization, not their own.

    Unlike read paths (``get_usage_status``, ``check_rate_limit``) which
    fail-open on Redis errors, resets intentionally re-raise so the caller
    knows the operation did not succeed.  A silent failure here would leave
    the admin believing the counters were zeroed when they were not.
    """
    now = datetime.now(UTC)
    d_key, w_key = await _counters_of(user_id, now, team_org_id)
    try:
        redis = await get_redis_async()
        # Daily and weekly keys hash to different cluster slots — multi-key
        # DELETE would raise CROSSSLOT, so issue separate calls.
        await redis.delete(d_key)
        if reset_weekly:
            await redis.delete(w_key)
    except (RedisError, RedisClusterException, ConnectionError, OSError):
        logger.warning("Redis unavailable for resetting user usage")
        raise


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


async def _counters_of(
    user_id: str, now: datetime, team_org_id: str | None
) -> tuple[str, str]:
    """The daily and weekly counters at *now*: the person's own, under their
    plan's activation, or theirs in *team_org_id*, which their personal
    activation doesn't come into."""
    if team_org_id is not None:
        return usage_keys(user_id, None, now, team_org_id)
    state = await get_ready_usage_state(user_id)
    return usage_keys(user_id, state.generation, now)


def _tier_name(tier: SubscriptionTier | str | None) -> str | None:
    """*tier* as a reading names it."""
    return None if tier is None else SubscriptionTier(tier).value


def _daily_key(user_id: str, now: datetime | None = None) -> str:
    if now is None:
        now = datetime.now(UTC)
    return f"{_USAGE_KEY_PREFIX}:daily:{user_id}:{now.strftime('%Y-%m-%d')}"


def _weekly_key(user_id: str, now: datetime | None = None) -> str:
    if now is None:
        now = datetime.now(UTC)
    year, week, _ = now.isocalendar()
    return f"{_USAGE_KEY_PREFIX}:weekly:{user_id}:{year}-W{week:02d}"


def _daily_reset_time(now: datetime | None = None) -> datetime:
    """Calculate when the current daily window resets (next midnight UTC)."""
    if now is None:
        now = datetime.now(UTC)
    return now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1)


def _weekly_reset_time(now: datetime | None = None) -> datetime:
    """Calculate when the current weekly window resets (next Monday 00:00 UTC)."""
    if now is None:
        now = datetime.now(UTC)
    days_until_monday = (7 - now.weekday()) % 7 or 7
    return now.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
        days=days_until_monday
    )


# ---------------------------------------------------------------------------
# Personal paywall
# ---------------------------------------------------------------------------
#
# The user's own plan only. Every caller goes through
# ``backend.data.entitlement``, which applies this rule in the user's personal
# organization (or when no organization is known) and an organization's plan
# in a team organization; ``backend/data/entitlement_architecture_test.py``
# refuses direct calls from anywhere else.


async def is_user_paywalled(user_id: str) -> bool:
    """Return ``True`` if the user's own plan gives no paywalled features.

    Missing users, incomplete activations, and lookup errors propagate:
    HTTP gates return 503, and background work fails or retries without
    spending while entitlement is unknown. A confirmed ``NO_TIER`` user
    is paywalled iff ``ENABLE_PLATFORM_PAYMENT`` is on.
    """
    tier = SubscriptionTier((await get_ready_usage_state(user_id)).tier)
    if tier == SubscriptionTier.TRIAL:
        trial = await _subscription_trial(user_id)
        return trial is None or not trial.active
    if tier != SubscriptionTier.NO_TIER:
        return False
    return is_platform_payment_enabled()
