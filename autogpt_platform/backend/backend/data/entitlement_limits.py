"""Otto's usage limits and workspace storage under the entitled tier.

The tier comes from ``backend.data.entitlement``: the user's own plan in a
personal organization, the team organization's plan in a team organization
they work in (a live one they are an active member of). Limits are per
person, so each seat gets the tier's whole allowance; nothing is pooled.

Each seat's usage counts on its own, too. In a team organization they work in
a person has counters of their own there, apart from their personal ones and
from every other team organization's, and their own tier and trial don't
apply: the helpers in ``backend.copilot.rate_limit`` run with
``team_org_id``. Anywhere else (a personal organization, none, or one they
can't work in) the limits and counters are the person's own, as they always
were. The checks, the usage display, the resets and the spend
recording all name the counters the same way: the readers and resets with the
organization they're given, the recording with the usage attribution the work
was captured under (``backend.copilot.org_cost_context``).
"""

import logging

from backend.copilot import rate_limit
from backend.copilot.config import ChatConfig
from backend.copilot.limit_tracking import (
    BlockedSurface,
    LimitReading,
    track_chat_blocked,
    track_limit_exceeded,
)
from backend.copilot.rate_limit import (
    DEFAULT_TIER,
    CoPilotUsageStatus,
    RateLimitExceeded,
    RateLimitUnavailable,
    SubscriptionTier,
)
from backend.data.entitlement import (
    get_user_tier,
    team_org_snapshot,
    team_org_snapshot_for,
)

logger = logging.getLogger(__name__)

_chat_config = ChatConfig()


async def get_global_rate_limits(
    user_id: str,
    config_daily: int,
    config_weekly: int,
    org_id: str | None = None,
) -> tuple[int, int, SubscriptionTier]:
    """``(daily, weekly, tier)`` for work by *user_id* in *org_id*, in
    microdollars, from the tier the entitlement check gives."""
    if await team_org_id_for(user_id, org_id) is None:
        return await rate_limit.get_global_rate_limits(
            user_id, config_daily, config_weekly
        )
    tier = await get_user_tier(user_id, org_id)
    return await rate_limit.rate_limits_for_tier(
        user_id, tier, config_daily, config_weekly
    )


async def check_rate_limit(
    user_id: str,
    daily_cost_limit: int,
    weekly_cost_limit: int,
    *,
    org_id: str | None = None,
    skip_daily: bool = False,
    expected_tier: SubscriptionTier | str | None = None,
) -> None:
    """``rate_limit.check_rate_limit`` for work in *org_id*. In a team
    organization a refusal reads the tier its plan gives."""
    team_org_id = await team_org_id_for(user_id, org_id)
    if team_org_id is not None and expected_tier is None:
        expected_tier = await get_user_tier(user_id, org_id)
    await rate_limit.check_rate_limit(
        user_id=user_id,
        daily_cost_limit=daily_cost_limit,
        weekly_cost_limit=weekly_cost_limit,
        skip_daily=skip_daily,
        expected_tier=expected_tier,
        team_org_id=team_org_id,
    )


async def get_usage_status(
    user_id: str,
    daily_cost_limit: int,
    weekly_cost_limit: int,
    rate_limit_reset_cost: int = 0,
    tier: SubscriptionTier = DEFAULT_TIER,
    fail_closed: bool = False,
    *,
    org_id: str | None = None,
) -> CoPilotUsageStatus:
    """``rate_limit.get_usage_status`` for work in *org_id*.

    A team organization's counters can't be reset with credits (the reset
    route refuses there), so the status offers no reset in one.
    """
    team_org_id = await team_org_id_for(user_id, org_id)
    return await rate_limit.get_usage_status(
        user_id=user_id,
        daily_cost_limit=daily_cost_limit,
        weekly_cost_limit=weekly_cost_limit,
        rate_limit_reset_cost=0 if team_org_id else rate_limit_reset_cost,
        tier=tier,
        fail_closed=fail_closed,
        team_org_id=team_org_id,
    )


async def get_remaining_usd_budget(
    user_id: str,
    daily_cost_limit: int,
    weekly_cost_limit: int,
    floor_usd: float = 0.5,
    *,
    expected_tier: SubscriptionTier | str | None = None,
    org_id: str | None = None,
) -> float:
    """``rate_limit.get_remaining_usd_budget`` for work in *org_id*."""
    return await rate_limit.get_remaining_usd_budget(
        user_id=user_id,
        daily_cost_limit=daily_cost_limit,
        weekly_cost_limit=weekly_cost_limit,
        floor_usd=floor_usd,
        expected_tier=expected_tier,
        team_org_id=await team_org_id_for(user_id, org_id),
    )


async def reset_user_usage(
    user_id: str, *, reset_weekly: bool = False, org_id: str | None = None
) -> None:
    """``rate_limit.reset_user_usage`` on the counters of *user_id*'s usage in
    *org_id* (none: their own)."""
    await rate_limit.reset_user_usage(
        user_id,
        reset_weekly=reset_weekly,
        team_org_id=await team_org_id_for(user_id, org_id),
    )


async def reset_daily_usage(
    user_id: str, daily_cost_limit: int = 0, *, org_id: str | None = None
) -> bool:
    """``rate_limit.reset_daily_usage`` on the counters of *user_id*'s usage
    in *org_id* (none: their own)."""
    return await rate_limit.reset_daily_usage(
        user_id, daily_cost_limit, team_org_id=await team_org_id_for(user_id, org_id)
    )


async def get_workspace_storage_limit_bytes(
    user_id: str, org_id: str | None = None
) -> int:
    """The workspace storage cap in bytes for *user_id* working in *org_id*."""
    if await team_org_id_for(user_id, org_id) is None:
        return await rate_limit.get_workspace_storage_limit_bytes(user_id)
    return await rate_limit.storage_limit_bytes_for_tier(
        await get_user_tier(user_id, org_id)
    )


async def build_budget_ctx(
    user_id: str | None,
    default_daily_cost_limit: int,
    default_weekly_cost_limit: int,
    org_id: str | None = None,
) -> str:
    """The inner text of a ``<budget_context>`` block, or ``""``.

    Empty with no user, with no budget left (the paywall refuses first; this
    defends against drift), or when Redis can't say (rather than a misleading
    ``$0.00`` hint; the pre-turn gate already fails closed then).
    """
    if not user_id:
        return ""
    daily_limit, weekly_limit, tier = await get_global_rate_limits(
        user_id, default_daily_cost_limit, default_weekly_cost_limit, org_id
    )
    remaining = await get_remaining_usd_budget(
        user_id=user_id,
        daily_cost_limit=daily_limit,
        weekly_cost_limit=weekly_limit,
        # 0.0 is the "no value" sentinel, mapped to "" below.
        floor_usd=0.0,
        expected_tier=tier,
        org_id=org_id,
    )
    if remaining == float("inf") or remaining <= 0.0:
        return ""
    return (
        f"Approximate remaining USD budget for this user: ${remaining:.2f}.\n"
        "Pace your tool use and reasoning depth so the response stays "
        "within this envelope."
    )


async def no_allowance_reading(
    user_id: str, tier: SubscriptionTier, org_id: str | None = None
):
    if await team_org_id_for(user_id, org_id) is not None:
        return "weekly", LimitReading(tier=tier.value, cap=0.0)
    return await rate_limit.no_allowance_reading(user_id, tier)


async def platform_spend_refusal(
    user_id: str | None, org_id: str | None = None, *, surface: BlockedSurface = "chat"
) -> str | None:
    """Why a call billed to the platform's own key may not run now, or None.

    Turn admission checks the allowance once per turn; a tool call or a dry
    run that pays a provider itself asks again right before each call. Fails
    closed when the allowance can't be read.
    """
    if not user_id:
        return None
    daily, weekly, tier = await get_global_rate_limits(
        user_id,
        _chat_config.daily_cost_limit_microdollars,
        _chat_config.weekly_cost_limit_microdollars,
        org_id,
    )
    if daily == 0 and weekly == 0:
        try:
            limit, reading = await no_allowance_reading(user_id, tier, org_id)
        except Exception:
            logger.warning("Could not read usage state for chat_blocked", exc_info=True)
            limit, reading = "weekly", LimitReading(tier=tier.value, cap=0.0)
        track_chat_blocked(
            user_id, limit=limit, outcome="refused", surface=surface, reading=reading
        )
        return "Your plan has no usage allowance for this right now."
    try:
        await check_rate_limit(
            user_id=user_id,
            daily_cost_limit=daily,
            weekly_cost_limit=weekly,
            expected_tier=tier,
            org_id=org_id,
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


async def org_plan_decides(org_id: str | None) -> bool:
    """Whether a team organization's plan, not the user's own, sets the limits."""
    return await team_org_snapshot(org_id) is not None


async def team_org_id_for(user_id: str, org_id: str | None) -> str | None:
    """*org_id* when it is a live team organization *user_id* is an active
    member of: they have counters of their own there. None for their own
    counters: a personal organization, none, or one they can't work in, so an
    organization id gives no allowance of its own unless they may work there."""
    team = await team_org_snapshot_for(user_id, org_id)
    return team.org_id if team is not None else None
