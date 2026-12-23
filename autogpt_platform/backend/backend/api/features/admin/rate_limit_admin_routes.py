"""Admin endpoints for checking and resetting user CoPilot rate limit usage.

The tier endpoints read and set a user's own plan, so they ask the entitlement
check about the user's personal organization (no organization). A team
organization's plan is managed on ``org_plan_admin_routes``. The usage
endpoints take an optional ``org_id``: a member of a team organization has
usage counters of their own there, apart from their personal ones, and
without it these read and reset the personal ones.
"""

import asyncio
import logging
from typing import Optional

from autogpt_libs.auth import get_user_id, requires_admin_user
from fastapi import APIRouter, Body, HTTPException, Security
from pydantic import BaseModel

from backend.copilot.config import ChatConfig
from backend.copilot.rate_limit import (
    SubscriptionTier,
    get_stripe_sweep_revert_warning,
    get_tier_multipliers,
    read_under_one_plan,
    set_user_tier,
)
from backend.data.entitlement import get_user_tier, works_in_org
from backend.data.entitlement_limits import (
    get_global_rate_limits,
    get_usage_status,
    reset_user_usage,
)
from backend.data.user import get_user_by_email, get_user_email_by_id, search_users

logger = logging.getLogger(__name__)

config = ChatConfig()

router = APIRouter(
    prefix="/admin",
    tags=["copilot", "admin"],
    dependencies=[Security(requires_admin_user)],
)


class UserRateLimitResponse(BaseModel):
    user_id: str
    user_email: Optional[str] = None
    daily_cost_limit_microdollars: int
    weekly_cost_limit_microdollars: int
    daily_cost_used_microdollars: int
    weekly_cost_used_microdollars: int
    tier: SubscriptionTier
    # Full per-tier multiplier map incl. admin-managed tiers like ENTERPRISE,
    # unlike the price-filtered /credits/subscription map.
    tier_multipliers: dict[str, float] = {}


class UserTierResponse(BaseModel):
    user_id: str
    tier: SubscriptionTier
    # Set by POST /rate_limit/tier when the grant will not stick: the user has
    # a Stripe customer without an active subscription, so the Stripe
    # reconciliation sweep will revert the tier to NO_TIER on its next run.
    warning: Optional[str] = None


class SetUserTierRequest(BaseModel):
    user_id: str
    tier: SubscriptionTier


async def _resolve_user_id(
    user_id: Optional[str], email: Optional[str]
) -> tuple[str, Optional[str]]:
    """Resolve a user_id and email from the provided parameters.

    Returns (user_id, email). Accepts either user_id or email; at least one
    must be provided.  When both are provided, ``email`` takes precedence.
    """
    if email:
        user = await get_user_by_email(email)
        if not user:
            raise HTTPException(
                status_code=404, detail="No user found with the provided email."
            )
        return user.id, email

    if not user_id:
        raise HTTPException(
            status_code=400,
            detail="Either user_id or email query parameter is required.",
        )

    # We have a user_id; try to look up their email for display purposes.
    # This is non-critical -- a failure should not block the response.
    try:
        resolved_email = await get_user_email_by_id(user_id)
    except Exception:
        logger.warning("Failed to resolve email for user %s", user_id, exc_info=True)
        resolved_email = None
    return user_id, resolved_email


async def _refuse_an_org_they_cant_work_in(user_id: str, org_id: str | None) -> None:
    """404 for an organization the user may not work in: usage there would be
    nobody's, so it is never shown or reset as theirs."""
    if org_id is not None and not await works_in_org(user_id, org_id):
        raise HTTPException(
            status_code=404,
            detail="That user has no usage in that organization.",
        )


@router.get(
    "/rate_limit",
    response_model=UserRateLimitResponse,
    summary="Get User Rate Limit",
)
async def get_user_rate_limit(
    user_id: Optional[str] = None,
    email: Optional[str] = None,
    org_id: Optional[str] = None,
    admin_user_id: str = Security(get_user_id),
) -> UserRateLimitResponse:
    """Get a user's current usage and effective rate limits. Admin-only.

    Accepts either ``user_id`` or ``email`` as a query parameter.
    When ``email`` is provided the user is looked up by email first.
    With ``org_id``, the usage and limits are the user's in that
    organization, which must be one they may work in (404 otherwise).
    """
    resolved_id, resolved_email = await _resolve_user_id(user_id, email)
    await _refuse_an_org_they_cant_work_in(resolved_id, org_id)

    logger.info(
        "Admin %s checking rate limit for user %s in org %s",
        admin_user_id,
        resolved_id,
        org_id,
    )

    return await _read_rate_limit(resolved_id, resolved_email, org_id)


@router.post(
    "/rate_limit/reset",
    response_model=UserRateLimitResponse,
    summary="Reset User Rate Limit Usage",
)
async def reset_user_rate_limit(
    user_id: str = Body(embed=True),
    reset_weekly: bool = Body(False, embed=True),
    org_id: Optional[str] = Body(None, embed=True),
    admin_user_id: str = Security(get_user_id),
) -> UserRateLimitResponse:
    """Reset a user's daily usage counter (and optionally weekly). Admin-only.

    With ``org_id``, the counters reset are the user's in that organization,
    which must be one they may work in (404 otherwise).
    """
    await _refuse_an_org_they_cant_work_in(user_id, org_id)
    logger.info(
        "Admin %s resetting rate limit for user %s in org %s (reset_weekly=%s)",
        admin_user_id,
        user_id,
        org_id,
        reset_weekly,
    )

    _, resolved_email = await _resolve_user_id(user_id, None)

    try:
        before = await _read_rate_limit(user_id, resolved_email, org_id)
        await reset_user_usage(user_id, reset_weekly=reset_weekly, org_id=org_id)
    except Exception as e:
        logger.exception("Failed to reset user usage")
        raise HTTPException(status_code=500, detail="Failed to reset usage") from e

    # The counters are cleared, so a failed read past here isn't a failed
    # reset: what the reset left of the reading before it stands in.
    try:
        return await _read_rate_limit(user_id, resolved_email, org_id)
    except Exception:
        logger.exception(f"Could not read usage after resetting it for {user_id[:8]}")
        cleared = {"daily_cost_used_microdollars": 0}
        if reset_weekly:
            cleared["weekly_cost_used_microdollars"] = 0
        return before.model_copy(update=cleared)


async def _read_rate_limit(
    user_id: str, user_email: str | None, org_id: str | None
) -> UserRateLimitResponse:
    async def read() -> UserRateLimitResponse:
        daily_limit, weekly_limit, tier = await get_global_rate_limits(
            user_id,
            config.daily_cost_limit_microdollars,
            config.weekly_cost_limit_microdollars,
            org_id,
        )
        usage = await get_usage_status(
            user_id, daily_limit, weekly_limit, tier=tier, org_id=org_id
        )
        return UserRateLimitResponse(
            user_id=user_id,
            user_email=user_email,
            daily_cost_limit_microdollars=daily_limit,
            weekly_cost_limit_microdollars=weekly_limit,
            daily_cost_used_microdollars=usage.daily.used,
            weekly_cost_used_microdollars=usage.weekly.used,
            tier=tier,
            tier_multipliers=await get_tier_multipliers(),
        )

    return await read_under_one_plan(read)


@router.get(
    "/rate_limit/tier",
    response_model=UserTierResponse,
    summary="Get User Rate Limit Tier",
)
async def get_user_rate_limit_tier(
    user_id: str,
    admin_user_id: str = Security(get_user_id),
) -> UserTierResponse:
    """Get a user's current rate-limit tier. Admin-only.

    Returns 404 if the user does not exist in the database.
    """
    logger.info("Admin %s checking tier for user %s", admin_user_id, user_id)

    resolved_email = await get_user_email_by_id(user_id)
    if resolved_email is None:
        raise HTTPException(status_code=404, detail=f"User {user_id} not found")

    tier = await get_user_tier(user_id)
    return UserTierResponse(user_id=user_id, tier=tier)


@router.post(
    "/rate_limit/tier",
    response_model=UserTierResponse,
    summary="Set User Rate Limit Tier",
)
async def set_user_rate_limit_tier(
    request: SetUserTierRequest,
    admin_user_id: str = Security(get_user_id),
) -> UserTierResponse:
    """Set a user's rate-limit tier. Admin-only.

    Returns 404 if the user does not exist in the database.
    """
    try:
        resolved_email = await get_user_email_by_id(request.user_id)
    except Exception:
        logger.warning(
            "Failed to resolve email for user %s",
            request.user_id,
            exc_info=True,
        )
        resolved_email = None

    if resolved_email is None:
        raise HTTPException(status_code=404, detail=f"User {request.user_id} not found")

    old_tier = await get_user_tier(request.user_id)
    logger.info(
        "Admin %s changing tier for user %s (%s): %s -> %s",
        admin_user_id,
        request.user_id,
        resolved_email,
        old_tier.value,
        request.tier.value,
    )
    try:
        await set_user_tier(request.user_id, request.tier)
    except Exception as e:
        logger.exception("Failed to set user tier")
        raise HTTPException(status_code=500, detail="Failed to set tier") from e

    warning = await _sweep_revert_warning(request.user_id, request.tier)
    return UserTierResponse(user_id=request.user_id, tier=request.tier, warning=warning)


async def _sweep_revert_warning(user_id: str, tier: SubscriptionTier) -> Optional[str]:
    """Best-effort: the tier is already written, so a Stripe or DB hiccup here
    must not turn the response into a 500 or hold the admin for long."""
    try:
        return await asyncio.wait_for(
            get_stripe_sweep_revert_warning(user_id, tier), timeout=5.0
        )
    except Exception:
        logger.warning(
            "Could not check whether the Stripe sweep will revert the tier grant"
            " for user %s",
            user_id,
            exc_info=True,
        )
        return None


class UserSearchResult(BaseModel):
    user_id: str
    user_email: Optional[str] = None


@router.get(
    "/rate_limit/search_users",
    response_model=list[UserSearchResult],
    summary="Search Users by Name or Email",
)
async def admin_search_users(
    query: str,
    limit: int = 20,
    admin_user_id: str = Security(get_user_id),
) -> list[UserSearchResult]:
    """Search users by partial email or name. Admin-only.

    Queries the User table directly — returns results even for users
    without credit transaction history.
    """
    if len(query.strip()) < 3:
        raise HTTPException(
            status_code=400,
            detail="Search query must be at least 3 characters.",
        )
    logger.info("Admin %s searching users with query=%r", admin_user_id, query)
    results = await search_users(query, limit=max(1, min(limit, 50)))
    return [UserSearchResult(user_id=uid, user_email=email) for uid, email in results]
