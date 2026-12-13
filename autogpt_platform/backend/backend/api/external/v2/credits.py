"""
V2 External API - Credits Endpoints

Provides read-only access to credit balance, transaction history,
subscription status, invoices, and execution cost summary.
"""

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

import stripe
from fastapi import APIRouter, Depends, HTTPException, Query, Response, Security
from prisma.enums import APIKeyPermission, SubscriptionTier
from starlette.concurrency import run_in_threadpool

from backend.copilot.rate_limit import get_tier_multipliers
from backend.data.credit import (
    PendingChangeUnknown,
    get_active_subscription_period_end,
    get_credit_model,
    get_pending_subscription_change,
    get_proration_credit_cents,
    get_subscription_price_id,
    get_user_billing_cycle,
)
from backend.data.execution_cost_summary import get_user_cost_summary
from backend.data.spend_view import live_spend_view
from backend.data.user import get_user_by_id
from backend.util.cache import cached

from .models import (
    AutomationCostSummary,
    CreditBalance,
    CreditTransaction,
    InvoiceItem,
    SubscriptionStatus,
    TransactionType,
)
from .pagination import Page, PageRequest, page_request, single_page_request
from .rate_limit import enforce, subscription_limiter
from .tenancy import TenantContext, require_billing_permission, require_permission

logger = logging.getLogger(__name__)

credits_router = APIRouter(tags=["credits"])


# ============================================================================
# Endpoints
# ============================================================================


@credits_router.get(
    path="",
    summary="Get credit balance",
    operation_id="getCreditBalance",
)
async def get_balance(
    auth: TenantContext = Security(
        require_billing_permission(APIKeyPermission.READ_CREDITS)
    ),
) -> CreditBalance:
    """Get the current credit balance for the authenticated user."""
    user_credit_model = await get_credit_model(auth.user_id, auth.organization_id)
    balance = await user_credit_model.get_credits(auth.user_id)

    return CreditBalance(balance_cents=balance)


@credits_router.get(
    path="/transactions",
    summary="Get credit transaction history",
    operation_id="listCreditTransactions",
)
async def get_transactions(
    transaction_type: Optional[TransactionType] = Query(
        default=None, description="Filter by transaction type"
    ),
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(
        require_billing_permission(APIKeyPermission.READ_CREDITS)
    ),
) -> Page[CreditTransaction]:
    """Get credit transaction history for the authenticated user.

    `total_count` is `null`: the history groups the raw rows (every node charge
    of one run collapses into one item), so a row count would not match what
    paging through this endpoint yields.
    """
    user_credit_model = await get_credit_model(auth.user_id, auth.organization_id)

    # The history's own cursor, as the internal route pages: a time ceiling
    # alone skipped the groups that tied on time at a page boundary. A team
    # organization's charges are read through what the caller's role shows
    # them: a billing manager gets their money, not what they were for.
    async with live_spend_view(
        auth.user_id, auth.organization_id, bounded_wait=True
    ) as view:
        if view is None:
            raise HTTPException(
                status_code=403, detail="Organization access is inactive"
            )
        history = await user_credit_model.get_transaction_history(
            user_id=auth.user_id,
            transaction_count_limit=page.limit,
            transaction_type=transaction_type,
            cursor=page.token,
            viewer_organization_id=auth.organization_id,
            spend_view=view,
        )

    return page.keyset(
        [CreditTransaction.from_internal(t) for t in history.transactions],
        next_token=history.next_cursor,
    )


@credits_router.get(
    path="/subscription",
    summary="Get subscription status",
    operation_id="getSubscriptionStatus",
)
async def get_subscription_status(
    response: Response,
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_CREDITS)),
) -> SubscriptionStatus:
    """Get the current subscription tier, pricing, and pending changes.

    **Rate limit:** 60 requests per minute per user.
    """
    await enforce(subscription_limiter, auth.user_id, response)

    user = await get_user_by_id(auth.user_id)
    tier = user.subscription_tier or SubscriptionTier.NO_TIER

    priceable_tiers = [
        SubscriptionTier.BASIC,
        SubscriptionTier.PRO,
        SubscriptionTier.MAX,
        SubscriptionTier.BUSINESS,
    ]
    monthly_price_ids, yearly_price_ids = await asyncio.gather(
        asyncio.gather(
            *[get_subscription_price_id(t, "monthly") for t in priceable_tiers]
        ),
        asyncio.gather(
            *[get_subscription_price_id(t, "yearly") for t in priceable_tiers]
        ),
    )

    monthly_costs, yearly_costs = await asyncio.gather(
        asyncio.gather(*[_get_stripe_price_amount(pid) for pid in monthly_price_ids]),
        asyncio.gather(*[_get_stripe_price_amount(pid) for pid in yearly_price_ids]),
    )

    tier_costs: dict[str, int] = {}
    tier_costs_yearly: dict[str, int] = {}
    for t, m_pid, y_pid, m_cost, y_cost in zip(
        priceable_tiers,
        monthly_price_ids,
        yearly_price_ids,
        monthly_costs,
        yearly_costs,
    ):
        if m_pid or y_pid:
            tier_costs[t.value] = (m_cost or 0) if m_pid else 0
        if y_pid:
            tier_costs_yearly[t.value] = y_cost or 0

    multipliers = await get_tier_multipliers()
    tier_multipliers: dict[str, float] = {
        t.value: multipliers.get(t.value, 1.0)
        for t in priceable_tiers
        if t.value in tier_costs
    }

    user_cycle = await get_user_billing_cycle(auth.user_id) or "monthly"
    if user_cycle == "yearly":
        current_monthly_cost = tier_costs_yearly.get(tier.value, 0)
    else:
        current_monthly_cost = tier_costs.get(tier.value, 0)

    proration_credit, current_period_end = await asyncio.gather(
        get_proration_credit_cents(auth.user_id, current_monthly_cost),
        get_active_subscription_period_end(auth.user_id),
    )

    try:
        pending = await get_pending_subscription_change(auth.user_id)
    except (stripe.StripeError, PendingChangeUnknown):
        logger.exception(
            "get_subscription_status: failed to resolve pending change for user %s",
            auth.user_id,
        )
        pending = None

    result = SubscriptionStatus(
        tier=tier.value,
        monthly_cost_cents=current_monthly_cost,
        tier_costs_cents=tier_costs,
        tier_costs_yearly_cents=tier_costs_yearly,
        billing_cycle=user_cycle,
        tier_multipliers=tier_multipliers,
        proration_credit_cents=proration_credit,
        has_active_stripe_subscription=current_period_end is not None,
        # Stripe reports the period end as a unix timestamp; every other v2
        # timestamp is an ISO datetime, so it is converted at the boundary.
        current_period_end=(
            datetime.fromtimestamp(current_period_end, tz=timezone.utc)
            if current_period_end is not None
            else None
        ),
    )
    if pending is not None:
        pending_tier_enum, pending_effective_at, pending_cycle = pending
        if pending_tier_enum in (
            SubscriptionTier.NO_TIER,
            SubscriptionTier.BASIC,
            SubscriptionTier.PRO,
            SubscriptionTier.MAX,
            SubscriptionTier.BUSINESS,
        ):
            result.pending_tier = pending_tier_enum.value
            result.pending_tier_effective_at = pending_effective_at
            result.pending_billing_cycle = pending_cycle

    return result


@credits_router.get(
    path="/invoices",
    summary="List Stripe invoices",
    operation_id="listCreditInvoices",
)
async def list_invoices(
    page: PageRequest = Depends(single_page_request),
    auth: TenantContext = Security(
        require_billing_permission(APIKeyPermission.READ_CREDITS)
    ),
) -> Page[InvoiceItem]:
    """Recent Stripe invoices for the current user.

    Stripe returns at most `limit` invoices and offers neither a cursor nor a
    total here, so `next_cursor` and `total_count` are always `null`; raise
    `limit` to see further back.
    """
    user_credit_model = await get_credit_model(auth.user_id, auth.organization_id)
    invoices = await user_credit_model.list_invoices(auth.user_id, limit=page.limit)

    return page.uncounted([InvoiceItem.from_internal(inv) for inv in invoices])


@credits_router.get(
    path="/cost-summary",
    summary="Get execution cost summary",
    operation_id="getAutomationCostSummary",
)
async def get_cost_summary(
    since: Optional[datetime] = Query(
        default=None,
        description="Window start (UTC). Defaults to start of current calendar month.",
    ),
    until: Optional[datetime] = Query(
        default=None,
        description="Window end (UTC). Defaults to now.",
    ),
    top_runs_limit: int = Query(
        10,
        ge=1,
        le=50,
        description="Maximum number of top-cost runs to return.",
    ),
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_CREDITS)),
) -> AutomationCostSummary:
    """Aggregated cost breakdown for the user's graph executions."""
    # A time without an offset is UTC, as documented; comparing it with one
    # that has an offset would otherwise fail.
    since = since.replace(tzinfo=timezone.utc) if since and not since.tzinfo else since
    until = until.replace(tzinfo=timezone.utc) if until and not until.tzinfo else until
    if since is not None and until is not None and since > until:
        raise HTTPException(
            status_code=422,
            detail="`since` must be earlier than or equal to `until`.",
        )
    summary = await get_user_cost_summary(
        user_id=auth.user_id,
        since=since,
        until=until,
        top_runs_limit=top_runs_limit,
        organization_id=auth.organization_id,
    )
    return AutomationCostSummary.from_internal(summary)


# ============================================================================
# Helpers
# ============================================================================


@cached(ttl_seconds=300, maxsize=32, cache_none=False)
async def _get_stripe_price_amount(price_id: str | None) -> int | None:
    """Return the unit_amount (cents) for a Stripe Price ID, cached 5 minutes.

    ``None`` on a Stripe error, so ``cache_none=False`` keeps it out of the cache.
    """
    if not price_id:
        return 0
    try:
        price = await run_in_threadpool(stripe.Price.retrieve, price_id)
        return price.unit_amount or 0
    except stripe.StripeError:
        logger.warning(
            "Failed to retrieve Stripe price %s — returning None (not cached)",
            price_id,
        )
        return None
