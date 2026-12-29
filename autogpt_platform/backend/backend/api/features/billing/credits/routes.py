from datetime import datetime
from typing import Annotated

from autogpt_libs.auth import get_request_context, get_user_id, requires_user
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction
from fastapi import APIRouter, Header, HTTPException, Query, Response, Security

from backend.api.features.billing.client_country import ClientCountry
from backend.api.live_auth import (
    requires_live_org_permission as requires_org_permission,
)
from backend.api.live_auth import requires_live_spend_view
from backend.api.model import RequestTopUp
from backend.api.utils.address_text import AddressText
from backend.data.account_deletion import refuse_closed_account
from backend.data.checkout_audience import schedule_checkout_opened
from backend.data.credit import (
    MAX_TOP_UP_AMOUNT,
    AutoTopUpConfig,
    CardDeclinedError,
    InvoiceListItem,
    RefundRequest,
    TransactionHistory,
    get_auto_top_up,
    get_credit_model,
    set_auto_top_up,
)
from backend.data.credit_history.charge_filter import ChargeFilter
from backend.data.spend_view import SpendView
from backend.util.product_analytics import track_checkout_started
from backend.util.text_limits import MAX_ID_LENGTH

# All nine routes carry tags=["credits"] and only Security(requires_user), so
# both live at the mount and the router rather than on each route.
router = APIRouter(dependencies=[Security(requires_user)])


# MANAGE_BILLING excludes org admins by design; personal-org membership rows
# are always isOwner=True, so this gate is a no-op for personal orgs.
#
# The frontend sends the active organization as X-Org-Id on every request, so
# in a team organization these routes serve its owner and billing managers and
# answer a plain member with 403 (SECRT-2449). The billing UI expects that: a
# plain member's nav Wallet (GET /credits) and settings billing page say the
# owner and billing managers manage the organization's credits, instead of
# showing its balance. The history is every member's, read through what their
# role shows them (get_credit_history).
BillingManagerContext = Annotated[
    RequestContext,
    requires_org_permission(OrgAction.MANAGE_BILLING),
]

# A team organization's wallet has no checkout of its own: AutoGPT adds
# its credits, so the Stripe steps that buy, refund and settle them refuse.
TEAM_ORG_TOP_UP_REFUSED = (
    "A team organization's credits are added by AutoGPT for now, so they "
    "can't be bought here."
)
TEAM_ORG_REFUND_REFUSED = (
    "A team organization's credits are added by AutoGPT for now, so contact "
    "AutoGPT about a refund."
)
TEAM_ORG_CHECKOUT_REFUSED = (
    "A team organization's credits are added by AutoGPT for now, so there's "
    "no checkout to finish here."
)


@router.get(
    path="/credits",
    summary="Get user credits",
)
async def get_user_credits(
    user_id: Annotated[str, Security(get_user_id)],
    ctx: BillingManagerContext,
) -> dict[str, int]:
    credit_model = await get_credit_model(user_id, ctx.org_id)
    return {"credits": await credit_model.get_credits(user_id)}


@router.post(
    path="/credits",
    summary="Request credit top up",
)
async def request_top_up(
    request: RequestTopUp,
    user_id: Annotated[str, Security(get_user_id)],
    ctx: BillingManagerContext,
    x_datafast_visitor_id: Annotated[
        str | None, Header(include_in_schema=False)
    ] = None,
    x_datafast_session_id: Annotated[
        str | None, Header(include_in_schema=False)
    ] = None,
    country: ClientCountry = None,
):
    credit_model = await get_credit_model(user_id, ctx.org_id)
    try:
        checkout_url = await credit_model.top_up_intent(
            user_id,
            request.credit_amount,
            datafast_visitor_id=x_datafast_visitor_id,
            datafast_session_id=x_datafast_session_id,
        )
    except NotImplementedError as e:
        raise HTTPException(status_code=409, detail=TEAM_ORG_TOP_UP_REFUSED) from e
    if checkout_url:
        await track_checkout_started(
            user_id=user_id, checkout_kind="top_up", surface=request.surface
        )
        schedule_checkout_opened(user_id, ip_country=country)
    return {"checkout_url": checkout_url}


@router.post(
    path="/credits/{transaction_key}/refund",
    summary="Refund credit transaction",
)
async def refund_top_up(
    user_id: Annotated[str, Security(get_user_id)],
    ctx: BillingManagerContext,
    transaction_key: str,
    metadata: dict[str, str],
) -> int:
    credit_model = await get_credit_model(user_id, ctx.org_id)
    try:
        return await credit_model.top_up_refund(user_id, transaction_key, metadata)
    except NotImplementedError as e:
        raise HTTPException(status_code=409, detail=TEAM_ORG_REFUND_REFUSED) from e


@router.patch(
    path="/credits",
    summary="Fulfill checkout session",
)
async def fulfill_checkout(
    user_id: Annotated[str, Security(get_user_id)],
    ctx: BillingManagerContext,
):
    credit_model = await get_credit_model(user_id, ctx.org_id)
    try:
        await credit_model.fulfill_checkout(user_id=user_id)
    except NotImplementedError as e:
        raise HTTPException(status_code=409, detail=TEAM_ORG_CHECKOUT_REFUSED) from e
    return Response(status_code=200)


@router.post(
    path="/credits/auto-top-up",
    summary="Configure auto top up",
)
async def configure_user_auto_top_up(
    request: AutoTopUpConfig,
    user_id: Annotated[str, Security(get_user_id)],
    ctx: BillingManagerContext,
) -> str:
    """Configure auto top-up settings and perform an immediate top-up if needed.

    Raises HTTPException(422) if the request parameters are invalid or if
    the credit top-up fails.
    """
    if request.threshold < 0:
        raise HTTPException(status_code=422, detail="Threshold must be greater than 0")
    if request.amount < 500 and request.amount != 0:
        raise HTTPException(
            status_code=422, detail="Amount must be greater than or equal to 500"
        )
    if request.amount != 0 and request.amount < request.threshold:
        raise HTTPException(
            status_code=422, detail="Amount must be greater than or equal to threshold"
        )
    if max(request.amount, request.threshold) > MAX_TOP_UP_AMOUNT:
        raise HTTPException(
            status_code=422,
            detail=f"Amount and threshold must be at most ${MAX_TOP_UP_AMOUNT // 100:,}",
        )

    # Past the auth cache, before a charge: closing switched auto top-up off.
    await refuse_closed_account(user_id)
    credit_model = await get_credit_model(user_id, ctx.org_id)
    current_balance = await credit_model.get_credits(user_id)

    try:
        # An amount of 0 turns auto top-up off: nothing to charge or check.
        if request.amount and current_balance < request.threshold:
            await credit_model.top_up_credits(user_id, request.amount)
        elif request.amount:
            await credit_model.top_up_credits(user_id, 0)
    except NotImplementedError as e:
        raise HTTPException(
            status_code=501, detail="Auto top-up is not available in this context"
        ) from e
    except CardDeclinedError as e:
        # The card's answer, not a fault on our side: 402 with Stripe's reason,
        # as the subscription upgrade route does. Nothing was charged or saved,
        # and _top_up_credits has already logged each declined card.
        if e.needs_authentication:
            raise HTTPException(
                status_code=402,
                detail=(
                    f"{e} Your bank wants to approve each charge, which automatic"
                    " top-ups can't do. Your auto top-up settings were not saved;"
                    " please add a different card or contact support."
                ),
            ) from e
        raise HTTPException(
            status_code=402,
            detail=(
                f"{e} Your auto top-up settings were not saved; please update"
                " your payment method and try again."
            ),
        ) from e
    except ValueError as e:
        known_messages = (
            "must not be negative",
            "already exists for user",
            "No payment method found",
        )
        if any(msg in str(e) for msg in known_messages):
            raise HTTPException(status_code=422, detail=str(e))
        raise

    try:
        await set_auto_top_up(
            user_id, AutoTopUpConfig(threshold=request.threshold, amount=request.amount)
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    try:
        # Read again after the write: either it sees a close that came while
        # this ran and switches auto top-up off, or the close came after the
        # write and closing's sweep switches it off.
        await refuse_closed_account(user_id)
    except HTTPException:
        await set_auto_top_up(user_id, AutoTopUpConfig(threshold=0, amount=0))
        raise
    return "Auto top-up settings updated"


@router.get(
    path="/credits/auto-top-up",
    summary="Get auto top up",
)
async def get_user_auto_top_up(
    user_id: Annotated[str, Security(get_user_id)],
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> AutoTopUpConfig:
    return await get_auto_top_up(user_id)


@router.get(
    path="/credits/transactions",
    summary="Get credit history",
)
async def get_credit_history(
    user_id: Annotated[str, Security(get_user_id)],
    view: Annotated[SpendView, requires_live_spend_view()],
    transaction_time: datetime | None = None,
    transaction_type: str | None = None,
    transaction_count_limit: int = 100,
    cursor: str | None = None,
    from_time: Annotated[
        datetime | None,
        Query(
            alias="from",
            description="Only charges whose latest entry is from then on",
        ),
    ] = None,
    team_id: Annotated[
        AddressText | None,
        Query(
            max_length=MAX_ID_LENGTH, description="Only charges for work in this team"
        ),
    ] = None,
    in_no_team: Annotated[
        bool,
        Query(description="Only charges for the organization's own work, in no team"),
    ] = False,
    initiated_by_user_id: Annotated[
        AddressText | None,
        Query(
            max_length=MAX_ID_LENGTH, description="Only charges for this person's work"
        ),
    ] = None,
) -> TransactionHistory:
    """The active wallet's history. In a team organization every member reads
    it, each seeing the charges their role covers, unlike its balance; a
    personal wallet's history is its owner's.

    A team or person leaves the charges that aren't theirs out, and credits
    added, of those the caller's role covers: one whose charges the caller
    can't see gives an empty list, as one that doesn't exist does. Only a team
    organization's charges have either."""
    if transaction_count_limit < 1 or transaction_count_limit > 1000:
        raise ValueError("Transaction count limit must be between 1 and 1000")
    if team_id is not None and in_no_team:
        raise HTTPException(422, detail="Ask for one team or for none, not both")

    credit_model = await get_credit_model(user_id, view.organization_id)
    return await credit_model.get_transaction_history(
        user_id=user_id,
        transaction_time_ceiling=transaction_time,
        transaction_count_limit=transaction_count_limit,
        transaction_type=transaction_type,
        cursor=cursor,
        viewer_organization_id=view.organization_id,
        spend_view=view,
        charges=ChargeFilter(
            team_id=team_id,
            in_no_team=in_no_team,
            person_id=initiated_by_user_id,
            since=from_time,
        ),
    )


@router.get(
    path="/credits/refunds",
    summary="Get refund requests",
)
async def get_refund_requests(
    user_id: Annotated[str, Security(get_user_id)],
    ctx: BillingManagerContext,
) -> list[RefundRequest]:
    credit_model = await get_credit_model(user_id, ctx.org_id)
    return await credit_model.get_refund_requests(user_id)


@router.get(
    path="/credits/invoices",
    summary="List Stripe invoices",
)
async def list_invoices(
    user_id: Annotated[str, Security(get_user_id)],
    ctx: BillingManagerContext,
    limit: int = Query(24, ge=1, le=100),
) -> list[InvoiceListItem]:
    """Recent Stripe invoices for the caller's active org, for billing managers.

    The invoices belong to the org the request resolves to (the caller's
    personal org when no ``X-Org-Id`` is supplied), so this is restricted to
    org roles holding ``MANAGE_BILLING``.

    Each item includes ``hosted_invoice_url`` (Stripe-hosted view) and
    ``invoice_pdf_url`` (direct PDF download). Returns an empty list when
    the credit system is disabled or the org has no Stripe customer yet.
    """
    credit_model = await get_credit_model(user_id, ctx.org_id)
    return await credit_model.list_invoices(user_id, limit=limit)
