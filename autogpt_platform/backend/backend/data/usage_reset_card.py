"""Paying for a usage reset by card: Stripe Checkout, granted once.

The purchase is stored as *pending* when its Checkout session is opened and
grants nothing. It becomes the window's next reset exactly once, when Stripe
says the session is paid: its webhook, or the buyer returning from Checkout,
whichever comes first, through one conditional update that only a pending row
passes. See ``usage_reset`` for what a reset is.
"""

import logging
from typing import Literal

import stripe
from prisma.enums import SubscriptionTier
from prisma.errors import UniqueViolationError
from prisma.models import UsageReset
from prisma.types import UsageResetWhereInput
from pydantic import BaseModel

from backend.data.account_deletion import refuse_closed_account
from backend.data.credit import get_user_credit_model
from backend.data.pro_activation import get_usage_activation_state
from backend.data.stripe_client import stripe_call
from backend.data.stripe_invoice_payments import stripe_id
from backend.data.subscription_checkout import expire_if_account_closed
from backend.data.usage_reset import (
    PaidWith,
    ResetPurchase,
    announce_reset,
    find_reset_purchase,
)
from backend.data.user import get_user_by_id
from backend.util import posthog_client
from backend.util.posthog_events import PostHogEvent
from backend.util.settings import Settings
from backend.util.usage_windows import CHECKOUT_LIFETIME_SECONDS, clock_from_state

logger = logging.getLogger(__name__)
settings = Settings()

RETURN_PATH = "/settings/billing"

_GRANT_ATTEMPTS = 5
# How many of the buyer's latest unpaid purchases are looked at for a
# checkout that is still open.
_OTHER_CHECKOUTS_CHECKED = 3


# Why a session did not grant a reset. A known payment can be closed for
# a refund after a plan change or remain pending until its clock is readable.
Ungranted = Literal[
    "unknown_session", "not_paid", "refund_due", "clock_unavailable", "payment_reversed"
]


class CardGrant(BaseModel):
    purchase: ResetPurchase
    # True for the one call that granted it; False when it already was.
    granted_now: bool


class CheckoutUnsettled(Exception):
    """The purchase's Checkout session is neither open, expired nor paid in
    full: a payment may be in flight. Nothing is opened in its place."""


class CheckoutRefundDue(Exception):
    """Stripe was paid and the purchase is closed for a refund."""


class CheckoutPaymentReversed(Exception):
    """Stripe reversed the payment for this purchase."""


class CardResetsBlocked(Exception):
    """A successful card-paid reset had its payment reversed."""


class CardCheckout(BaseModel):
    purchase: ResetPurchase
    # Where the buyer pays; None when the purchase is already granted.
    url: str | None


async def start_card_reset(
    user_id: str,
    purchase_key: str,
    *,
    tier: SubscriptionTier,
    price_credits: int,
    now: int,
) -> CardCheckout:
    """Open (or reopen) the Checkout session that pays for the reset by card.

    Nothing is granted here. A key whose earlier session is still open gets
    that session back; one that was paid meanwhile is granted now; one that
    expired gets a new session on the same purchase. A purchase's session is
    only ever replaced once Stripe says it expired (so it can't be paid any
    more): a session a customer could still pay never loses its purchase.

    Raises ``CheckoutUnsettled`` when the earlier session is in none of those
    states.
    """
    if price_credits <= 0:
        raise ValueError("A usage reset needs a price")
    pending = await find_reset_purchase(user_id, purchase_key)
    if pending is not None:
        # Granted (by credits, too), open or paid: nothing new is opened.
        resumed = await _resume_checkout(pending, now, price_credits)
        if resumed is not None:
            return resumed
    else:
        await _require_card_resets_allowed(user_id)
        # Another tab's checkout for the same reset is this one's too: two
        # open checkouts would be two payments for one reset.
        shared = await _open_checkout_elsewhere(user_id, tier, price_credits)
        if shared is not None:
            return shared
    if pending is not None:
        await _require_card_resets_allowed(user_id)
    session = await _create_checkout(user_id, purchase_key, tier, price_credits, now)
    if not session.url:
        raise ValueError("Stripe did not return a checkout session URL")
    if pending is None:
        return await _store_pending(user_id, purchase_key, tier, price_credits, session)
    # The row moves to the new session only if it is still pending on the
    # expired one this request saw: of two requests replacing it at once, one
    # wins and the other is handed the winner's session, so the one session
    # the purchase points at is the only one a customer is ever shown.
    moved = await UsageReset.prisma().update_many(
        where={
            "id": pending.id,
            "status": "pending",
            "stripeCheckoutSessionId": pending.checkout_session_id,
        },
        data={
            "stripeCheckoutSessionId": session.id,
            "priceCredits": price_credits,
            "tier": tier,
        },
    )
    current = await find_reset_purchase(user_id, purchase_key)
    if current is None:
        raise CheckoutUnsettled("The purchase is gone")
    if moved:
        return CardCheckout(purchase=current, url=session.url)
    resumed = await _resume_checkout(current, now, price_credits)
    if resumed is None:
        raise CheckoutUnsettled("The purchase's session changed meanwhile")
    return resumed


async def card_reset_outcome(
    session_id: str, now: int, *, user_id: str | None = None
) -> tuple[CardGrant | None, Ungranted | None]:
    """Grant a paid Checkout session once, or return why it cannot be granted.

    Stripe's webhook and the returning buyer both use this operation. With
    ``user_id``, only that buyer's session counts.
    """
    row = await UsageReset.prisma().find_first(
        where={"stripeCheckoutSessionId": session_id}
    )
    if row is None or (user_id is not None and row.userId != user_id):
        return None, "unknown_session"
    if row.status in ("reversed", "reversed_cleared"):
        return None, "payment_reversed"
    if row.status == "granted" and row.userId is None:
        return None, "unknown_session"
    if row.status == "granted":
        return CardGrant(purchase=ResetPurchase.from_db(row), granted_now=False), None
    if row.status == "refund_due":
        return None, "refund_due"
    session = await stripe_call(stripe.checkout.Session.retrieve_async, session_id)
    if not _pays_for(session, row):
        return None, "not_paid"
    # Paid: from here the payment is known by its intent, granted or not, so
    # a refund or dispute of it is recognised as a reset's (no credits).
    await UsageReset.prisma().update_many(
        where={"id": row.id, "status": "pending"},
        data={
            "stripePaymentIntentId": stripe_id(session.get("payment_intent")) or None
        },
    )
    if row.userId is None:
        await _mark_refund_due(row, session)
        return None, "refund_due"
    state = await get_usage_activation_state(row.userId)
    if state.tier.value != SubscriptionTier(
        row.tier
    ).value or await card_resets_blocked(row.userId):
        await _mark_refund_due(row, session)
        sequence = None
    else:
        clock = clock_from_state(state, now)
        if clock is None or clock.windows.held:
            logger.warning(
                "A paid usage reset is pending until its billing clock is confirmed"
            )
            return None, "clock_unavailable"
        windows = clock.windows
        sequence = await _grant_paid(
            row, session, windows.week_start, windows.week_end, now
        )
        if sequence is not None:
            await announce_reset(row.userId, windows.week_start, sequence)
    if sequence is not None:
        logger.info("A usage reset paid by card was granted")
        # Counted here, by the one call that granted it, whichever path
        # that was: the webhook, the buyer's return, or a retried purchase.
        posthog_client.capture(
            row.userId,
            PostHogEvent.USAGE_RESET_PURCHASED,
            {
                "tier": SubscriptionTier(row.tier).value,
                "price_credits": row.priceCredits,
                "paid_with": "card",
            },
        )
    current = await UsageReset.prisma().find_unique_or_raise(where={"id": row.id})
    if current.status == "refund_due":
        return None, "refund_due"
    if current.status in ("reversed", "reversed_cleared"):
        return None, "payment_reversed"
    if current.userId is None:
        return None, "unknown_session"
    if current.status != "granted":
        return None, "not_paid"
    purchase = ResetPurchase.from_db(current)
    return CardGrant(purchase=purchase, granted_now=sequence is not None), None


async def _mark_refund_due(row: UsageReset, session: stripe.checkout.Session) -> None:
    """Close a paid purchase that can't be granted, for good: no later
    webhook, return or retry can grant it, even once the plan matches again
    (Stripe still calls a refunded session paid). Its payment intent is
    kept, so the refund's own webhook knows the payment bought no credits."""
    closed = await UsageReset.prisma().update_many(
        where={"id": row.id, "status": "pending"},
        data={
            "status": "refund_due",
            "stripePaymentIntentId": stripe_id(session.get("payment_intent")) or None,
        },
    )
    if closed:
        # ERROR reaches Sentry: someone has to refund this payment.
        logger.error(
            "A paid usage reset was not granted and needs a refund: "
            "its plan changed, card resets are blocked, or the account was erased"
        )


async def _grant_paid(
    row: UsageReset,
    session: stripe.checkout.Session,
    week_start: int,
    week_end: int,
    now: int,
) -> int | None:
    """Turn the paid pending row into the window's next reset. Return the
    assigned sequence when this call wins.

    One conditional update: of any number of deliveries, only the first finds
    the row pending. It is paid for, so it is always granted: if another
    purchase takes the number first, it takes the next one.
    """
    for _ in range(_GRANT_ATTEMPTS):
        last = await UsageReset.prisma().find_first(
            where={
                "userId": row.userId,
                "status": {"in": ["granted", "reversed", "reversed_cleared"]},
                "weekStart": week_start,
                "sequence": {"not": None},
            },
            order={"sequence": "desc"},
        )
        sequence = (last.sequence or 0) + 1 if last is not None else 1
        try:
            updated = await UsageReset.prisma().update_many(
                where={"id": row.id, "status": "pending"},
                data={
                    "status": "granted",
                    "weekStart": week_start,
                    "weekEnd": week_end,
                    "sequence": sequence,
                    "grantedAt": now,
                    "stripePaymentIntentId": stripe_id(session.get("payment_intent"))
                    or None,
                },
            )
            return sequence if updated else None
        except UniqueViolationError:
            continue
    raise RuntimeError("Could not number a paid usage reset in its window")


async def _store_pending(
    user_id: str,
    purchase_key: str,
    tier: SubscriptionTier,
    price_credits: int,
    session: stripe.checkout.Session,
) -> CardCheckout:
    try:
        row = await UsageReset.prisma().create(
            data={
                "userId": user_id,
                "purchaseKey": purchase_key,
                "tier": tier,
                "priceCredits": price_credits,
                "paidWith": "card",
                "status": "pending",
                "stripeCheckoutSessionId": session.id,
            }
        )
    except UniqueViolationError:
        # The same key opened its session a moment ago: that one is the
        # purchase's. The session made here is never shown, so never paid.
        first = await find_reset_purchase(user_id, purchase_key)
        if first is None:
            raise
        if first.status == "granted":
            # Credits paid for this key at the same moment.
            return CardCheckout(purchase=first, url=None)
        if first.status == "refund_due":
            raise CheckoutRefundDue
        if first.status in ("reversed", "reversed_cleared"):
            raise CheckoutPaymentReversed
        opened = await stripe_call(
            stripe.checkout.Session.retrieve_async, first.checkout_session_id or ""
        )
        return CardCheckout(purchase=first, url=opened.get("url"))
    return CardCheckout(purchase=ResetPurchase.from_db(row), url=session.url)


async def _open_checkout_elsewhere(
    user_id: str, tier: SubscriptionTier, price_credits: int
) -> CardCheckout | None:
    """A checkout the buyer already has open under another key, for the same
    plan and price: returned instead of opening a second one."""
    rows = await UsageReset.prisma().find_many(
        where={"userId": user_id, "status": "pending", "paidWith": "card"},
        order={"createdAt": "desc"},
        take=_OTHER_CHECKOUTS_CHECKED,
    )
    for row in rows:
        same_offer = row.priceCredits == price_credits and row.tier == tier
        if not same_offer or not row.stripeCheckoutSessionId:
            continue
        session = await stripe_call(
            stripe.checkout.Session.retrieve_async, row.stripeCheckoutSessionId
        )
        if session.get("status") == "open" and session.get("url"):
            return CardCheckout(
                purchase=ResetPurchase.from_db(row), url=session.get("url")
            )
    return None


async def _resume_checkout(
    pending: ResetPurchase, now: int, price_credits: int
) -> CardCheckout | None:
    """The purchase's earlier session, if it can still be used or was paid.
    None when a new session is needed."""
    if pending.status == "granted":
        return CardCheckout(purchase=pending, url=None)
    if pending.status == "refund_due":
        raise CheckoutRefundDue
    if pending.status in ("reversed", "reversed_cleared"):
        raise CheckoutPaymentReversed
    session_id = pending.checkout_session_id or ""
    session = await stripe_call(stripe.checkout.Session.retrieve_async, session_id)
    if session.get("status") == "open" and session.get("url"):
        await _require_card_resets_allowed(pending.user_id)
        if pending.price_credits == price_credits:
            # Still payable: if it is paid a moment from now, it is still
            # the purchase's session and its webhook grants it.
            return CardCheckout(purchase=pending, url=session.get("url"))
        # Open at a price the buyer no longer agreed to. Closed at Stripe
        # first, so it can't be paid, and only then replaced. If Stripe
        # won't close it (it was just paid), nothing is replaced.
        try:
            await stripe_call(stripe.checkout.Session.expire_async, session_id)
        except stripe.StripeError as error:
            raise CheckoutUnsettled("An open session could not be closed") from error
        return None
    if session.get("status") == "expired":
        return None
    # Completed: paid, unless Stripe says otherwise.
    granted, ungranted = await card_reset_outcome(session_id, now)
    if ungranted == "refund_due":
        raise CheckoutRefundDue
    if ungranted == "payment_reversed":
        raise CheckoutPaymentReversed
    if granted is not None:
        return CardCheckout(purchase=granted.purchase, url=None)
    raise CheckoutUnsettled("The purchase's session is neither open nor paid")


async def _require_card_resets_allowed(user_id: str) -> None:
    if await card_resets_blocked(user_id):
        raise CardResetsBlocked


async def card_resets_blocked(user_id: str) -> bool:
    reversed_grant = await UsageReset.prisma().find_first(
        where={
            "OR": [
                _card_reset_block_filter(user_id),
                {"userId": user_id, "paidWith": "card", "cardDisputeStatus": "open"},
            ]
        }
    )
    return reversed_grant is not None


async def choose_reset_payer(user_id: str, price_credits: int) -> PaidWith | None:
    """Select credits when they cover the price, otherwise an available card."""
    credits = await get_user_credit_model(user_id)
    if await credits.get_credits(user_id) >= price_credits:
        return "credits"
    if await card_resets_blocked(user_id) or not await existing_card_reset_customer(
        user_id
    ):
        return None
    return "card"


async def existing_card_reset_customer(user_id: str) -> str | None:
    # Creating a Stripe customer as a side effect of buying a reset would
    # make the tier sweep treat a manually granted plan as Stripe-billed.
    return (await get_user_by_id(user_id)).stripe_customer_id


async def clear_card_reset_block(user_id: str) -> int:
    return await UsageReset.prisma().update_many(
        where=_card_reset_block_filter(user_id),
        data={"status": "reversed_cleared"},
    )


def _card_reset_block_filter(user_id: str) -> UsageResetWhereInput:
    return {
        "userId": user_id,
        "paidWith": "card",
        "status": "reversed",
        "sequence": {"not": None},
    }


async def _create_checkout(
    user_id: str,
    purchase_key: str,
    tier: SubscriptionTier,
    price_credits: int,
    now: int,
) -> stripe.checkout.Session:
    base_url = settings.config.frontend_base_url or settings.config.platform_base_url
    metadata = {
        "usage_reset": "1",
        "user_id": user_id,
        "purchase_key": purchase_key,
        "tier": tier.value,
    }
    # Closing expires open Checkouts, and a closed account must get none.
    await refuse_closed_account(user_id)
    customer_id = await existing_card_reset_customer(user_id)
    if customer_id is None:
        raise CardResetsBlocked
    session = await stripe_call(
        stripe.checkout.Session.create_async,
        customer=customer_id,
        line_items=[
            {
                "price_data": {
                    "currency": "usd",
                    "product_data": {"name": "AutoGPT usage reset"},
                    "unit_amount": price_credits,
                },
                "quantity": 1,
            }
        ],
        mode="payment",
        ui_mode="hosted",
        # Cards confirm while the buyer is there (3-D Secure included): no
        # payment that settles days later, after the window is gone.
        payment_method_types=["card"],
        # The card on file is offered first, so paying is one confirmation.
        saved_payment_method_options={
            "payment_method_save": "enabled",
            "allow_redisplay_filters": ["always", "limited"],
        },
        payment_intent_data={
            "description": "AutoGPT usage reset",
            "metadata": metadata,
        },
        success_url=f"{base_url}{RETURN_PATH}"
        "?usage_reset=success&session_id={CHECKOUT_SESSION_ID}",
        cancel_url=f"{base_url}{RETURN_PATH}?usage_reset=cancel",
        expires_at=now + CHECKOUT_LIFETIME_SECONDS,
        automatic_tax={"enabled": True},
        billing_address_collection="auto",
        customer_update={"address": "auto"},
        metadata=metadata,
    )
    await expire_if_account_closed(user_id, session.id)
    return session


def _pays_for(session: stripe.checkout.Session, row: UsageReset) -> bool:
    """Whether the session is this purchase's, and paid in full."""
    metadata = session.get("metadata") or {}
    return (
        session.get("mode") == "payment"
        and session.get("payment_status") == "paid"
        and metadata.get("usage_reset") == "1"
        and (row.userId is None or metadata.get("user_id") == row.userId)
        and metadata.get("purchase_key") == row.purchaseKey
        and session.get("amount_subtotal") == row.priceCredits
    )
