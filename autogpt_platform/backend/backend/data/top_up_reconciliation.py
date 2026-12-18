"""Finish paid top-ups whose credits were never activated.

An off-session top-up writes its transaction inactive, charges the card with
metadata naming the transaction (`backend.data.top_up_payment`), then
activates the transaction. When that activation fails for good, the payment is
taken and the credits are not there. Every
`stripe_top_up_reconcile_interval_minutes` this job takes the inactive top-ups
old enough for any top-up still in progress to have finished, asks Stripe for
their customers' payments, and activates each transaction whose tagged payment
succeeded, once, through the activation a top-up itself uses. Towards Stripe it
only reads: it never charges, refunds or answers anything.

A payment refunded or disputed before its credits were activated is left to
the webhooks, which settle it (`UserCredit._settle_unactivated_top_up`).
"""

import logging
from datetime import datetime, timedelta, timezone

import stripe
from prisma.enums import CreditTransactionType
from prisma.models import CreditTransaction, User
from pydantic import BaseModel

from backend.data.credit import UserCredit
from backend.data.stripe_client import stripe_call, stripe_list_items
from backend.data.top_up_payment import (
    NEVER_ACTIVATED_KEY_PREFIX,
    TOP_UP_TYPE_METADATA,
    TRANSACTION_KEY_METADATA,
    USER_ID_METADATA,
    send_top_up_alert,
)
from backend.util import posthog_client
from backend.util.posthog_events import PostHogEvent

logger = logging.getLogger(__name__)

# A top-up still in progress writes its transaction before its charge, so a
# transaction younger than this may be one whose charge has not been answered.
GRACE_MINUTES = 10
# An inactive transaction older than this is left alone: a declined card's
# stays inactive for good, and every run would ask Stripe about it again.
WINDOW_DAYS = 30
MAX_CANDIDATES = 1000
MAX_PAYMENT_PAGES = 20
_PAGE_SIZE = 100
# A customer's payments are listed from this long before their oldest
# candidate's transaction, which is written just before its charge.
_LISTED_BEFORE_OLDEST = timedelta(hours=1)


class ActivatedTopUp(BaseModel):
    transaction_key: str
    payment_intent_id: str
    amount: int


class TopUpNeedingAttention(BaseModel):
    transaction_key: str
    payment_intent_ids: list[str]
    reason: str


class TopUpReconciliationSummary(BaseModel):
    """What one run of the job found and did."""

    candidates: int = 0
    activated: list[ActivatedTopUp] = []
    unpaid: int = 0
    left_to_webhooks: int = 0
    needs_attention: list[TopUpNeedingAttention] = []
    errors: int = 0


async def reconcile_paid_top_ups() -> TopUpReconciliationSummary:
    """Activate each inactive top-up whose payment succeeded, once."""
    candidates = await _candidates()
    summary = TopUpReconciliationSummary(candidates=len(candidates))
    by_user: dict[str, list[CreditTransaction]] = {}
    for transaction in candidates:
        by_user.setdefault(transaction.userId, []).append(transaction)
    for user_id, transactions in by_user.items():
        try:
            await _reconcile_user(user_id, transactions, summary)
        except Exception:
            summary.errors += 1
            logger.exception("reconcile_paid_top_ups: failed for user %s", user_id[:8])
    logger.info(
        "reconcile_paid_top_ups: candidates=%d activated=%d unpaid=%d"
        " left_to_webhooks=%d needs_attention=%d errors=%d",
        summary.candidates,
        len(summary.activated),
        summary.unpaid,
        summary.left_to_webhooks,
        len(summary.needs_attention),
        summary.errors,
    )
    await _alert(summary)
    return summary


async def _candidates() -> list[CreditTransaction]:
    """Inactive top-ups past the grace and inside the window, oldest first.
    Checkout's are settled by its own webhooks, and a closed one is closed."""
    now = datetime.now(timezone.utc)
    return await CreditTransaction.prisma().find_many(
        where={
            "type": CreditTransactionType.TOP_UP,
            "isActive": False,
            "amount": {"gt": 0},
            "createdAt": {
                "gte": now - timedelta(days=WINDOW_DAYS),
                "lte": now - timedelta(minutes=GRACE_MINUTES),
            },
            "NOT": [
                {"transactionKey": {"startswith": "cs_"}},
                {"transactionKey": {"startswith": NEVER_ACTIVATED_KEY_PREFIX}},
            ],
        },
        order={"createdAt": "asc"},
        take=MAX_CANDIDATES,
    )


async def _reconcile_user(
    user_id: str,
    transactions: list[CreditTransaction],
    summary: TopUpReconciliationSummary,
) -> None:
    user = await User.prisma().find_unique(where={"id": user_id})
    if user is None or not user.stripeCustomerId:
        return
    payments = await _tagged_payments(
        user.stripeCustomerId,
        min(t.createdAt for t in transactions) - _LISTED_BEFORE_OLDEST,
    )
    for transaction in transactions:
        paid = [
            payment
            for payment in payments
            if payment.status == "succeeded"
            and payment.metadata.get(TRANSACTION_KEY_METADATA)
            == transaction.transactionKey
            and payment.metadata.get(USER_ID_METADATA) == user_id
        ]
        await _reconcile_transaction(transaction, paid, summary)


async def _reconcile_transaction(
    transaction: CreditTransaction,
    paid: list[stripe.PaymentIntent],
    summary: TopUpReconciliationSummary,
) -> None:
    """Act on one inactive top-up, given its succeeded tagged payments."""
    payment = _the_payment(transaction, paid, summary)
    if payment is None:
        return
    if await _refunded_or_disputed(payment):
        summary.left_to_webhooks += 1
        logger.info(
            "reconcile_paid_top_ups: %s was refunded or disputed; its webhook"
            " settles it",
            payment.id,
        )
        return
    balance = await UserCredit().activate_paid_top_up(
        transaction.userId, transaction.transactionKey, payment
    )
    if balance is None:
        return
    summary.activated.append(
        ActivatedTopUp(
            transaction_key=transaction.transactionKey,
            payment_intent_id=str(payment.id),
            amount=transaction.amount,
        )
    )
    # The money was taken: revenue counts it as any completed top-up.
    posthog_client.capture(
        transaction.userId,
        PostHogEvent.TOPUP_COMPLETED,
        {
            "amount_credits": transaction.amount,
            "top_up_type": payment.metadata.get(TOP_UP_TYPE_METADATA),
            "amount_cents": payment.amount,
            "currency": payment.currency,
            "reconciled": True,
        },
    )


def _the_payment(
    transaction: CreditTransaction,
    paid: list[stripe.PaymentIntent],
    summary: TopUpReconciliationSummary,
) -> stripe.PaymentIntent | None:
    """The one payment that paid for *transaction* in full, or None, counted
    as unpaid or as needing a person."""
    if not paid:
        summary.unpaid += 1
        return None
    payment = paid[0]
    reason = None
    if len(paid) > 1:
        reason = "more than one payment names it"
    elif payment.amount != transaction.amount or payment.currency != "usd":
        reason = "its payment's amount differs"
    elif not payment.latest_charge:
        reason = "its payment has no charge to check"
    if reason is None:
        return payment
    summary.needs_attention.append(
        TopUpNeedingAttention(
            transaction_key=transaction.transactionKey,
            payment_intent_ids=[str(p.id) for p in paid],
            reason=reason,
        )
    )
    return None


async def _tagged_payments(
    customer_id: str, since: datetime
) -> list[stripe.PaymentIntent]:
    """The customer's payments since *since* whose metadata names a top-up."""
    page = await stripe_call(
        stripe.PaymentIntent.list_async,
        customer=customer_id,
        created={"gte": int(since.timestamp())},
        limit=_PAGE_SIZE,
    )
    tagged: list[stripe.PaymentIntent] = []
    listed = 0
    async for payment in stripe_list_items(page):
        listed += 1
        if listed > MAX_PAYMENT_PAGES * _PAGE_SIZE:
            raise RuntimeError(
                f"Customer {customer_id} has more than {listed - 1} payments"
                " to look through"
            )
        if payment.metadata.get(TRANSACTION_KEY_METADATA):
            tagged.append(payment)
    return tagged


async def _refunded_or_disputed(payment: stripe.PaymentIntent) -> bool:
    """Read from the charge itself, retrieved alone: expanded on the payment,
    it would carry the billing details into the transaction's metadata."""
    charge = await stripe_call(stripe.Charge.retrieve_async, str(payment.latest_charge))
    return bool(charge.refunded or charge.amount_refunded or charge.disputed)


async def _alert(summary: TopUpReconciliationSummary) -> None:
    """One message a run: what was activated, and what needs a person."""
    if not (summary.activated or summary.needs_attention or summary.errors):
        return
    lines = [
        f"- `{a.transaction_key}` paid by `{a.payment_intent_id}`: activated"
        for a in summary.activated
    ] + [
        f"- `{n.transaction_key}`: {n.reason} "
        + ", ".join(f"`{p}`" for p in n.payment_intent_ids)
        for n in summary.needs_attention
    ]
    if summary.errors:
        lines.append(
            f"- {summary.errors} user(s) could not be reconciled; see the logs"
            " for reconcile_paid_top_ups"
        )
    needs_a_person = bool(summary.needs_attention or summary.errors)
    await send_top_up_alert(
        f"💳 **Paid top-ups reconciled: {len(summary.activated)} activated"
        + (", some need a person**\n" if needs_a_person else "**\n")
        + "\n".join(lines),
        logging.ERROR if needs_a_person else logging.WARNING,
    )
