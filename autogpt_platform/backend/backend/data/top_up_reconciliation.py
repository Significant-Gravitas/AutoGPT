"""Finish paid top-ups whose credits were never activated.

An off-session top-up writes its transaction inactive, charges the card with
metadata naming the transaction (`backend.data.top_up_payment`), then
activates the transaction. When that activation fails for good, the payment is
taken and the credits are not there. Every
`stripe_top_up_reconcile_interval_minutes` this job takes the inactive top-ups
old enough for any top-up still in progress to have finished, asks Stripe for
their customers' payments, and activates each transaction whose tagged payment
succeeded and stayed with us, once, through the activation a top-up itself
uses. Towards Stripe it only reads: it never charges, refunds or answers
anything, and it never closes a top-up or takes credits.

A payment refunded, or under a chargeback that is open or was lost, is left to
the webhooks (`UserCredit._settle_unactivated_top_up`). One whose disputes
leave the money with us (an inquiry, a won chargeback) is activated here too,
so a dispute that ended in our favour can't strand it.

Customers are taken newest candidate first, within `RUN_BUDGET_SECONDS`: a
paid top-up is among the newest when it first leaves the grace, so old unpaid
ones can't keep it waiting.
"""

import logging
import time
from datetime import datetime, timedelta, timezone

import stripe
from prisma.enums import CreditTransactionType
from prisma.models import CreditTransaction, User
from pydantic import BaseModel

from backend.data.credit import UserCredit
from backend.data.db import query_raw_with_schema
from backend.data.top_up_payment import (
    NEVER_ACTIVATED_KEY_PREFIX,
    TOP_UP_TYPE_METADATA,
    TRANSACTION_KEY_METADATA,
    USER_ID_METADATA,
    money_went_back,
    send_top_up_alert,
    tagged_payments,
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
# Customers left when a run has taken this long wait for the next run; the
# scheduler stops a run at 600 s.
RUN_BUDGET_SECONDS = 480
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
    not_reached: int = 0


class _Window(BaseModel):
    """The candidates' creation times: past the grace, inside the window."""

    since: datetime
    until: datetime


async def reconcile_paid_top_ups() -> TopUpReconciliationSummary:
    """Activate each inactive top-up whose payment succeeded and stayed with
    us, once."""
    started = time.monotonic()
    now = datetime.now(timezone.utc)
    window = _Window(
        since=now - timedelta(days=WINDOW_DAYS),
        until=now - timedelta(minutes=GRACE_MINUTES),
    )
    customers = await _users_newest_first(window)
    summary = TopUpReconciliationSummary()
    for reached, user_id in enumerate(customers):
        if time.monotonic() - started > RUN_BUDGET_SECONDS:
            summary.not_reached = len(customers) - reached
            break
        try:
            transactions = await _candidates_of(user_id, window)
            summary.candidates += len(transactions)
            await _reconcile_user(user_id, transactions, summary)
        except Exception:
            summary.errors += 1
            logger.exception("reconcile_paid_top_ups: failed for user %s", user_id[:8])
    logger.info(
        "reconcile_paid_top_ups: candidates=%d activated=%d unpaid=%d"
        " left_to_webhooks=%d needs_attention=%d errors=%d not_reached=%d",
        summary.candidates,
        len(summary.activated),
        summary.unpaid,
        summary.left_to_webhooks,
        len(summary.needs_attention),
        summary.errors,
        summary.not_reached,
    )
    await _alert(summary)
    return summary


async def _users_newest_first(window: _Window) -> list[str]:
    """The users with candidates, the newest candidate first. The filter is
    `_candidates_of`'s: inactive top-ups in *window*, Checkout's (settled by
    its own webhooks) and closed ones left out."""
    rows = await query_raw_with_schema(
        """
        SELECT "userId" AS user_id
        FROM {schema_prefix}"CreditTransaction"
        WHERE "type" = 'TOP_UP'
          AND "isActive" = false
          AND "amount" > 0
          AND "createdAt" >= ($1::timestamptz AT TIME ZONE 'UTC')
          AND "createdAt" <= ($2::timestamptz AT TIME ZONE 'UTC')
          AND NOT starts_with("transactionKey", 'cs_')
          AND NOT starts_with("transactionKey", $3)
        GROUP BY "userId"
        ORDER BY MAX("createdAt") DESC
        """,
        window.since,
        window.until,
        NEVER_ACTIVATED_KEY_PREFIX,
    )
    return [str(row["user_id"]) for row in rows]


async def _candidates_of(user_id: str, window: _Window) -> list[CreditTransaction]:
    """*user_id*'s inactive top-ups in *window*, as `_users_newest_first`
    finds them."""
    return await CreditTransaction.prisma().find_many(
        where={
            "userId": user_id,
            "type": CreditTransactionType.TOP_UP,
            "isActive": False,
            "amount": {"gt": 0},
            "createdAt": {"gte": window.since, "lte": window.until},
            "NOT": [
                {"transactionKey": {"startswith": "cs_"}},
                {"transactionKey": {"startswith": NEVER_ACTIVATED_KEY_PREFIX}},
            ],
        },
        order={"createdAt": "asc"},
    )


async def _reconcile_user(
    user_id: str,
    transactions: list[CreditTransaction],
    summary: TopUpReconciliationSummary,
) -> None:
    user = await User.prisma().find_unique(where={"id": user_id})
    if not transactions or user is None or not user.stripeCustomerId:
        return
    payments = await tagged_payments(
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
    if await money_went_back(payment):
        summary.left_to_webhooks += 1
        logger.info(
            "reconcile_paid_top_ups: %s was refunded or is under a chargeback;"
            " its webhook settles it",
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


async def _alert(summary: TopUpReconciliationSummary) -> None:
    """One message a run: what was activated, and what needs a person."""
    needs_a_person = bool(
        summary.needs_attention or summary.errors or summary.not_reached
    )
    if not (summary.activated or needs_a_person):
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
    if summary.not_reached:
        lines.append(f"- {summary.not_reached} customer(s) not reached this run")
    await send_top_up_alert(
        f"💳 **Paid top-ups reconciled: {len(summary.activated)} activated"
        + (", some need a person**\n" if needs_a_person else "**\n")
        + "\n".join(lines),
        logging.ERROR if needs_a_person else logging.WARNING,
    )
