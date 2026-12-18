"""Finish paid top-ups whose credits were never activated.

An off-session top-up writes its transaction inactive, charges the card with
metadata naming the transaction (`backend.data.top_up_payment`), then
activates it. When that activation fails for good, the payment is taken and
the credits are not there. Every `stripe_top_up_reconcile_interval_minutes`
this job takes the inactive top-ups past the grace, asks Stripe for their
customers' payments, and activates, once, each one whose tagged payment
succeeded and stayed with us. Towards Stripe it only reads; it never closes a
top-up or takes credits. A refunded payment, or one under a chargeback open
or lost, is left to the webhooks (`UserCredit._settle_unactivated_top_up`).

Customers are taken newest candidate first, within `RUN_BUDGET_SECONDS`. A run
cut short records where it stopped, and the next run starts there and wraps
around (`backend.data.top_up_reconciliation_run`), so every customer is
reached within one cycle however many newer ones there are.
"""

import logging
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
    money_went_back,
    paid_for,
    tagged_payments,
)
from backend.data.top_up_reconciliation_report import (
    ActivatedTopUp,
    TopUpNeedingAttention,
    TopUpReconciliationSummary,
    alert_run,
)
from backend.data.top_up_reconciliation_run import (
    OutOfTime,
    RunDeadline,
    RunPosition,
    clear_resume_position,
    resume_position,
    resumed,
    save_resume_position,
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
# A run stops at the first customer, page of payments or candidate it reaches
# past this. After that last check a candidate can still make two Stripe reads
# (its charge and its disputes, 30 s each) and the alert takes up to 15 s:
# 285 s, inside the database manager client's read timeout (300 s), past which
# the scheduler's call would be sent again while this run is still going.
RUN_BUDGET_SECONDS = 210
# A customer's payments are listed from this long before their oldest
# candidate's transaction, which is written just before its charge.
_LISTED_BEFORE_OLDEST = timedelta(hours=1)


class _Window(BaseModel):
    """The candidates' creation times: past the grace, inside the window."""

    since: datetime
    until: datetime


class _Stop(BaseModel):
    """The first customer a run cut short did not finish, and if mid-work."""

    index: int
    inside: bool


async def reconcile_paid_top_ups(
    budget_seconds: float = RUN_BUDGET_SECONDS,
) -> TopUpReconciliationSummary:
    """Activate each inactive top-up whose payment succeeded and stayed with
    us, once, within *budget_seconds*; the next run starts with any left."""
    deadline = RunDeadline(budget_seconds)
    now = datetime.now(timezone.utc)
    window = _Window(
        since=now - timedelta(days=WINDOW_DAYS),
        until=now - timedelta(minutes=GRACE_MINUTES),
    )
    customers = resumed(await _users_newest_first(window), await resume_position())
    summary = TopUpReconciliationSummary()
    stop = await _reconcile_customers(customers, window, deadline, summary)
    await _remember(customers, stop)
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
    await alert_run(summary)
    return summary


async def _reconcile_customers(
    customers: list[RunPosition],
    window: _Window,
    deadline: RunDeadline,
    summary: TopUpReconciliationSummary,
) -> _Stop | None:
    """Each customer while the budget holds; where it stopped, if it did."""
    for reached, customer in enumerate(customers):
        if reached and deadline.passed():
            summary.not_reached = len(customers) - reached
            return _Stop(index=reached, inside=False)
        try:
            transactions = await _candidates_of(customer.user_id, window)
            summary.candidates += len(transactions)
            await _reconcile_user(customer.user_id, transactions, summary, deadline)
        except OutOfTime:
            summary.not_reached = len(customers) - reached
            return _Stop(index=reached, inside=True)
        except Exception:
            summary.errors += 1
            logger.exception(
                "reconcile_paid_top_ups: failed for user %s", customer.user_id[:8]
            )
    return None


async def _remember(customers: list[RunPosition], stop: _Stop | None) -> None:
    """The next run starts at the first customer this run did not finish; at
    the one after it if this run began with it and was cut inside its work, so
    one slow customer can't hold the position. From the top after a full run."""
    if stop is None:
        await clear_resume_position()
        return
    index = stop.index
    if stop.inside and index == 0:
        index = 1 % len(customers)
    await save_resume_position(customers[index], timedelta(days=WINDOW_DAYS))


async def _users_newest_first(window: _Window) -> list[RunPosition]:
    """The users with candidates, newest candidate first, then by id: inactive
    top-ups in *window*, Checkout's (its own webhooks') and closed ones out."""
    rows = await query_raw_with_schema(
        """
        SELECT "userId" AS user_id,
               to_char(MAX("createdAt"), 'YYYY-MM-DD"T"HH24:MI:SS.US') AS newest
        FROM {schema_prefix}"CreditTransaction"
        WHERE "type" = 'TOP_UP'
          AND "isActive" = false
          AND "amount" > 0
          AND "createdAt" >= ($1::timestamptz AT TIME ZONE 'UTC')
          AND "createdAt" <= ($2::timestamptz AT TIME ZONE 'UTC')
          AND NOT starts_with("transactionKey", 'cs_')
          AND NOT starts_with("transactionKey", $3)
        GROUP BY "userId"
        ORDER BY MAX("createdAt") DESC, "userId" COLLATE "C" DESC
        """,
        window.since,
        window.until,
        NEVER_ACTIVATED_KEY_PREFIX,
    )
    return [
        RunPosition(newest=str(row["newest"]), user_id=str(row["user_id"]))
        for row in rows
    ]


async def _candidates_of(user_id: str, window: _Window) -> list[CreditTransaction]:
    """*user_id*'s inactive top-ups in *window*, as `_users_newest_first`'s."""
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
    deadline: RunDeadline,
) -> None:
    user = await User.prisma().find_unique(where={"id": user_id})
    if not transactions or user is None or not user.stripeCustomerId:
        return
    payments = await tagged_payments(
        user.stripeCustomerId,
        min(t.createdAt for t in transactions) - _LISTED_BEFORE_OLDEST,
        deadline,
    )
    for checked, transaction in enumerate(transactions):
        if checked and deadline.passed():
            raise OutOfTime(f"User {user_id[:8]}'s top-ups were not all checked")
        paid = [
            payment
            for payment in payments
            if payment.status == "succeeded" and paid_for(payment, transaction)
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
            # The key the payment names, even when the row was claimed first.
            transaction_key=payment.metadata.get(TRANSACTION_KEY_METADATA)
            or transaction.transactionKey,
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
