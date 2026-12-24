"""Finish paid top-ups whose credits were never activated.

An off-session top-up writes its transaction inactive, charges the card with
metadata naming the transaction (`backend.data.top_up_payment`), then
activates it. When that activation fails for good, the payment is taken and
the credits are not there. Every `stripe_top_up_reconcile_interval_minutes`
this job takes the inactive top-ups past the grace
(`backend.data.top_up_candidates`), asks Stripe for their customers'
payments, and activates, once, each one whose tagged payment succeeded and
stayed with us. Towards Stripe it only reads; it never closes a top-up or
takes credits. A refunded payment, or one under a chargeback open or lost, is
left to the webhooks (`UserCredit._settle_unactivated_top_up`).

Customers are taken newest candidate first, within `RUN_BUDGET_SECONDS`. A run
cut short records where it stopped, and the next run starts there and wraps
around (`backend.data.top_up_reconciliation_run`), so every customer is
reached within one cycle however many newer ones there are. A top-up the job
can't settle on its own is named for a person once, and later runs leave it to
that person (`name_for_a_person`).
"""

import logging
from datetime import datetime, timedelta, timezone

import stripe
from prisma.models import CreditTransaction, User
from pydantic import BaseModel

from backend.data.credit import UserCredit
from backend.data.stripe_client import stripe_dict
from backend.data.top_up_candidates import (
    GRACE_MINUTES,
    WINDOW_DAYS,
    Window,
    candidates_of,
    users_newest_first,
)
from backend.data.top_up_payment import (
    MAX_PAYMENTS_LISTED,
    TOP_UP_TYPE_METADATA,
    TooManyPayments,
    attempt_of,
    money_went_back,
    paid_for,
    tagged_payments,
)
from backend.data.top_up_reconciliation_report import (
    ActivatedTopUp,
    TopUpReconciliationSummary,
    alert_run,
    name_for_a_person,
)
from backend.data.top_up_reconciliation_run import (
    OutOfTime,
    RunDeadline,
    RunPosition,
    clear_resume_position,
    named_before,
    resume_position,
    resumed,
    save_resume_position,
)
from backend.util import posthog_client
from backend.util.posthog_events import PostHogEvent

logger = logging.getLogger(__name__)

# A run stops at the first customer, page of payments or candidate it reaches
# past this, bar the run's very first candidate. After that last check a run
# can still finish a page of payments it asked for just before (30 s), then
# that first candidate and its alert: two Stripe reads (30 s each), an
# activation tried while the database is out of reach (66 s, the comment above
# `credit.ENABLE_TRANSACTION_ATTEMPTS`) and the alert (15 s). 110 + 171 = 281 s,
# inside the database manager client's read timeout (300 s), past which the
# scheduler's call would be sent again while this run is still going.
RUN_BUDGET_SECONDS = 110
# Finishing one person's paid top-ups while they wait for an answer: an answer
# has to reach them within their browser's 30 s.
ONE_USER_BUDGET_SECONDS = 10
# A customer's payments are listed from this long before their oldest
# candidate's transaction, which is written just before its charge.
_LISTED_BEFORE_OLDEST = timedelta(hours=1)
_TOO_MANY_PAYMENTS = (
    f"its customer has more than {MAX_PAYMENTS_LISTED:,} payments to look through"
)


class _Stop(BaseModel):
    """The first customer a run cut short did not finish, and if mid-work."""

    index: int
    inside: bool


async def run_top_up_reconciliation() -> None:
    """One run at the job's own budget, as the scheduler starts it."""
    await reconcile_paid_top_ups()


async def reconcile_paid_top_ups(
    budget_seconds: float = RUN_BUDGET_SECONDS,
) -> TopUpReconciliationSummary:
    """Activate each inactive top-up whose payment succeeded and stayed with
    us, once, within *budget_seconds*; the next run starts with any left."""
    deadline = RunDeadline(budget_seconds)
    now = datetime.now(timezone.utc)
    window = Window(
        since=now - timedelta(days=WINDOW_DAYS),
        until=now - timedelta(minutes=GRACE_MINUTES),
    )
    customers = resumed(await users_newest_first(window), await resume_position())
    summary = TopUpReconciliationSummary()
    stop = await _reconcile_customers(customers, window, deadline, summary)
    summary.resume_saved = await _remember(customers, stop)
    logger.info(
        "reconcile_paid_top_ups: candidates=%d activated=%d unpaid=%d"
        " left_to_webhooks=%d needs_attention=%d left_for_a_person=%d errors=%d"
        " not_reached=%d",
        summary.candidates,
        len(summary.activated),
        summary.unpaid,
        summary.left_to_webhooks,
        len(summary.needs_attention),
        summary.left_for_a_person,
        summary.errors,
        summary.not_reached,
    )
    await alert_run(summary)
    return summary


async def finish_paid_top_ups_of(user_id: str) -> None:
    """Activate now each of *user_id*'s inactive top-ups that their card has
    already paid for, instead of leaving it to the job's next run: a charge
    whose answer was lost, or whose server died, is otherwise money taken that
    their balance doesn't show, and a new top-up would take it again.

    No grace, unlike the job: a top-up in progress whose charge went through
    may be activated from here, and its own activation then changes nothing.
    Raises when Stripe can't say, or not in time (`OutOfTime`)."""
    now = datetime.now(timezone.utc)
    window = Window(
        since=now - timedelta(days=WINDOW_DAYS),
        # The rows are dated by the database's clock, which may be ahead.
        until=now + timedelta(minutes=GRACE_MINUTES),
    )
    summary = TopUpReconciliationSummary()
    transactions, named = await _not_named_before(user_id, window, summary)
    if not transactions:
        return
    deadline = RunDeadline(ONE_USER_BUDGET_SECONDS)
    await _reconcile_user(user_id, transactions, named, summary, deadline, True)
    if summary.needs_attention:
        await alert_run(summary)


async def _reconcile_customers(
    customers: list[RunPosition],
    window: Window,
    deadline: RunDeadline,
    summary: TopUpReconciliationSummary,
) -> _Stop | None:
    """Each customer while the budget holds; where it stopped, if it did."""
    for reached, customer in enumerate(customers):
        if reached and deadline.passed():
            summary.not_reached = len(customers) - reached
            return _Stop(index=reached, inside=False)
        transactions: list[CreditTransaction] = []
        try:
            transactions, named = await _not_named_before(
                customer.user_id, window, summary
            )
            await _reconcile_user(
                customer.user_id, transactions, named, summary, deadline, reached == 0
            )
        except OutOfTime as cut:
            summary.not_reached = len(customers) - reached
            if reached == 0:
                # It had the whole budget and didn't finish: a person's.
                summary.unchecked = [
                    t.transactionKey for t in transactions[cut.checked :]
                ]
            return _Stop(index=reached, inside=True)
        except Exception:
            summary.errors += 1
            logger.exception(
                "reconcile_paid_top_ups: failed for user %s", customer.user_id[:8]
            )
    return None


async def _remember(customers: list[RunPosition], stop: _Stop | None) -> bool:
    """The next run starts at the first customer this run did not finish; at
    the one after it if this run began with it and was cut inside its work, so
    one slow customer can't hold the position. From the top after a full run.
    Whether the next run will start where this one says."""
    if stop is None:
        await clear_resume_position()
        return True
    index = stop.index
    if stop.inside and index == 0:
        index = 1 % len(customers)
    return await save_resume_position(customers[index], timedelta(days=WINDOW_DAYS))


async def _not_named_before(
    user_id: str, window: Window, summary: TopUpReconciliationSummary
) -> tuple[list[CreditTransaction], set[str]]:
    """*user_id*'s candidates, bar those an earlier run named for a person,
    which are left to that person; and the attempts named so far."""
    candidates = await candidates_of(user_id, window)
    summary.candidates += len(candidates)
    named = await named_before(user_id)
    left = [t for t in candidates if attempt_of(t) not in named]
    summary.left_for_a_person += len(candidates) - len(left)
    return left, named


async def _reconcile_user(
    user_id: str,
    transactions: list[CreditTransaction],
    named: set[str],
    summary: TopUpReconciliationSummary,
    deadline: RunDeadline,
    first_of_run: bool,
) -> None:
    user = await User.prisma().find_unique(where={"id": user_id})
    if not transactions or user is None or not user.stripeCustomerId:
        return
    try:
        payments = await tagged_payments(
            user.stripeCustomerId,
            min(t.createdAt for t in transactions) - _LISTED_BEFORE_OLDEST,
            deadline,
        )
    except TooManyPayments:
        await name_for_a_person(transactions, named, _TOO_MANY_PAYMENTS, summary)
        return
    for checked, transaction in enumerate(transactions):
        # Only the run's very first candidate goes unchecked: some progress.
        if (checked or not first_of_run) and deadline.passed():
            raise OutOfTime(
                f"User {user_id[:8]}'s top-ups were not all checked", checked=checked
            )
        paid = [
            payment
            for payment in payments
            if payment.status == "succeeded" and paid_for(payment, transaction)
        ]
        await _reconcile_transaction(transaction, paid, named, summary)


async def _reconcile_transaction(
    transaction: CreditTransaction,
    paid: list[stripe.PaymentIntent],
    named: set[str],
    summary: TopUpReconciliationSummary,
) -> None:
    """Act on one inactive top-up, given its succeeded tagged payments."""
    payment = await _the_payment(transaction, paid, named, summary)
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
            "top_up_type": stripe_dict(payment.metadata).get(TOP_UP_TYPE_METADATA),
            "amount_cents": payment.amount,
            "currency": payment.currency,
            "reconciled": True,
        },
    )


async def _the_payment(
    transaction: CreditTransaction,
    paid: list[stripe.PaymentIntent],
    named: set[str],
    summary: TopUpReconciliationSummary,
) -> stripe.PaymentIntent | None:
    """The one payment that paid for *transaction* in full, or None, counted
    as unpaid or named for a person, once."""
    if not paid:
        summary.unpaid += 1
        return None
    reason = _needs_a_person(transaction, paid)
    if reason is None:
        return paid[0]
    await name_for_a_person(
        [transaction], named, reason, summary, [str(p.id) for p in paid]
    )
    return None


def _needs_a_person(
    transaction: CreditTransaction, paid: list[stripe.PaymentIntent]
) -> str | None:
    """Why the payments that name *transaction* can't settle it on their own,
    if they can't."""
    payment = paid[0]
    if len(paid) > 1:
        return "more than one payment names it"
    if payment.currency != "usd":
        return "its payment is not in dollars"
    if payment.amount != transaction.amount:
        return "its payment's amount differs"
    if not payment.latest_charge:
        return "its payment has no charge to check"
    return None
