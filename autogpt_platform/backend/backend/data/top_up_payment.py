"""What ties a paid top-up's Stripe payment to its credit transaction, and
what settles such a payment when its credits were never activated.

An off-session top-up writes its transaction inactive, charges the card, then
activates the transaction (`UserCredit._top_up_credits`). The charge carries
metadata naming the transaction and the attempt that made it
(`top_up_payment_metadata`), so Stripe keeps what each payment was for even
when the activation never happens. A key can be reused by a later top-up once
an earlier one is activated or closed; the attempt id can't, so a payment pays
for a transaction only when both match (`paid_for`). With it:

- a failed activation after a charge is reported once
  (`alert_activation_not_confirmed`);
- `backend.data.top_up_reconciliation` finds what was paid and activates it;
- a refund or dispute of such a payment finds its transaction
  (`unactivated_top_up`), and its credits follow the money as Stripe has the
  dispute now (`current_dispute`, `dispute_rule`): only a chargeback for the
  whole payment, conceded or lost, closes it without credits
  (`backend.data.top_up_ledger`).

`backend.data.credit` imports this module, so it must not import that one.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime
from enum import Enum

import stripe
from prisma.enums import CreditTransactionType
from prisma.models import CreditTransaction, User

from backend.data.model import TopUpType
from backend.data.stripe_client import stripe_call, stripe_dict
from backend.data.top_up_reconciliation_run import OutOfTime, RunDeadline
from backend.util.metrics import DiscordChannel, discord_send_alert

logger = logging.getLogger(__name__)

TRANSACTION_KEY_METADATA = "credit_transaction_key"
USER_ID_METADATA = "user_id"
TOP_UP_TYPE_METADATA = "top_up_type"
# In the charge's metadata and the inactive transaction's, one per top-up.
ATTEMPT_ID_METADATA = "top_up_attempt_id"
# In an inactive transaction's metadata once its top-up charged nothing: every
# card declined, or there was none to charge.
NOT_CHARGED_METADATA = "top_up_not_charged"
# The key a paid top-up is closed under when a chargeback took the whole
# payment before its credits were ever activated. Nothing activates by it.
NEVER_ACTIVATED_KEY_PREFIX = "TOP-UP-NEVER-ACTIVATED-"
# An alert is awaited inside a spend in the database manager. One that outlasts
# the client's call timeout would have the client send the spend again.
ALERT_TIMEOUT_SECONDS = 15
# A dispute in one of these leaves the payment with us: an inquiry, open or
# closed, or a chargeback we won.
PAYMENT_STAYS_STATUSES: frozenset[str] = frozenset(
    {"won", "warning_needs_response", "warning_under_review", "warning_closed"}
)
MAX_PAYMENT_PAGES = 20
_PAGE_SIZE = 100
MAX_PAYMENTS_LISTED = MAX_PAYMENT_PAGES * _PAGE_SIZE


class TooManyPayments(Exception):
    """A customer has more payments to look through than one listing reads
    (`MAX_PAYMENTS_LISTED`)."""


class DisputeRule(str, Enum):
    """What a dispute does to a paid top-up whose credits were never
    activated (`dispute_rule`)."""

    ACTIVATE = "activate"
    ACTIVATE_AND_TAKE = "activate_and_take"
    CLOSE = "close"
    WAIT = "wait"


@dataclass
class UnactivatedTopUp:
    """A succeeded top-up payment and its transaction, still inactive.

    A plain dataclass: a pydantic model would read ``stripe.PaymentIntent`` as
    the class is built, which loads the Stripe SDK in every process that
    imports this module."""

    payment_intent: stripe.PaymentIntent
    transaction: CreditTransaction
    account_erased: bool


def top_up_payment_metadata(
    transaction_key: str, user_id: str, top_up_type: TopUpType, attempt_id: str
) -> dict[str, str]:
    """The Stripe metadata of a top-up charge, naming its transaction and the
    attempt that made it."""
    return {
        TRANSACTION_KEY_METADATA: transaction_key,
        USER_ID_METADATA: user_id,
        TOP_UP_TYPE_METADATA: top_up_type.value,
        ATTEMPT_ID_METADATA: attempt_id,
    }


def paid_for(payment: stripe.PaymentIntent, transaction: CreditTransaction) -> bool:
    """Whether *payment*'s metadata names *transaction*: its key, its user and
    the attempt that wrote it, which a later top-up reusing the key can't
    share."""
    metadata = stripe_dict(payment.metadata)
    attempt_id = metadata.get(ATTEMPT_ID_METADATA)
    return bool(
        attempt_id
        and metadata.get(TRANSACTION_KEY_METADATA) == transaction.transactionKey
        and metadata.get(USER_ID_METADATA) == transaction.userId
        and attempt_of(transaction) == attempt_id
    )


def attempt_of(transaction: CreditTransaction) -> str | None:
    """The attempt that wrote *transaction*, while it is inactive."""
    written = transaction.metadata if isinstance(transaction.metadata, dict) else {}
    attempt_id = written.get(ATTEMPT_ID_METADATA)
    return attempt_id if isinstance(attempt_id, str) else None


def never_activated_key(payment_intent_id: str) -> str:
    return f"{NEVER_ACTIVATED_KEY_PREFIX}{payment_intent_id}"


def dispute_rule(dispute: stripe.Dispute, paid_cents: int) -> DisputeRule:
    """A paid top-up's credits follow the money. While the payment stays with
    us (an inquiry, a won chargeback) they are owed. A chargeback conceded or
    lost takes what it disputed: all of it closes the top-up without credits,
    part of it leaves the rest. One still being argued waits for its outcome."""
    status = str(dispute.status)
    if status in PAYMENT_STAYS_STATUSES:
        return DisputeRule.ACTIVATE
    if status in ("needs_response", "lost"):
        if dispute.amount >= paid_cents:
            return DisputeRule.CLOSE
        return DisputeRule.ACTIVATE_AND_TAKE
    return DisputeRule.WAIT


async def tagged_payments(
    customer_id: str, since: datetime, deadline: RunDeadline
) -> list[stripe.PaymentIntent]:
    """The customer's payments since *since* whose metadata names a top-up.
    A page after the first is asked for only while *deadline* holds: one
    customer listed in part can't be judged, as its next page may hold a
    second payment for the same top-up. More than `MAX_PAYMENTS_LISTED`:
    `TooManyPayments`."""
    page = await stripe_call(
        stripe.PaymentIntent.list_async,
        customer=customer_id,
        created={"gte": int(since.timestamp())},
        limit=_PAGE_SIZE,
    )
    tagged: list[stripe.PaymentIntent] = []
    for listed in range(1, MAX_PAYMENT_PAGES + 1):
        tagged += [p for p in page.data if TRANSACTION_KEY_METADATA in p.metadata]
        if not page.has_more:
            return tagged
        if listed == MAX_PAYMENT_PAGES:
            break
        if not page.data:
            raise ValueError("Stripe returned an empty page with more results")
        if deadline.passed():
            raise OutOfTime(f"Customer {customer_id}'s payments were not all listed")
        page = await stripe_call(page.next_page_async)
    raise TooManyPayments(
        f"Customer {customer_id} has more than {MAX_PAYMENTS_LISTED} payments"
        " to look through"
    )


async def money_went_back(payment: stripe.PaymentIntent) -> bool:
    """Whether some of *payment* went back, or may: refunded in any part, or
    disputed other than by an inquiry or a chargeback we won. The charge is
    retrieved alone: expanded on the payment, it would carry the billing
    details into the transaction's metadata."""
    charge = await stripe_call(stripe.Charge.retrieve_async, str(payment.latest_charge))
    if charge.refunded or charge.amount_refunded:
        return True
    if not charge.disputed:
        return False
    disputes = await stripe_call(
        stripe.Dispute.list_async, payment_intent=str(payment.id), limit=_PAGE_SIZE
    )
    statuses = [str(dispute.status) for dispute in disputes.data]
    return not statuses or any(s not in PAYMENT_STAYS_STATUSES for s in statuses)


async def unactivated_top_up(payment_intent_id: str) -> UnactivatedTopUp | None:
    """The inactive top-up *payment_intent_id* paid for, if it is one: a
    succeeded payment that paid for (`paid_for`) a transaction of the same
    amount, still inactive, of a user who is its Stripe customer (or whose
    account was erased)."""
    payment_intent = await stripe_call(
        stripe.PaymentIntent.retrieve_async, payment_intent_id
    )
    # Read without assuming the fields: a payment that isn't a tagged top-up
    # of ours (a subscription invoice's) is simply not one.
    fields = stripe_dict(payment_intent)
    metadata = fields.get("metadata") or {}
    transaction_key = metadata.get(TRANSACTION_KEY_METADATA)
    user_id = metadata.get(USER_ID_METADATA)
    if not transaction_key or not user_id or fields.get("status") != "succeeded":
        return None
    user = await User.prisma().find_unique(where={"id": user_id})
    if user is not None and user.stripeCustomerId != payment_intent.customer:
        return None
    transaction = await CreditTransaction.prisma().find_first(
        where={
            "transactionKey": transaction_key,
            "userId": user_id,
            "isActive": False,
            "type": CreditTransactionType.TOP_UP,
        }
    )
    if (
        transaction is None
        or transaction.amount != payment_intent.amount
        or not paid_for(payment_intent, transaction)
    ):
        return None
    return UnactivatedTopUp(
        payment_intent=payment_intent,
        transaction=transaction,
        account_erased=user is None,
    )


async def current_dispute(dispute: stripe.Dispute) -> stripe.Dispute:
    """*dispute* as Stripe has it now. A delivery can arrive after the dispute
    moved on (Stripe retries one for days, and not in order), so what a
    delivery carries is not ruled on."""
    return await stripe_call(stripe.Dispute.retrieve_async, str(dispute.id))


async def accept_open_dispute(dispute: stripe.Dispute) -> None:
    """Accept *dispute* if it still waits for our answer, a chargeback or an
    inquiry: the customer paid and never had the credits."""
    if str(dispute.status).endswith("needs_response"):
        await stripe_call(stripe.Dispute.close_async, dispute.id)


async def alert_activation_not_confirmed(
    transaction_key: str,
    payment_intent_id: str,
    amount: int,
    top_up_type: TopUpType,
    error: BaseException,
) -> None:
    """Report a top-up whose card was charged but whose activation failed.
    The error's type only: Prisma's text can hold the statement's values."""
    await send_top_up_alert(
        "🚨 **Paid top-up: activation could not be confirmed**\n"
        f"- Transaction key: `{transaction_key}`\n"
        f"- Stripe payment: `{payment_intent_id}`\n"
        f"- Amount: {amount} credits ({top_up_type.value})\n"
        f"- Error: `{type(error).__name__}`\n"
        "The reconciliation job (`reconcile_paid_top_ups`) activates it once "
        "Stripe confirms the payment. No new charge is made.",
        logging.CRITICAL,
    )


async def send_top_up_alert(message: str, level: int) -> None:
    """Log *message* at *level*, which reaches Sentry from ERROR up, and post
    it to the platform Discord channel. Best effort and bounded in time: a
    failed or slow post is logged and changes nothing."""
    logger.log(level, message)
    try:
        await asyncio.wait_for(
            discord_send_alert(message, DiscordChannel.PLATFORM),
            ALERT_TIMEOUT_SECONDS,
        )
    except Exception:
        logger.error("Top-up alert not posted to Discord", exc_info=True)
