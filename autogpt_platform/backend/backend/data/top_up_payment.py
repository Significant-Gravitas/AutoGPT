"""What ties a paid top-up's Stripe payment to its credit transaction, and
what settles such a payment when its credits were never activated.

An off-session top-up writes its transaction inactive, charges the card, then
activates the transaction (`UserCredit._top_up_credits`). The charge carries
metadata naming the transaction (`top_up_payment_metadata`), so Stripe keeps
what each payment was for even when the activation never happens. With it:

- a failed activation after a charge is reported once
  (`alert_activation_not_confirmed`);
- `backend.data.top_up_reconciliation` finds what was paid and activates it;
- a refund or dispute of such a payment finds its transaction
  (`unactivated_top_up`), and a disputed one is closed without credits
  (`close_unactivated_top_up`).

`backend.data.credit` imports this module, so it must not import that one.
"""

import asyncio
import logging

import stripe
from prisma.enums import CreditTransactionType
from prisma.models import CreditTransaction, User
from pydantic import BaseModel, ConfigDict

from backend.data.model import TopUpType
from backend.data.stripe_client import stripe_call
from backend.util.json import SafeJson
from backend.util.metrics import DiscordChannel, discord_send_alert

logger = logging.getLogger(__name__)

TRANSACTION_KEY_METADATA = "credit_transaction_key"
USER_ID_METADATA = "user_id"
TOP_UP_TYPE_METADATA = "top_up_type"
# The key a paid top-up is closed under when its payment was disputed before
# its credits were ever activated. Nothing activates a transaction by it.
NEVER_ACTIVATED_KEY_PREFIX = "TOP-UP-NEVER-ACTIVATED-"
# An alert is awaited inside a spend in the database manager. One that outlasts
# the client's call timeout would have the client send the spend again.
ALERT_TIMEOUT_SECONDS = 15


class UnactivatedTopUp(BaseModel):
    """A succeeded top-up payment and its transaction, still inactive."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    payment_intent: stripe.PaymentIntent
    transaction: CreditTransaction
    account_erased: bool


def top_up_payment_metadata(
    transaction_key: str, user_id: str, top_up_type: TopUpType
) -> dict[str, str]:
    """The Stripe metadata of a top-up charge, naming its transaction."""
    return {
        TRANSACTION_KEY_METADATA: transaction_key,
        USER_ID_METADATA: user_id,
        TOP_UP_TYPE_METADATA: top_up_type.value,
    }


def never_activated_key(payment_intent_id: str) -> str:
    return f"{NEVER_ACTIVATED_KEY_PREFIX}{payment_intent_id}"


async def unactivated_top_up(payment_intent_id: str) -> UnactivatedTopUp | None:
    """The inactive top-up *payment_intent_id* paid for, if it is one: a
    succeeded payment whose metadata names a transaction of the same amount,
    still inactive, of a user who is its Stripe customer (or whose account was
    erased)."""
    payment_intent = await stripe_call(
        stripe.PaymentIntent.retrieve_async, payment_intent_id
    )
    # Read without assuming the fields: a payment that isn't a tagged top-up
    # of ours (a subscription invoice's) is simply not one.
    metadata = payment_intent.get("metadata") or {}
    transaction_key = metadata.get(TRANSACTION_KEY_METADATA)
    user_id = metadata.get(USER_ID_METADATA)
    if (
        not transaction_key
        or not user_id
        or payment_intent.get("status") != "succeeded"
    ):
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
    if transaction is None or transaction.amount != payment_intent.amount:
        return None
    return UnactivatedTopUp(
        payment_intent=payment_intent,
        transaction=transaction,
        account_erased=user is None,
    )


async def close_unactivated_top_up(top_up: UnactivatedTopUp, closed_by: str) -> bool:
    """Close *top_up* without credits, as *closed_by* (a dispute or refund)
    leaves it: re-keyed to `never_activated_key`, so nothing can activate it.
    False when it was activated first: then it is no longer inactive under its
    own key, which this checks again after waiting for the activation."""
    payment_intent_id = str(top_up.payment_intent.id)
    transaction_key = top_up.transaction.transactionKey
    closed = await CreditTransaction.prisma().update_many(
        where={
            "transactionKey": transaction_key,
            "userId": top_up.transaction.userId,
            "isActive": False,
            "type": CreditTransactionType.TOP_UP,
        },
        data={
            "transactionKey": never_activated_key(payment_intent_id),
            "metadata": SafeJson(
                {
                    "payment_intent": payment_intent_id,
                    TRANSACTION_KEY_METADATA: transaction_key,
                    "closed_by": closed_by,
                }
            ),
        },
    )
    return closed > 0


async def closed_without_credits(payment_intent_id: str) -> bool:
    """Whether the top-up *payment_intent_id* paid for was closed without
    credits (`close_unactivated_top_up`). The key holds the payment's id, which
    is Stripe's alone, so it names that one top-up."""
    closed = await CreditTransaction.prisma().find_first(
        where={"transactionKey": never_activated_key(payment_intent_id)}
    )
    return closed is not None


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
