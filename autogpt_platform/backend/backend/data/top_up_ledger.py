"""The ledger writes that finish a paid top-up whose credits were never
activated: the claim its activation starts with, and the close a chargeback
for all of it ends with.

A run or chat reuses its automatic top-up key once an earlier top-up is
activated or closed, so a key can name a later top-up by the time a write for
an earlier payment lands. Each write here is one conditional statement that
matches only the row of the attempt the payment names, so a later top-up is
never touched. Activation claims the row first by re-keying it, still
inactive, to its payment's id (`claim_for_payment`), then activates it under
that id (`UserCreditBase.activate_paid_top_up`).

`backend.data.credit` imports this module, so it must not import that one.
"""

import stripe
from prisma.models import CreditTransaction

from backend.data.db import execute_raw_with_schema
from backend.data.top_up_payment import (
    ATTEMPT_ID_METADATA,
    TRANSACTION_KEY_METADATA,
    UnactivatedTopUp,
    never_activated_key,
)
from backend.util.json import dumps


async def claim_for_payment(
    user_id: str, transaction_key: str, payment_intent: stripe.PaymentIntent
) -> bool:
    """Re-key the inactive top-up *transaction_key* names to *payment_intent*'s
    id, if it is the attempt the payment names. False when it is not there
    under that key: activated or closed already, or a later top-up's."""
    attempt_id = (payment_intent.get("metadata") or {}).get(ATTEMPT_ID_METADATA)
    if not attempt_id:
        return False
    claimed = await execute_raw_with_schema(
        """
        UPDATE {schema_prefix}"CreditTransaction"
        SET "transactionKey" = $1
        WHERE "transactionKey" = $2 AND "userId" = $3
          AND "isActive" = false AND "type" = 'TOP_UP'
          AND "metadata"->>($4::text) = $5
        """,
        str(payment_intent.id),
        transaction_key,
        user_id,
        ATTEMPT_ID_METADATA,
        attempt_id,
    )
    return claimed > 0


async def close_unactivated_top_up(top_up: UnactivatedTopUp, closed_by: str) -> bool:
    """Close *top_up* without credits, as *closed_by* (a dispute or refund)
    leaves it: re-keyed to `never_activated_key`, so nothing can activate it.
    It matches the attempt the payment names, under the key the payment names
    or, once claimed, under the payment's own id. False when it was activated
    first: then it is no longer inactive, which this checks again after
    waiting for the activation."""
    payment_intent_id = str(top_up.payment_intent.id)
    metadata = top_up.payment_intent.get("metadata") or {}
    named_key = metadata.get(TRANSACTION_KEY_METADATA)
    closed = await execute_raw_with_schema(
        """
        UPDATE {schema_prefix}"CreditTransaction"
        SET "transactionKey" = $1, "metadata" = $2::jsonb
        WHERE "transactionKey" IN ($3, $4) AND "userId" = $5
          AND "isActive" = false AND "type" = 'TOP_UP'
          AND "metadata"->>($6::text) = $7
        """,
        never_activated_key(payment_intent_id),
        dumps(
            {
                "payment_intent": payment_intent_id,
                TRANSACTION_KEY_METADATA: named_key,
                "closed_by": closed_by,
            }
        ),
        named_key,
        payment_intent_id,
        top_up.transaction.userId,
        ATTEMPT_ID_METADATA,
        metadata.get(ATTEMPT_ID_METADATA),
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
