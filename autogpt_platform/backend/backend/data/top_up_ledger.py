"""The ledger write that closes a paid top-up without credits when a
chargeback took the whole payment before its credits were ever activated, and
the check for one closed that way; and the mark on a top-up that charged
nothing.

A run or chat reuses its automatic top-up key once an earlier top-up is
activated or closed, so a key can name a later top-up by the time a write for
an earlier payment lands. The close is one conditional statement that matches
only the row of the attempt the payment names, as the activation is
(`UserCreditBase._enable_transaction`), so a later top-up is never touched.

`backend.data.credit` imports this module, so it must not import that one.
"""

import logging
from datetime import datetime

from prisma.models import CreditTransaction

from backend.data.db import execute_raw_with_schema, query_raw_with_schema
from backend.data.stripe_client import stripe_dict
from backend.data.top_up_payment import (
    ATTEMPT_ID_METADATA,
    NOT_CHARGED_METADATA,
    TRANSACTION_KEY_METADATA,
    UnactivatedTopUp,
    never_activated_key,
)
from backend.util.json import dumps

logger = logging.getLogger(__name__)


async def database_time() -> datetime:
    """Now, by the clock that dates the ledger's rows."""
    [row] = await query_raw_with_schema(
        "SELECT to_char(clock_timestamp() AT TIME ZONE 'UTC',"
        " 'YYYY-MM-DD\"T\"HH24:MI:SS.USZ') AS now"
    )
    return datetime.fromisoformat(row["now"])


async def close_unactivated_top_up(top_up: UnactivatedTopUp, closed_by: str) -> bool:
    """Close *top_up* without credits, as *closed_by* (a dispute or refund)
    leaves it: re-keyed to `never_activated_key`, so nothing can activate it.
    It matches the attempt the payment names, under the key the payment
    names. False when it was activated first: then it is no longer inactive,
    which this checks again after waiting for the activation."""
    payment_intent_id = str(top_up.payment_intent.id)
    metadata = stripe_dict(top_up.payment_intent.metadata)
    named_key = metadata.get(TRANSACTION_KEY_METADATA)
    closed = await execute_raw_with_schema(
        """
        UPDATE {schema_prefix}"CreditTransaction"
        SET "transactionKey" = $1, "metadata" = $2::jsonb
        WHERE "transactionKey" = $3 AND "userId" = $4
          AND "isActive" = false AND "type" = 'TOP_UP'
          AND "metadata"->>($5::text) = $6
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
        top_up.transaction.userId,
        ATTEMPT_ID_METADATA,
        metadata.get(ATTEMPT_ID_METADATA),
    )
    return closed > 0


async def mark_not_charged(transaction_key: str, user_id: str, attempt_id: str) -> None:
    """Mark the inactive top-up *attempt_id* wrote under *transaction_key* as
    one that charged nothing (`NOT_CHARGED_METADATA`): every card declined, or
    there was none. The reconciliation job leaves it, and its key stays taken,
    so the run or chat doesn't try a declined card again. Best effort: left
    unmarked, it is only looked at in vain."""
    try:
        await execute_raw_with_schema(
            """
            UPDATE {schema_prefix}"CreditTransaction"
            SET "metadata" = "metadata" || jsonb_build_object($3::text, true)
            WHERE "transactionKey" = $1 AND "userId" = $2
              AND "isActive" = false AND "type" = 'TOP_UP'
              AND "metadata"->>($4::text) = $5
            """,
            transaction_key,
            user_id,
            NOT_CHARGED_METADATA,
            ATTEMPT_ID_METADATA,
            attempt_id,
        )
    except Exception:
        logger.warning(
            f"Top-up {transaction_key} not marked as charging nothing", exc_info=True
        )


async def closed_without_credits(payment_intent_id: str) -> bool:
    """Whether the top-up *payment_intent_id* paid for was closed without
    credits (`close_unactivated_top_up`). The key holds the payment's id, which
    is Stripe's alone, so it names that one top-up."""
    closed = await CreditTransaction.prisma().find_first(
        where={"transactionKey": never_activated_key(payment_intent_id)}
    )
    return closed is not None
