"""Which inactive top-ups the reconciliation job looks at, and in what order
(`backend.data.top_up_reconciliation`): those a payment may have paid for.

Left out: Checkout's, which its own webhooks finish; one closed without
credits; one that charged nothing (`NOT_CHARGED_METADATA`), whose card was
declined or missing; and one written before top-ups carried an attempt id,
which no payment can be matched to (`paid_for`)."""

from datetime import datetime

from prisma.models import CreditTransaction
from pydantic import BaseModel

from backend.data.db import query_raw_with_schema
from backend.data.top_up_payment import (
    ATTEMPT_ID_METADATA,
    NEVER_ACTIVATED_KEY_PREFIX,
    NOT_CHARGED_METADATA,
)
from backend.data.top_up_reconciliation_run import RunPosition

# A top-up still in progress writes its transaction before its charge, so a
# transaction younger than this may be one whose charge has not been answered.
GRACE_MINUTES = 10
# An inactive transaction older than this is left alone: one whose charge was
# never answered stays inactive for good, and every run would ask Stripe
# about it again.
WINDOW_DAYS = 30

# A candidate, $1 to $5 being `_window_and_marks`. The type and the activity
# are literals, as the partial index the job's scan uses states them
# ("CreditTransaction_inactive_top_up_createdAt_idx"): a generic plan, which a
# reused prepared statement gets, can use the index only then.
_CANDIDATE = """
    "type" = 'TOP_UP'
    AND "isActive" = false
    AND "amount" > 0
    AND "createdAt" >= ($1::timestamptz AT TIME ZONE 'UTC')
    AND "createdAt" <= ($2::timestamptz AT TIME ZONE 'UTC')
    AND NOT starts_with("transactionKey", 'cs_')
    AND NOT starts_with("transactionKey", $3)
    AND "metadata"->>($4::text) IS NOT NULL
    AND "metadata"->>($5::text) IS NULL
"""
_USERS_NEWEST_FIRST = (
    """
    SELECT "userId" AS user_id,
           to_char(MAX("createdAt"), 'YYYY-MM-DD"T"HH24:MI:SS.US') AS newest
    FROM {schema_prefix}"CreditTransaction"
    WHERE"""
    + _CANDIDATE
    + """
    GROUP BY "userId"
    ORDER BY MAX("createdAt") DESC, "userId" COLLATE "C" DESC
    """
)
_CANDIDATES_OF = (
    """
    SELECT * FROM {schema_prefix}"CreditTransaction"
    WHERE "userId" = $6 AND"""
    + _CANDIDATE
    + """
    ORDER BY "createdAt" ASC
    """
)


class Window(BaseModel):
    """The candidates' creation times: past the grace, inside the window."""

    since: datetime
    until: datetime


async def users_newest_first(window: Window) -> list[RunPosition]:
    """The users with candidates in *window*, newest candidate first, then by
    id."""
    rows = await query_raw_with_schema(_USERS_NEWEST_FIRST, *_window_and_marks(window))
    return [
        RunPosition(newest=str(row["newest"]), user_id=str(row["user_id"]))
        for row in rows
    ]


async def candidates_of(user_id: str, window: Window) -> list[CreditTransaction]:
    """*user_id*'s candidates in *window*, oldest first."""
    return await query_raw_with_schema(
        _CANDIDATES_OF, *_window_and_marks(window), user_id, model=CreditTransaction
    )


def _window_and_marks(window: Window) -> tuple[datetime, datetime, str, str, str]:
    return (
        window.since,
        window.until,
        NEVER_ACTIVATED_KEY_PREFIX,
        ATTEMPT_ID_METADATA,
        NOT_CHARGED_METADATA,
    )
