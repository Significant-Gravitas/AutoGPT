"""Which inactive top-ups the reconciliation job looks at, and in what order
(`backend.data.top_up_reconciliation`)."""

from datetime import datetime

from prisma.enums import CreditTransactionType
from prisma.models import CreditTransaction
from pydantic import BaseModel

from backend.data.db import query_raw_with_schema
from backend.data.top_up_payment import NEVER_ACTIVATED_KEY_PREFIX
from backend.data.top_up_reconciliation_run import RunPosition

# A top-up still in progress writes its transaction before its charge, so a
# transaction younger than this may be one whose charge has not been answered.
GRACE_MINUTES = 10
# An inactive transaction older than this is left alone: a declined card's
# stays inactive for good, and every run would ask Stripe about it again.
WINDOW_DAYS = 30


class Window(BaseModel):
    """The candidates' creation times: past the grace, inside the window."""

    since: datetime
    until: datetime


async def users_newest_first(window: Window) -> list[RunPosition]:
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


async def candidates_of(user_id: str, window: Window) -> list[CreditTransaction]:
    """*user_id*'s inactive top-ups in *window*, as `users_newest_first`'s."""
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
