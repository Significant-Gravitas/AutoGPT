"""The account an address already belongs to when an admin saves a customer's
setup for it. The admin sees that account, however it signs in, and confirms it is
the customer's, before anything is saved: the plan and the credits go to it at once.

A setup that waits needs no second look. Either no account signed in with the
address when it was saved, or the admin confirmed the one that did; and one
that comes to use the address later has to prove it first (``proven_email``).
"""

from datetime import datetime

from prisma import Prisma
from pydantic import BaseModel, Field

from backend.data.db import query_raw_with_schema
from backend.data.setup_refusals import SetupConflictError


class ExistingAccount(BaseModel):
    id: str
    created_at: datetime
    # Better Auth's provider ids: "credential" is a password.
    sign_in_methods: list[str]
    # None when no sign-in is on record; older ones aren't kept.
    last_signed_in_at: datetime | None
    email_now: str | None = Field(
        default=None,
        description="The address it signs in with, when it has claimed the setup and "
        "that isn't the setup's any more.",
    )

    def is_to_be_confirmed(self, confirmed_account_id: str | None) -> bool:
        """Whether an admin, who confirmed *confirmed_account_id* if any, has to
        confirm that this account is the customer's."""
        return self.id != confirmed_account_id


async def account_signing_in_with(email: str) -> ExistingAccount | None:
    """The account that signs in with *email*, in lowercase.

    Raises:
        ConflictError: more than one account does, in different capitals."""
    accounts = await query_raw_with_schema(_ACCOUNTS, email, model=ExistingAccount)
    if len(accounts) > 1:
        raise SetupConflictError(
            "More than one account signs in with this address, in different "
            "capitals, so nothing says which one is the customer's.",
            "several_accounts",
        )
    return accounts[0] if accounts else None


async def account_that_claimed(user_id: str, email: str) -> ExistingAccount | None:
    """The account a setup for *email* belongs to since they signed in, whatever
    address it uses now. None when it has no sign-in any more."""
    accounts = await query_raw_with_schema(
        _ACCOUNT_BY_ID, user_id, email, model=ExistingAccount
    )
    return accounts[0] if accounts else None


async def refuse_another_account(
    tx: Prisma, email: str, account: ExistingAccount | None
) -> None:
    """Save nothing when *account*, which the admin saw, no longer signs in with
    *email*. Read by its id, as the caller holds its lock and a sign-in may be
    waiting. With no account there is none to compare: one that comes to use the
    address has to prove it first."""
    if account is None:
        return
    if not await query_raw_with_schema(
        _STILL_SIGNS_IN_WITH, account.id, email, client=tx
    ):
        raise SetupConflictError(
            "The account that signs in with this address changed meanwhile, so "
            "nothing was saved. Save it again to check the account it is now.",
            "account_changed",
        )


_STILL_SIGNS_IN_WITH = """
    SELECT 1 FROM {schema_prefix}"UserAuthIdentity"
    WHERE "id" = $1 AND lower("email") = $2
"""

_ACCOUNT = """
    SELECT account."id", account."createdAt" AS created_at,
        ARRAY(
            SELECT DISTINCT linked."providerId"
            FROM {schema_prefix}"UserAuthAccount" linked
            WHERE linked."userId" = account."id"
            ORDER BY linked."providerId"
        ) AS sign_in_methods,
        (
            SELECT max(event."createdAt")
            FROM {schema_prefix}"UserAuthIPEvent" event
            WHERE event."userId" = account."id" AND event."kind" = 'SIGN_IN'
        ) AS last_signed_in_at,
        {email_now} AS email_now
    FROM {schema_prefix}"UserAuthIdentity" account
"""
_ACCOUNTS = (
    _ACCOUNT.replace("{email_now}", "NULL") + """WHERE lower(account."email") = $1"""
)
_ACCOUNT_BY_ID = (
    _ACCOUNT.replace("{email_now}", """NULLIF(lower(account."email"), $2)""")
    + """WHERE account."id" = $1"""
)
