"""The account an address already belongs to when an admin saves a customer's
setup for it. The admin sees an account with only a password, and confirms it is
the customer's, before anything is saved.

A setup that waits needs no second look. Either no account signed in with the
address when it was saved, or the admin confirmed the one that did; and one
that comes to use the address later has to prove it first (``proven_email``).
"""

from datetime import datetime

from pydantic import BaseModel

from backend.data.db import query_raw_with_schema
from backend.util.exceptions import ConflictError

# Better Auth's providerId for an account's own password.
_PASSWORD = "credential"


class ExistingAccount(BaseModel):
    id: str
    created_at: datetime
    # Better Auth's provider ids: "credential" is a password.
    sign_in_methods: list[str]
    # None when no sign-in is on record; older ones aren't kept.
    last_signed_in_at: datetime | None

    @property
    def has_only_a_password(self) -> bool:
        return all(method == _PASSWORD for method in self.sign_in_methods)


async def account_to_confirm(
    email: str, confirmed_account_id: str | None
) -> ExistingAccount | None:
    """The account that signs in with *email*, in lowercase, when an admin has
    to confirm that it is the customer's and *confirmed_account_id* isn't it.

    Raises:
        ConflictError: more than one account does, in different capitals."""
    accounts = await query_raw_with_schema(_ACCOUNTS, email, model=ExistingAccount)
    if len(accounts) > 1:
        raise ConflictError(
            "More than one account signs in with this address, in different "
            "capitals, so nothing says which one is the customer's."
        )
    if not accounts or not accounts[0].has_only_a_password:
        return None
    return None if accounts[0].id == confirmed_account_id else accounts[0]


_ACCOUNTS = """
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
            WHERE event."userId" = account."id"
        ) AS last_signed_in_at
    FROM {schema_prefix}"UserAuthIdentity" account
    WHERE lower(account."email") = $1
"""
