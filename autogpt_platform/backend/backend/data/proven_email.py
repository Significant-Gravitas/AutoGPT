"""Whether an account has proved that an address is its own, for what is given
to whoever holds the address: a customer's setup (``org_customer_setup``), and
an invitation that makes someone an admin or a billing manager.

The address is the one the account signs in with. ``User.email`` is a copy of
it, so both must be that address, whatever their case. The sign-in identity
records the proof itself: Better Auth marks it verified when the emailed link
or code was used, and at a sign-up through a provider, such as Google, that
vouched for the address. Which providers are linked says nothing more, as the
address each one vouched for isn't kept. Mail to it must not have bounced.

``get_user_email_verification`` asks less, whether mail may go to the account
at all, and may answer from a cache; this is always read live, through a
transaction's client when its answer must hold there.
"""

from prisma import Prisma

from backend.data.db import query_raw_with_schema


def select_proven_emails(only: str) -> str:
    """A query for the accounts that proved their address, as ``user_id`` and
    ``email``, the address in lowercase. *only* is the condition on ``account``
    (the ``User`` row) that says which ones. It takes no other text: a value
    goes in as a parameter."""
    return f"""
        SELECT account."id" AS user_id, lower(account."email") AS email
        FROM {{schema_prefix}}"User" account
        JOIN {{schema_prefix}}"UserAuthIdentity" sign_in
            ON sign_in."id" = account."id"
        WHERE lower(sign_in."email") = lower(account."email")
          AND account."emailVerified"
          AND sign_in."emailVerified"
          AND ({only})
    """


async def has_proven_email(
    user_id: str, email: str, client: Prisma | None = None
) -> bool:
    """Whether *user_id* has proved that *email* is its own."""
    rows = await query_raw_with_schema(
        select_proven_emails(
            'account."id" = $1 AND lower(account."email") = lower($2)'
        ),
        user_id,
        email,
        client=client,
    )
    return bool(rows)


async def accounts_signing_in_with(emails: list[str]) -> dict[str, str]:
    """The account that signs in with each of *emails*, which are in lowercase,
    proved or not. One stored in lowercase itself comes before any other."""
    rows = await query_raw_with_schema(
        """
        SELECT "id", lower("email") AS email
        FROM {schema_prefix}"UserAuthIdentity"
        WHERE lower("email") = ANY($1::text[])
        ORDER BY "email" = lower("email")
        """,
        emails,
    )
    return {row["email"]: row["id"] for row in rows}


async def accounts_with_proven_email(user_ids: list[str]) -> set[str]:
    """Those of *user_ids* that have proved the address they sign in with."""
    if not user_ids:
        return set()
    rows = await query_raw_with_schema(
        select_proven_emails('account."id" = ANY($1::text[])'), user_ids
    )
    return {row["user_id"] for row in rows}
