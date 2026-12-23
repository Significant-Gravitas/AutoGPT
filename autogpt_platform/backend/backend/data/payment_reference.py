"""The payment reference, such as an invoice number, that credits are added
for: by hand (``org_plan_admin``) or with a customer's setup
(``org_customer_setup``). Each adds its credits once, to one organization.

It is kept and shown as an admin typed it, and compared by its
:func:`reference_key`.
"""

import unicodedata

import regex
from prisma import Prisma
from prisma.models import Organization, OrgCreditTransaction, OrgCustomerSetup

from backend.data.db import query_raw_with_schema

CREDIT_AUDIT_ENTITY = "OrgCreditGrant"

# Every character that Unicode says to show nothing for, whatever its category:
# zero-width ones, joiners, fillers and variation selectors.
_UNSEEN = regex.compile(r"\p{Default_Ignorable_Code_Point}")


def reference_key(reference: str) -> str:
    """What makes two references the same one: the text without its spaces,
    unseen characters and capitals."""
    plain = unicodedata.normalize("NFKC", _UNSEEN.sub("", reference))
    plain = unicodedata.normalize("NFKC", plain.casefold())
    return "".join(c for c in plain if unicodedata.category(c)[0] not in "ZC")


def typed_reference(reference: str) -> str:
    """*reference* as it is kept.

    Raises:
        ValueError: there is nothing in it to compare."""
    if not reference_key(reference):
        raise ValueError("The payment reference is empty")
    return reference.strip()


def grant_key(reference: str) -> str:
    """The ledger's key for the credits of *reference*."""
    return f"admin-grant:{reference}"


async def credited_org(tx: Prisma, reference: str) -> Organization | None:
    """The organization a payment reference has added credits to, if any. Held
    still until *tx* ends: whoever saves or uses the reference asks this first,
    so two at once can't both find it unused."""
    key = reference_key(reference)
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"credit-reference:{key}",
    )
    grant = await OrgCreditTransaction.prisma(tx).find_first(
        where={"transactionKey": grant_key(reference)}, include={"Org": True}
    )
    if grant is not None:
        return grant.Org
    # Typed another way. Every grant wrote an audit entry with its reference,
    # and those are few and indexed, unlike the ledger's rows.
    granted = await query_raw_with_schema(
        """
        SELECT "entityId" AS org_id, "afterJson"->>'reference' AS reference
        FROM {schema_prefix}"AuditLog"
        WHERE "entityType" = $1
        """,
        CREDIT_AUDIT_ENTITY,
        client=tx,
    )
    for row in granted:
        if reference_key(row["reference"] or "") == key:
            return await Organization.prisma(tx).find_unique(
                where={"id": row["org_id"]}
            )
    return None


async def setup_with_reference(
    tx: Prisma, reference: str, except_email: str | None = None
) -> OrgCustomerSetup | None:
    """The waiting setup that adds the credits of *reference*, if any, leaving
    out the one for *except_email*. After :func:`credited_org`."""
    key = reference_key(reference)
    waiting = await OrgCustomerSetup.prisma(tx).find_many(
        where={"NOT": [{"creditReference": None}]}
    )
    return next(
        (
            setup
            for setup in waiting
            if setup.email != except_email
            and reference_key(setup.creditReference or "") == key
        ),
        None,
    )
