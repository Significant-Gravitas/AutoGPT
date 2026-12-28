"""The organizations that go with an account stay its alone while erasure
changes them.

An organization goes with the account when nobody else is an active member
of it, as preflight finds it when the erasure starts (`preflight._orgs`). A
membership there can turn active after that: an invitation accepted, a
suspended member restored. So each step that changes what is in those
organizations does so only while they are still the account's alone: in
one transaction, it first takes the locks a membership change there takes,
in the order it takes them (`lock_org_member_tenancy_change`), and checks
that nobody but the account is active there (`hold_sole_orgs`). Work that
can't run in a transaction (stopping a member's work and runs, deleting
their memory and stored files, cancelling subscriptions) checks under the
same locks right before it (`check_sole_orgs`). Someone active again stops
the step before its next change, and the next run finds that the
organization no longer goes with the account. That check's locks go as it
returns, though, before the work it guards: a membership turned active in
that moment doesn't stop the work, which can't be undone, only the step
after it.
"""

from prisma import Prisma

from backend.data.account_erasure.models import ERASURE_TRANSACTION_TIMEOUT, Subject
from backend.data.db import query_raw_with_schema, transaction
from backend.data.tenancy import lock_live_org_membership_scopes


class MemberActiveAgainError(Exception):
    """An organization that was to go with the account has another active
    member since the erasure loaded the account: the step stopped before its
    next change there, and the next run finds that the organization no
    longer goes."""


# Everyone with a membership in an organization that goes with the account
# ($1), or in one of its teams. A change to theirs takes their lock before
# the organization's, and deleting the organizations deletes those rows.
_MEMBERS = """
    SELECT "orgId" AS organization_id, "userId" AS user_id
      FROM {schema_prefix}"OrgMember" WHERE "orgId" = ANY($1::text[])
    UNION
    SELECT t."orgId" AS organization_id, tm."userId" AS user_id
      FROM {schema_prefix}"TeamMember" tm
      JOIN {schema_prefix}"Team" t ON t."id" = tm."teamId"
     WHERE t."orgId" = ANY($1::text[])
"""
# Someone other than the account ($2) active in an organization that was to
# go with it ($1).
_ACTIVE_AGAIN = """
    SELECT m."orgId" FROM {schema_prefix}"OrgMember" m
     WHERE m."orgId" = ANY($1::text[]) AND m."status" = 'ACTIVE'
       AND m."userId" <> $2
     LIMIT 1
"""


async def hold_sole_orgs(tx: Prisma, subject: Subject) -> None:
    """Take, for the rest of *tx*, the locks a membership change in each
    organization that goes with the account takes, in its order: each
    member's, then the organization's. Then check that nobody but the account
    is active in any of them. Raises `MemberActiveAgainError`, which rolls
    *tx* back, if someone is.

    A member's lock comes first because a change holding it waits for the
    organization's: holding the organization's, the step would wait for that
    change in turn as it deleted the member's row (the trigger takes their
    lock), and one of the two would fail on the deadlock."""
    organization_ids = sorted(subject.sole_org_ids)
    if not organization_ids:
        return
    members = await query_raw_with_schema(_MEMBERS, organization_ids, client=tx)
    for organization_id in organization_ids:
        await lock_live_org_membership_scopes(
            tx,
            organization_id,
            [m["user_id"] for m in members if m["organization_id"] == organization_id],
        )
    if await query_raw_with_schema(
        _ACTIVE_AGAIN, organization_ids, subject.user_id, client=tx
    ):
        raise MemberActiveAgainError()


async def check_sole_orgs(subject: Subject) -> None:
    """`hold_sole_orgs` on its own, right before work that can't run in one
    transaction: the locks go as it returns."""
    if not subject.sole_org_ids:
        return
    async with transaction(timeout=ERASURE_TRANSACTION_TIMEOUT) as tx:
        await hold_sole_orgs(tx, subject)
