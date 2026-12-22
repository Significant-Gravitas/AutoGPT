"""Applying a customer's waiting setup (``backend.data.org_customer_setup``)
outside the creation of an organization: when they sign in, and at once when
an admin saves one for someone who already has an account.

The account gets organization access. Then the setup goes on the one team
organization they created and still own that has no plan, so a buyer who got
stuck there is unstuck; or on a new one, when it names another; or it waits for
them to create theirs. An organization with a plan is never touched, ended and
canceled plans included, nor is one that someone else created and handed over.
"""

import logging
import re

from prisma import Prisma
from prisma.errors import UniqueViolationError
from pydantic import BaseModel

from backend.data.db import query_raw_with_schema, transaction
from backend.data.org_access import forget_org_access_best_effort
from backend.data.org_customer_setup import (
    AppliedSetup,
    apply_setup,
    claim_setup,
    has_ended,
    lock_setup,
    same_name,
    setup_to_take,
)
from backend.data.org_migration import _resolve_unique_slug, _sanitize_slug
from backend.data.org_plan import forget_org_plan
from backend.data.organization_access import (
    forget_members_best_effort,
    lock_account_orgs,
)
from backend.data.user import is_user_refused

from .db import check_membership_count, write_team_org
from .rollout import organizations_forced_off

logger = logging.getLogger(__name__)

_SLUG_ATTEMPTS = 3


class OwnedOrg(BaseModel):
    """A live team organization an account owns."""

    id: str
    name: str
    created_by_owner: bool
    # A canceled or ended one counts, and so does a tier this version of the
    # code doesn't know.
    has_plan: bool

    @property
    def takes_a_setup(self) -> bool:
        return self.created_by_owner and not self.has_plan


async def apply_customer_setup_at_sign_in(user_id: str) -> None:
    """:func:`apply_customer_setup`, never failing the sign-in: a setup that
    couldn't be applied is left whole, and the next sign-in tries again."""
    try:
        await apply_customer_setup(user_id)
    except Exception:
        logger.exception(f"Customer setup of user {user_id} not applied at sign-in")


async def apply_customer_setup(user_id: str) -> AppliedSetup | None:
    """Do what can be done now with the setup waiting for *user_id*. None when
    none waits, or it still does."""
    if organizations_forced_off():
        return None
    waiting = await setup_to_take(user_id)
    if waiting is None or await is_user_refused(user_id):
        return None
    applied = await _apply(user_id, waiting.organizationName)
    await forget_org_access_best_effort(user_id)
    if applied is not None:
        forget_org_plan(applied.org_id)
        await forget_members_best_effort([applied.org_id])
    return applied


async def _apply(user_id: str, name: str | None) -> AppliedSetup | None:
    for _ in range(_SLUG_ATTEMPTS - 1):
        try:
            return await _apply_once(user_id, await _free_slug(name))
        except UniqueViolationError:
            logger.info(f"The slug picked for user {user_id}'s organization was taken")
    return await _apply_once(user_id, await _free_slug(name))


async def _free_slug(name: str | None) -> str:
    # A name with no Latin letter or digit leaves nothing for a slug.
    if name is None or re.search("[a-z0-9]", name.lower()) is None:
        name = "team"
    return await _resolve_unique_slug(_sanitize_slug(name))


async def _apply_once(user_id: str, slug: str) -> AppliedSetup | None:
    async with transaction() as tx:
        await lock_account_orgs(tx, user_id)
        setup = await lock_setup(tx, user_id)
        # Nobody is given an organization whose plan is already over; an admin
        # sets a later last day, or cancels it.
        if setup is None or has_ended(setup):
            return None
        await claim_setup(tx, setup, user_id)
        theirs = org_to_fill(
            await owned_team_orgs(user_id, client=tx), setup.organizationName
        )
        if theirs is not None:
            org_id = theirs.id
        elif setup.organizationName is not None:
            await check_membership_count(tx, user_id)
            org = await write_team_org(tx, setup.organizationName, slug, user_id)
            org_id = org.id
        else:
            return None
        created = theirs is None
        await apply_setup(tx, setup, org_id, user_id, created=created)
        return AppliedSetup(org_id=org_id, created=created)


async def owned_team_orgs(user_id: str, client: Prisma | None = None) -> list[OwnedOrg]:
    """The live team organizations *user_id* owns, oldest first."""
    return await query_raw_with_schema(
        _OWNED_TEAM_ORGS, user_id, model=OwnedOrg, client=client
    )


def org_to_fill(orgs: list[OwnedOrg], name: str | None) -> OwnedOrg | None:
    """Which of an account's *orgs* a setup goes on: the only one they created
    that has no plan and, when the setup names one, is called that. None when
    there is none, or several and nothing says which."""
    fitting = [
        org
        for org in orgs
        if org.takes_a_setup and (name is None or same_name(org.name, name))
    ]
    return fitting[0] if len(fitting) == 1 else None


_OWNED_TEAM_ORGS = """
    SELECT o."id", o."name",
        o."bootstrapUserId" IS NOT DISTINCT FROM $1 AS created_by_owner,
        plan."planTier" IS NOT NULL AS has_plan
    FROM {schema_prefix}"Organization" o
    JOIN {schema_prefix}"OrgMember" owner ON owner."orgId" = o."id"
    LEFT JOIN {schema_prefix}"OrganizationSubscription" plan
        ON plan."organizationId" = o."id"
    WHERE owner."userId" = $1
      AND owner."isOwner" = true
      AND owner."status" = 'ACTIVE'
      AND o."isPersonal" = false
      AND o."archivedAt" IS NULL
      AND o."deletedAt" IS NULL
    ORDER BY owner."joinedAt", o."id"
"""
