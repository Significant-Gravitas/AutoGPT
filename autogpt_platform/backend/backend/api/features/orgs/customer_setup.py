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
    is_held_back,
    lock_setup,
    same_name,
    setup_to_take,
)
from backend.data.org_migration import _resolve_unique_slug, _sanitize_slug
from backend.data.org_plan import forget_org_plan
from backend.data.org_plan_admin import lock_org_plan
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
    owner_id: str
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
    if await setup_to_take(user_id) is None or await is_user_refused(user_id):
        return None
    claimed, applied = await _apply(user_id)
    if claimed or applied is not None:
        await forget_org_access_best_effort(user_id)
    if applied is not None:
        forget_org_plan(applied.org_id)
        await forget_members_best_effort([applied.org_id])
    return applied


async def _apply(user_id: str) -> tuple[bool, AppliedSetup | None]:
    for _ in range(_SLUG_ATTEMPTS - 1):
        try:
            return await _apply_once(user_id)
        except UniqueViolationError:
            logger.info(f"The slug picked for user {user_id}'s organization was taken")
    return await _apply_once(user_id)


async def _free_slug(tx: Prisma, name: str) -> str:
    # A name with no Latin letter or digit leaves nothing for a slug.
    if re.search("[a-z0-9]", name.lower()) is None:
        name = "team"
    return await _resolve_unique_slug(_sanitize_slug(name), client=tx)


async def _apply_once(user_id: str) -> tuple[bool, AppliedSetup | None]:
    """Whether this gave them access, and where the setup went, if anywhere."""
    async with transaction() as tx:
        await lock_account_orgs(tx, user_id)
        setup = await lock_setup(tx, user_id)
        # Nobody is given an organization whose plan is already over; an admin
        # sets a later last day, or cancels it.
        if setup is None or is_held_back(setup):
            return False, None
        orgs = await owned_team_orgs(user_id, client=tx)
        if name_is_taken(orgs, setup.organizationName):
            return False, None
        theirs = org_to_fill(orgs, setup.organizationName)
        if theirs is not None and not await _still_takes_a_setup(tx, theirs):
            return False, None
        claimed = await claim_setup(tx, setup, user_id)
        if theirs is not None:
            org_id = theirs.id
        elif setup.organizationName is not None:
            await check_membership_count(tx, user_id)
            slug = await _free_slug(tx, setup.organizationName)
            org = await write_team_org(tx, setup.organizationName, slug, user_id)
            org_id = org.id
        else:
            return claimed, None
        created = theirs is None
        await apply_setup(tx, setup, org_id, user_id, created=created)
        return claimed, AppliedSetup(org_id=org_id, created=created)


async def _still_takes_a_setup(tx: Prisma, org: OwnedOrg) -> bool:
    """Whether *org* has no plan, read again once nobody else can give it one:
    an admin may just have set it by hand. The setup then waits, untouched."""
    await lock_org_plan(tx, org.id)
    return any(
        now.id == org.id and now.takes_a_setup
        for now in await owned_team_orgs(org.owner_id, client=tx)
    )


async def owned_team_orgs(user_id: str, client: Prisma | None = None) -> list[OwnedOrg]:
    """The live team organizations *user_id* owns, oldest first."""
    return await owned_team_orgs_of([user_id], client=client)


async def owned_team_orgs_of(
    user_ids: list[str], client: Prisma | None = None
) -> list[OwnedOrg]:
    """:func:`owned_team_orgs` of several accounts, by ``owner_id``."""
    return await query_raw_with_schema(
        _OWNED_TEAM_ORGS, user_ids, model=OwnedOrg, client=client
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


def name_is_taken(orgs: list[OwnedOrg], name: str | None) -> bool:
    """Whether the account has an organization called *name* that a setup can't
    go on. Another of that name would be a surprise, so an admin decides."""
    return (
        name is not None
        and org_to_fill(orgs, name) is None
        and any(same_name(org.name, name) for org in orgs)
    )


_OWNED_TEAM_ORGS = """
    SELECT o."id", owner."userId" AS owner_id, o."name",
        o."bootstrapUserId" IS NOT DISTINCT FROM owner."userId" AS created_by_owner,
        plan."planTier" IS NOT NULL AS has_plan
    FROM {schema_prefix}"Organization" o
    JOIN {schema_prefix}"OrgMember" owner ON owner."orgId" = o."id"
    LEFT JOIN {schema_prefix}"OrganizationSubscription" plan
        ON plan."organizationId" = o."id"
    WHERE owner."userId" = ANY($1::text[])
      AND owner."isOwner" = true
      AND owner."status" = 'ACTIVE'
      AND o."isPersonal" = false
      AND o."archivedAt" IS NULL
      AND o."deletedAt" IS NULL
    ORDER BY owner."joinedAt", o."id"
"""
