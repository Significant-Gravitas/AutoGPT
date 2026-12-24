"""Applying a customer's waiting setup (``backend.data.org_customer_setup``)
outside the creation of an organization: when they sign in, and at once when
an admin saves one for someone who already has an account.

The account gets organization access. Then the setup goes where the admin chose
(``customer_setup_destination``): on a team organization they created that has
no plan, so a buyer who got stuck there is unstuck; on a new one; or on the one
they create, which it waits for. An organization with a plan is never touched,
ended and canceled plans included, nor is one that someone else created and
handed over.
"""

import logging
import re

from prisma import Prisma
from prisma.errors import UniqueViolationError

from backend.data.db import transaction
from backend.data.org_access import forget_org_access_best_effort
from backend.data.org_customer_setup import (
    AppliedSetup,
    apply_setup,
    claim_setup,
    is_held_back,
    lock_setup,
    setup_to_take,
)
from backend.data.org_migration import _resolve_unique_slug, _sanitize_slug
from backend.data.org_plan import forget_org_plan
from backend.data.org_plan_admin import lock_org_plan
from backend.data.organization_access import (
    forget_members_best_effort,
    lock_account_orgs,
)
from backend.data.tenancy import lock_live_org_scope
from backend.data.user import is_user_refused

from .customer_setup_destination import (
    Destination,
    OwnedOrg,
    owned_team_orgs,
    place_of,
)
from .db import check_membership_count, write_team_org
from .rollout import organizations_forced_off

logger = logging.getLogger(__name__)

_SLUG_ATTEMPTS = 3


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
        if setup is None or is_held_back(setup):
            return False, None
        orgs = await owned_team_orgs(user_id, client=tx)
        place = place_of(orgs, Destination.of(setup))
        if place.kind == "on_the_one_they_create":
            return await claim_setup(tx, setup, user_id), None
        if place.org is not None:
            if not await _still_takes_a_setup(tx, place.org):
                return False, None
            org_id = place.org.id
        elif place.kind == "on_a_new_one" and setup.organizationName is not None:
            org_id = await _create_org(tx, setup.organizationName, user_id)
        else:
            return False, None
        # After the organization is written: its membership locks the account's
        # row, which the grant only shares, and a share can't always be raised.
        claimed = await claim_setup(tx, setup, user_id)
        return claimed, await apply_setup(
            tx, setup, org_id, user_id, created=place.org is None
        )


async def _create_org(tx: Prisma, name: str, user_id: str) -> str:
    await check_membership_count(tx, user_id)
    slug = await _free_slug(tx, name)
    return (await write_team_org(tx, name, slug, user_id)).id


async def _still_takes_a_setup(tx: Prisma, org: OwnedOrg) -> bool:
    """Whether *org* still has no plan and is theirs, read again once nobody can
    delete it, change its members or give it a plan: an admin may just have set
    one by hand. The setup then waits, untouched."""
    await lock_live_org_scope(tx, org.id)
    await lock_org_plan(tx, org.id)
    return any(
        now.id == org.id and now.takes_a_setup
        for now in await owned_team_orgs(org.owner_id, client=tx)
    )
