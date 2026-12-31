"""Taking away the organizations a customer's setup gave an account, when the setup is
taken back: only if nothing else needs them (``org_access`` holds the plain switch).

It asks whether a setup's plan has ended, which the modules that decide who sees
organizations know nothing about, so it stands beside them.
"""

import logging
from datetime import datetime
from typing import Literal

from prisma import Prisma
from prisma.models import OrgAccessGrant, OrgCustomerSetup, User
from pydantic import BaseModel, Field

from backend.data.customer_setup_owner import (
    IS_SETUP_FOR_UNPROVED_ADDRESS,
    IS_SETUP_OF_ACCOUNT,
)
from backend.data.db import query_raw_with_schema, transaction
from backend.data.org_access import (
    OrgAccessStatus,
    forget_access_and_members,
    get_org_access_status,
    switch_off,
)
from backend.data.org_plan import end_has_passed
from backend.data.organization_access import (
    is_or_was_owned,
    lock_account_orgs,
    owns_another_org,
)
from backend.util.exceptions import NotFoundError

logger = logging.getLogger(__name__)

KeptBecause = Literal[
    # They own another team organization. An archived one counts, a deleted one doesn't.
    "other_organization",
    # A customer's setup waits for them, whatever became of its address, or for the
    # address they sign in with. Not one that was stopped or whose last day has passed.
    "setup_waiting",
    # An admin turned it on by hand, also when a setup had given it before.
    "turned_on_by_admin",
]


class OrgAccessTakenBack(BaseModel):
    outcome: Literal["turned_off", "kept", "was_off"] = Field(
        description="`was_off`: the account had no access of its own, and nothing "
        "changed. An organization of theirs that was turned on by itself is still on, "
        "as `status` says, and has its own switch."
    )
    kept_because: list[KeptBecause] = Field(
        description="Everything that still needs it. Empty unless it was kept."
    )
    status: OrgAccessStatus


class _Setup(BaseModel):
    id: str
    # Theirs already, rather than for an address they haven't proved.
    is_own: bool
    access_revoked: bool
    ends_at: datetime | None

    @property
    def may_be_applied(self) -> bool:
        return not self.access_revoked and not end_has_passed(self.ends_at)


async def take_back_org_access(
    user_id: str, org_id: str, admin_user_id: str
) -> OrgAccessTakenBack:
    """``revoke_org_access`` for an account that had organizations for the sake of
    *org_id* alone. With anything else that needs them, nothing changes, *org_id*
    included. Decided under the account's lock, which starting an organization, saving
    a setup for the account and turning it on take too.

    Raises:
        NotFoundError: there is no such account, or *org_id* isn't theirs. One of
            theirs that was deleted meanwhile is.
    """
    if await User.prisma().find_unique(where={"id": user_id}) is None:
        raise NotFoundError(f"User #{user_id} not found")
    async with transaction() as tx:
        await lock_account_orgs(tx, user_id)
        if not await is_or_was_owned(tx, user_id, org_id):
            raise NotFoundError(f"User #{user_id} owns no organization #{org_id}")
        grant = await OrgAccessGrant.prisma(tx).find_unique(where={"userId": user_id})
        setups = await query_raw_with_schema(_SETUPS, user_id, model=_Setup, client=tx)
        needed = await _still_needed(tx, grant, setups, org_id) if grant else []
        switched: list[str] | None = None
        if grant and not needed:
            switched = await switch_off(tx, user_id, admin_user_id)
            await _stop(tx, setups)
    if switched is not None:
        await forget_access_and_members(user_id, switched)
        logger.info(f"Admin {admin_user_id} took organizations back from {user_id}")
    return OrgAccessTakenBack(
        outcome=(
            "turned_off" if switched is not None else "kept" if needed else "was_off"
        ),
        kept_because=needed,
        status=await get_org_access_status(user_id),
    )


async def _still_needed(
    tx: Prisma, grant: OrgAccessGrant, setups: list[_Setup], org_id: str
) -> list[KeptBecause]:
    """What *grant* is for besides *org_id*."""
    needed: list[KeptBecause] = []
    if await owns_another_org(tx, grant.userId, org_id):
        needed.append("other_organization")
    # One that was stopped or has ended gives nothing until staff save it again, which
    # gives the access again too.
    if any(setup.may_be_applied for setup in setups):
        needed.append("setup_waiting")
    if not grant.fromSetup:
        needed.append("turned_on_by_admin")
    return needed


async def _stop(tx: Prisma, setups: list[_Setup]) -> None:
    """Stop the account's own, as the plain switch does, so that no sign-in turns it on
    again. Only what the decision has seen: an address that changes meanwhile can bring
    the account another one, which nobody has decided about."""
    await OrgCustomerSetup.prisma(tx).update_many(
        where={"id": {"in": [setup.id for setup in setups if setup.is_own]}},
        data={"accessRevoked": True, "gaveAccess": False},
    )


_SETUPS = f"""
    SELECT "id", {IS_SETUP_OF_ACCOUNT} IS TRUE AS is_own,
        "accessRevoked" AS access_revoked, "endsAt" AS ends_at
    FROM {{schema_prefix}}"OrgCustomerSetup"
    WHERE {IS_SETUP_OF_ACCOUNT} OR {IS_SETUP_FOR_UNPROVED_ADDRESS}
"""
