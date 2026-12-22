"""What an admin set up for a customer, waiting for the customer.

Sales sells a team plan to a buyer. An admin saves everything about it once,
under the buyer's email: tier, seats, last day, credits, and perhaps the
organization's name (``OrgCustomerSetup``). The buyer needn't have an account
yet. The setup is put on their team organization as a whole, in one
transaction, so they never hold an organization without its plan:

- in the transaction that creates the organization, or converts their personal
  one (:func:`fill_new_org`);
- or when they sign in, which gives them organization access and, when the
  setup names an organization, creates it (``orgs/customer_setup.py``).

A setup carries paid value, so only an account that has proved the address is
its own takes it (:func:`setup_to_take`): the rule for an invitation that
makes someone an admin. It is applied once: the row is locked while it is
applied, and deleted in the same transaction. No row means nothing waits, and
no email is kept after that. The ``AuditLog`` rows of each step name the setup
and the account by id, never by email.
"""

import logging
from datetime import datetime, timezone
from typing import Any

import prisma.types
from prisma import Prisma
from prisma.models import AuditLog, OrgCustomerSetup
from pydantic import Field, model_validator

from backend.copilot.rate_limit import SubscriptionTier
from backend.data.db import query_raw_with_schema
from backend.data.org_access import add_grant
from backend.data.org_plan_admin import (
    OrgPlanInput,
    OrgPlanTerms,
    add_org_credits,
    write_org_plan,
)
from backend.data.organization_access import enable_for_owner
from backend.data.user import get_user_email_verification
from backend.util.json import SafeJson
from backend.util.text_limits import MAX_NAME_LENGTH

logger = logging.getLogger(__name__)

AUDIT_ENTITY = "OrgCustomerSetup"


class CustomerSetupTerms(OrgPlanTerms):
    """What a setup gives the customer's team organization."""

    credits: int | None = Field(
        default=None, gt=0, le=100_000_000, description="Credits to add (100 = $1)."
    )
    credit_reference: str | None = Field(
        default=None,
        max_length=200,
        description="The payment the credits are for; one reference adds once.",
    )
    organization_name: str | None = Field(
        default=None,
        max_length=MAX_NAME_LENGTH,
        description="Create the organization for them; none waits for them to.",
    )

    @model_validator(mode="after")
    def _whole(self) -> "CustomerSetupTerms":
        self.note = (self.note or "").strip() or None
        self.credit_reference = (self.credit_reference or "").strip() or None
        self.organization_name = (self.organization_name or "").strip() or None
        if (self.credits is None) != (self.credit_reference is None):
            raise ValueError("Give credits and their payment reference together")
        return self

    def columns(self) -> dict[str, Any]:
        return {
            "planTier": self.tier.value,
            "seats": self.seats,
            "endsAt": self.ends_at,
            "note": self.note,
            "credits": self.credits,
            "creditReference": self.credit_reference,
            "organizationName": self.organization_name,
        }


async def setup_to_take(user_id: str) -> OrgCustomerSetup | None:
    """The setup waiting for *user_id*: for the address they have proved is
    theirs, or one they claimed already. Without the proof, anyone who signed
    up with a buyer's address could take what the buyer paid for."""
    rows = await query_raw_with_schema(_SETUP_OF_USER, user_id)
    if not rows:
        return None
    setup = await OrgCustomerSetup.prisma().find_unique(where={"id": rows[0]["id"]})
    if setup is None or setup.claimedByUserId is not None:
        return setup
    return setup if await get_user_email_verification(user_id) else None


async def lock_setup(tx: Prisma, user_id: str) -> OrgCustomerSetup | None:
    """The setup waiting for *user_id*, held until *tx* ends, or None once it
    was applied or canceled. After the account's own lock
    (``lock_account_orgs``), and only for one :func:`setup_to_take` found."""
    rows = await query_raw_with_schema(
        _SETUP_OF_USER + " FOR UPDATE", user_id, client=tx
    )
    if not rows:
        return None
    return await OrgCustomerSetup.prisma(tx).find_unique(where={"id": rows[0]["id"]})


async def fill_new_org(tx: Prisma, org_id: str, user_id: str) -> bool:
    """Put the setup waiting for *user_id* on the team organization *tx* just
    made for them; False when none waits any more."""
    setup = await lock_setup(tx, user_id)
    if setup is None:
        return False
    await claim_setup(tx, setup, user_id)
    await apply_setup(tx, setup, org_id, user_id)
    return True


async def claim_setup(tx: Prisma, setup: OrgCustomerSetup, user_id: str) -> None:
    """Give *user_id* organization access through *setup*, once: an admin who
    takes that access back later isn't overruled by the next sign-in."""
    if setup.claimedByUserId is not None:
        return
    gave_access = await add_grant(tx, user_id, setup.setByUserId, setup.note)
    await OrgCustomerSetup.prisma(tx).update(
        where={"id": setup.id},
        data={"claimedByUserId": user_id, "gaveAccess": gave_access},
    )
    await audit(tx, setup.setByUserId, setup.id, "claim", {"user_id": user_id})


async def apply_setup(
    tx: Prisma, setup: OrgCustomerSetup, org_id: str, user_id: str
) -> None:
    """Put all of *setup*, held by :func:`lock_setup`, on *org_id*, and remove
    it, so it is never applied again."""
    admin_id = setup.setByUserId
    await write_org_plan(
        tx,
        org_id,
        admin_id,
        OrgPlanInput(
            tier=SubscriptionTier(setup.planTier),
            seats=setup.seats,
            ends_at=setup.endsAt,
            note=setup.note,
        ),
    )
    if setup.credits is not None and setup.creditReference is not None:
        await add_org_credits(
            tx, org_id, admin_id, setup.credits, setup.creditReference, setup.note
        )
    await enable_for_owner(tx, org_id, user_id, admin_id, setup.note)
    await OrgCustomerSetup.prisma(tx).delete(where={"id": setup.id})
    await audit(tx, admin_id, setup.id, "apply", {"user_id": user_id}, org_id)
    logger.info(f"Customer setup {setup.id} applied to org {org_id}")


def has_ended(setup: OrgCustomerSetup) -> bool:
    """Its last day passed while it waited."""
    return setup.endsAt is not None and setup.endsAt <= datetime.now(timezone.utc)


async def plan_waits_for_org(user_id: str) -> bool:
    """Whether *user_id* has a paid team plan that starts once they create
    their organization."""
    setup = await OrgCustomerSetup.prisma().find_first(
        where={"claimedByUserId": user_id}
    )
    return setup is not None and not has_ended(setup)


async def audit(
    tx: Prisma,
    admin_user_id: str,
    setup_id: str,
    action: str,
    after: dict[str, Any] | None = None,
    org_id: str | None = None,
) -> None:
    """Record a step of a setup. Never give it the email: the row outlives the
    setup, and the account's erasure."""
    data: prisma.types.AuditLogCreateInput = {
        "actorUserId": admin_user_id,
        "entityType": AUDIT_ENTITY,
        "entityId": setup_id,
        "action": f"org_customer_setup.{action}",
    }
    if org_id is not None:
        data["organizationId"] = org_id
    if after is not None:
        data["afterJson"] = SafeJson(after)
    await AuditLog.prisma(tx).create(data=data)


# One claimed already comes first, whatever the account's address is now.
_SETUP_OF_USER = """
    SELECT s."id", s."claimedByUserId"
    FROM {schema_prefix}"OrgCustomerSetup" s
    WHERE s."claimedByUserId" = $1
       OR (s."claimedByUserId" IS NULL AND s."email" = (
            SELECT lower(u."email") FROM {schema_prefix}"User" u WHERE u."id" = $1
       ))
    ORDER BY s."claimedByUserId" NULLS LAST
    LIMIT 1
"""
