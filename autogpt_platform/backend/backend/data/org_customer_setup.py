"""What an admin set up for a customer, waiting for the customer.

Sales sells a team plan to a buyer. An admin saves everything about it once,
under the buyer's email: tier, seats, last day, credits, and perhaps the
organization's name (``OrgCustomerSetup``). The buyer needn't have an account
yet. The setup is put on their team organization as a whole, in one
transaction, so they never hold an organization without its plan:

- in the transaction that creates the organization, or converts their personal
  one (``orgs/customer_setup_creation.py``);
- or when they sign in, which gives them organization access and, when the
  setup names an organization, creates it (``orgs/customer_setup.py``).

A setup applies only to the address an account signs in with and has proved is
its own (``proven_email``), the rule for an invitation that makes someone an
admin. It is applied once: the row is locked while it is applied, and deleted
in the same transaction. No row means nothing waits, and no email is kept
after that. The ``AuditLog`` rows of each step name the setup and the account
by id, never by email.

It goes only where the admin chose: on the organization it holds the id of, on
a new one of the name it gives, or else on the one the customer creates. One
whose last day has passed gives nothing, nor does one whose account an admin
took organization access from since (:func:`is_held_back`): it waits for an
admin to save it again or cancel it.

Once claimed, a setup stays with the account that claimed it, whatever becomes
of its address or the proof of it later: the proof decides who may take a
setup, and that was settled.
"""

import logging
from datetime import timezone
from typing import Any

import prisma.types
from prisma import Prisma
from prisma.models import AccountDeletionRequest, AuditLog, OrgCustomerSetup
from pydantic import BaseModel, Field, model_validator

from backend.copilot.rate_limit import SubscriptionTier
from backend.data.company_profile import CompanyText, fill_company_text
from backend.data.customer_setup_owner import (
    APPLY,
    IS_SETUP_OF_ACCOUNT,
    SETUP_ACTIONS,
    SETUP_APPLIED,
)
from backend.data.db import query_raw_with_schema
from backend.data.org_access import add_grant
from backend.data.org_plan import end_has_passed
from backend.data.org_plan_admin import (
    OrgPlanInput,
    OrgPlanTerms,
    add_org_credits,
    write_org_plan,
)
from backend.data.organization_access import enable_for_owner
from backend.data.payment_reference import typed_reference
from backend.util.json import SafeJson
from backend.util.text_limits import MAX_ID_LENGTH, MAX_NAME_LENGTH

logger = logging.getLogger(__name__)

AUDIT_ENTITY = "OrgCustomerSetup"
# Why the account and its organization have organizations on. Never the
# setup's own note, as the access audit entries outlive the account.
ACCESS_NOTE = "Set up as a customer"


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
        description=(
            "Create an organization of this name for them. The name of one they "
            "created that has no plan means that one."
        ),
    )
    organization_id: str | None = Field(
        default=None,
        max_length=MAX_ID_LENGTH,
        description=(
            "The organization of theirs it goes on. With neither this nor a "
            "name: their only one without a plan, or the one they create."
        ),
    )
    about: CompanyText = Field(
        default=None,
        description=(
            "What the company does, for its description. The customer reads it "
            "and can change it. One that already says something keeps that."
        ),
    )

    @model_validator(mode="after")
    def _whole(self) -> "CustomerSetupTerms":
        if self.ends_at is not None and self.ends_at.tzinfo is None:
            self.ends_at = self.ends_at.replace(tzinfo=timezone.utc)
        self.note = (self.note or "").strip() or None
        if (self.credit_reference or "").strip():
            self.credit_reference = typed_reference(self.credit_reference or "")
        else:
            self.credit_reference = None
        self.organization_name = (self.organization_name or "").strip() or None
        self.about = self.about or None
        if (self.credits is None) != (self.credit_reference is None):
            raise ValueError("Give credits and their payment reference together")
        if self.organization_id is not None and self.organization_name is not None:
            raise ValueError("Give an organization's id or a new one's name, not both")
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
            "organizationId": self.organization_id,
            "about": self.about,
        }


class AppliedSetup(BaseModel):
    org_id: str
    # False when it went on an organization they already had.
    created: bool
    # That organization already had the credits of this payment reference.
    credits_skipped: bool = False


async def setup_to_take(user_id: str) -> OrgCustomerSetup | None:
    """The setup waiting for *user_id*: for the address they have proved is
    theirs, or one they claimed already. What is done with it is decided again
    under the locks (:func:`lock_setup`)."""
    rows = await query_raw_with_schema(_SETUP_OF_USER, user_id)
    if not rows:
        return None
    return await OrgCustomerSetup.prisma().find_unique(where={"id": rows[0]["id"]})


async def lock_setup(tx: Prisma, user_id: str) -> OrgCustomerSetup | None:
    """The setup waiting for *user_id*, held until *tx* ends, or None when none
    does (any more) or the account was closed. After the account's own lock
    (``lock_account_orgs``)."""
    rows = await query_raw_with_schema(
        _SETUP_OF_USER + " FOR UPDATE", user_id, client=tx
    )
    if not rows:
        return None
    if await AccountDeletionRequest.prisma(tx).find_first(where={"userId": user_id}):
        return None
    setup = await OrgCustomerSetup.prisma(tx).find_unique(where={"id": rows[0]["id"]})
    if setup is not None and known_tier(setup) is None:
        logger.warning(f"Customer setup {setup.id} waits: its tier isn't known here")
    return setup


async def claim_setup(tx: Prisma, setup: OrgCustomerSetup, user_id: str) -> bool:
    """Give *user_id* organization access through *setup*, once: an admin who
    takes that access back later isn't overruled by the next sign-in. False
    when they claimed it before."""
    if setup.claimedByUserId is not None:
        return False
    await give_access(tx, setup, user_id, setup.setByUserId)
    await audit(tx, setup.setByUserId, setup.id, "claim", {"user_id": user_id})
    return True


async def give_access(
    tx: Prisma, setup: OrgCustomerSetup, user_id: str, admin_id: str
) -> None:
    """Turn organizations on for *user_id* through *setup*, now theirs, and
    remember whether that is what turned them on."""
    gave_access = await add_grant(tx, user_id, admin_id, ACCESS_NOTE, from_setup=True)
    await OrgCustomerSetup.prisma(tx).update(
        where={"id": setup.id},
        data={"claimedByUserId": user_id, "gaveAccess": gave_access},
    )


async def apply_setup(
    tx: Prisma,
    setup: OrgCustomerSetup,
    org_id: str,
    user_id: str,
    *,
    created: bool,
    with_about: bool = True,
) -> AppliedSetup:
    """Put all of *setup*, held by :func:`lock_setup`, on *org_id*, and remove
    it, so it is never applied again. Without *with_about*, all but its text
    about the company. Its audit entry tells the admin how it
    went (:func:`applied_setup`)."""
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
    credits_skipped = False
    if setup.credits is not None and setup.creditReference is not None:
        granted = await add_org_credits(
            tx, org_id, admin_id, setup.credits, setup.creditReference, note=None
        )
        credits_skipped = not granted.granted
    if with_about:
        await fill_company_text(tx, org_id, setup.about, admin_id)
    await enable_for_owner(tx, org_id, user_id, admin_id, ACCESS_NOTE)
    await OrgCustomerSetup.prisma(tx).delete(where={"id": setup.id})
    how = {"created": created, "credits_skipped": credits_skipped}
    await audit(tx, admin_id, setup.id, APPLY, {"user_id": user_id, **how}, org_id)
    logger.info(f"Customer setup {setup.id} applied to org {org_id}")
    return AppliedSetup(org_id=org_id, **how)


async def applied_setup(setup_id: str) -> AppliedSetup | None:
    """Where the setup went, once it was applied, by whichever request did.
    Read from the audit entry :func:`apply_setup` leaves, as the row is gone."""
    entry = await AuditLog.prisma().find_first(
        where={
            "entityType": AUDIT_ENTITY,
            "entityId": setup_id,
            "action": SETUP_APPLIED,
        }
    )
    if entry is None or entry.organizationId is None:
        return None
    how = entry.afterJson if isinstance(entry.afterJson, dict) else {}
    return AppliedSetup(
        org_id=entry.organizationId,
        created=how.get("created") is True,
        credits_skipped=how.get("credits_skipped") is True,
    )


def has_ended(setup: OrgCustomerSetup) -> bool:
    """Its plan would have stopped counting already, so it gives nothing."""
    return end_has_passed(setup.endsAt)


def known_tier(setup: OrgCustomerSetup) -> SubscriptionTier | None:
    """None for a tier a newer server saved and this one doesn't know."""
    tier = setup.planTier
    return SubscriptionTier(tier) if tier in set(SubscriptionTier) else None


def is_held_back(setup: OrgCustomerSetup) -> bool:
    """Whether this server leaves the setup waiting: its last day has passed,
    an admin took the account's access back, or a newer server has to apply
    it."""
    return setup.accessRevoked or has_ended(setup) or known_tier(setup) is None


def same_name(one: str, other: str) -> bool:
    """Whether two organization names are the same to a reader."""
    return one.strip().casefold() == other.strip().casefold()


async def claimed_setup(user_id: str) -> OrgCustomerSetup | None:
    """The setup *user_id* claimed that still waits."""
    return await OrgCustomerSetup.prisma().find_first(
        where={"claimedByUserId": user_id}
    )


async def audit(
    tx: Prisma,
    admin_user_id: str,
    setup_id: str,
    action: str,
    after: dict[str, Any] | None = None,
    org_id: str | None = None,
) -> None:
    """Record a step of a setup. Never give it the email, or text an admin
    typed: the row outlives the setup, and the account's erasure."""
    data: prisma.types.AuditLogCreateInput = {
        "actorUserId": admin_user_id,
        "entityType": AUDIT_ENTITY,
        "entityId": setup_id,
        "action": f"{SETUP_ACTIONS}.{action}",
    }
    if org_id is not None:
        data["organizationId"] = org_id
    if after is not None:
        data["afterJson"] = SafeJson(after)
    await AuditLog.prisma(tx).create(data=data)


# One claimed already comes first.
_SETUP_OF_USER = f"""
    SELECT "id" FROM {{schema_prefix}}"OrgCustomerSetup"
    WHERE {IS_SETUP_OF_ACCOUNT}
    ORDER BY "claimedByUserId" NULLS LAST
    LIMIT 1
"""
