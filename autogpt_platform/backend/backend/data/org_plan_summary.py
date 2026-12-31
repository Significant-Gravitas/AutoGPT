"""What the admin page shows about a team organization's plan: the plan, the
seats in use, the wallet balance, and beside them whether the organization is
switched on for its members."""

from datetime import datetime, timezone

from prisma.models import AuditLog, Organization, OrgBalance, OrgInvitation, OrgMember
from pydantic import BaseModel, Field

from backend.data.customer_setup_owner import SETUP_APPLIED
from backend.data.db import query_raw_with_schema
from backend.data.org_plan import OrgPlan, plan_from_row
from backend.util.exceptions import NotFoundError


class OrgPlanView(OrgPlan):
    # Active and not past its end date: what the entitlement check reads.
    in_effect: bool


class OrgPlanSummary(BaseModel):
    org_id: str
    name: str
    slug: str
    owner_user_id: str | None
    owner_email: str | None
    plan: OrgPlanView | None
    members: int
    pending_invitations: int
    # Members plus pending invitations, which the plan's seats cap.
    seats_in_use: int
    # The organization's own wallet, in credits.
    balance: int
    # Its members and invitees may use organizations (OrganizationAccess). A
    # separate switch from the plan, which decides paid features only.
    access_enabled: bool
    from_setup: bool = Field(
        default=False,
        description="A customer's setup was put on it, whatever was changed since.",
    )


class _Owner(BaseModel):
    id: str
    email: str


# The active owner of the organization ``{org}``, of whom the database allows one.
# ``org_plan_list`` reads the same.
OWNER_OF_ORG = """
    SELECT u."id", u."email"
    FROM {schema_prefix}"OrgMember" m
    JOIN {schema_prefix}"User" u ON u."id" = m."userId"
    WHERE m."orgId" = {org} AND m."isOwner" AND m."status" = 'ACTIVE'
"""
_OWNER = OWNER_OF_ORG.replace("{org}", "$1")


async def org_plan_summary(org_id: str) -> OrgPlanSummary:
    org = await Organization.prisma().find_unique(
        where={"id": org_id}, include={"Subscription": True, "Access": True}
    )
    if org is None or org.deletedAt is not None:
        raise NotFoundError(f"Organization #{org_id} not found")
    owners = await query_raw_with_schema(_OWNER, org_id, model=_Owner)
    owner = owners[0] if owners else None
    members = await OrgMember.prisma().count(
        where={"orgId": org_id, "status": "ACTIVE"}
    )
    pending = await OrgInvitation.prisma().count(
        where={
            "orgId": org_id,
            "acceptedAt": None,
            "revokedAt": None,
            "expiresAt": {"gt": datetime.now(timezone.utc)},
        }
    )
    wallet = await OrgBalance.prisma().find_unique(where={"orgId": org_id})
    applied = await AuditLog.prisma().find_first(
        where={"organizationId": org_id, "action": SETUP_APPLIED}
    )
    plan = plan_from_row(org.Subscription)
    return OrgPlanSummary(
        org_id=org.id,
        name=org.name,
        slug=org.slug,
        owner_user_id=owner.id if owner else None,
        owner_email=owner.email if owner else None,
        plan=(
            OrgPlanView(**plan.model_dump(), in_effect=plan.counts()) if plan else None
        ),
        members=members,
        pending_invitations=pending,
        seats_in_use=members + pending,
        balance=wallet.balance if wallet else 0,
        access_enabled=org.Access is not None,
        from_setup=applied is not None,
    )
