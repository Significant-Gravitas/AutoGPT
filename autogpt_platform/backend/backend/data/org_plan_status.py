"""What a team organization's people are told as its plan ends.

- From ``ENDING_WARNING_DAYS`` before the end date, its owners, admins and
  billing managers are warned (``ending``).
- From the end date, everyone keeps full access for the grace days
  (``ORG_PLAN_GRACE_DAYS``, 0 by default) under a banner saying until when
  (``grace``).
- Then the organization is read-only (``ended``): everything stays visible,
  and runs, chats and scheduled runs wait until an AutoGPT admin extends or
  replaces the plan. Nothing is removed.

A plan without an end date, a canceled one, a personal organization and an
installation with payments off have nothing to say (``none``).
"""

from datetime import datetime, timedelta, timezone
from typing import Literal

from prisma.models import Organization, OrgMember
from pydantic import BaseModel

from backend.data.org_plan import OrgPlan, OrgPlanSnapshot, get_org_plan_snapshot
from backend.util.exceptions import NotFoundError
from backend.util.platform_payment import is_platform_payment_enabled

ENDING_WARNING_DAYS = 14

PlanEndState = Literal["none", "ending", "grace", "ended"]


class PlanEnd(BaseModel):
    state: PlanEndState
    ends_at: datetime | None = None
    # Full access until then: the end date plus the grace days.
    full_access_until: datetime | None = None


class OrgPlanStatus(PlanEnd):
    org_id: str
    org_name: str
    # Whom members are asked to talk to about renewing: the owner's name, or
    # their email when they have none.
    owner_name: str | None
    # The caller owns, administers or manages billing for the organization:
    # warned before the end date, and offered Renew.
    can_renew: bool


def plan_end(snapshot: OrgPlanSnapshot, now: datetime | None = None) -> PlanEnd:
    """Where the organization's plan stands against its end date. It says
    ``ended`` exactly when the gates refuse: both ask
    :meth:`OrgPlanSnapshot.ended_plan`."""
    now = now or datetime.now(timezone.utc)
    if not is_platform_payment_enabled():
        return PlanEnd(state="none")
    ended = snapshot.ended_plan(now)
    if ended is not None:
        return _plan_end("ended", ended)
    plan = snapshot.team_plan()
    if plan is None or plan.ends_at is None or not plan.counts(now):
        # No plan, no end date, or stopped rather than ended: canceled, or a
        # tier a plan can't give.
        return PlanEnd(state="none")
    if plan.ends_at <= now:
        return _plan_end("grace", plan)
    if plan.ends_at - now <= timedelta(days=ENDING_WARNING_DAYS):
        return _plan_end("ending", plan)
    return PlanEnd(state="none")


def _plan_end(state: PlanEndState, plan: OrgPlan) -> PlanEnd:
    return PlanEnd(
        state=state, ends_at=plan.ends_at, full_access_until=plan.full_access_until()
    )


async def org_plan_status(org_id: str, *, can_renew: bool) -> OrgPlanStatus:
    """The banner's state and names for a team organization."""
    org = await Organization.prisma().find_unique(where={"id": org_id})
    if org is None or org.deletedAt is not None:
        raise NotFoundError(f"Organization #{org_id} not found")
    end = plan_end(await get_org_plan_snapshot(org_id))
    return OrgPlanStatus(
        **end.model_dump(),
        org_id=org_id,
        org_name=org.name,
        owner_name=await _owner_name(org_id) if end.state != "none" else None,
        can_renew=can_renew,
    )


async def _owner_name(org_id: str) -> str | None:
    owner = await OrgMember.prisma().find_first(
        where={"orgId": org_id, "isOwner": True, "status": "ACTIVE"},
        include={"User": True},
    )
    if owner is None or owner.User is None:
        return None
    return owner.User.name or owner.User.email
