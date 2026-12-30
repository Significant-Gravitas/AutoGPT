"""A team organization's plan as its Billing page shows it.

Everyone in the organization sees the tier, whether the plan is in effect and
who owns the organization. Those who can renew it (its owner, admins and
billing managers) also see its seats and its last day. Here, members are told a
date only once it has passed; from two weeks before it, the plan-status call
tells them (``org_plan_status.py``).
"""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel

from backend.copilot.rate_limit import SubscriptionTier
from backend.data.org_plan import (
    ACTIVE_STATUS,
    OrgPlan,
    OrgPlanSnapshot,
    get_org_plan_snapshot,
    query_owner_name,
)
from backend.util.platform_payment import is_platform_payment_enabled

# ``not_required``: payments are off, as on most self-hosted installs, so the
# server refuses nobody for want of a plan, whatever the organization's row says.
OrgPlanState = Literal["not_required", "none", "active", "grace", "ended", "canceled"]


class OrgPlanDetails(BaseModel):
    org_id: str
    state: OrgPlanState
    tier: SubscriptionTier | None = None
    # Null for a plan that runs on, and for a member before it has passed.
    ends_at: datetime | None = None
    full_access_until: datetime | None = None
    # Only for those who can renew a plan in effect.
    seats: int | None = None
    # The owner's name, or their email when they have none.
    owner_name: str | None
    can_renew: bool


async def org_plan_details(org_id: str, *, can_renew: bool) -> OrgPlanDetails:
    """The plan of *org_id*, with what someone who can or can't renew it sees."""
    snapshot = await get_org_plan_snapshot(org_id)
    owner_name = await query_owner_name(org_id)
    state = plan_state(snapshot)
    details = OrgPlanDetails(
        org_id=org_id,
        state=state,
        owner_name=owner_name,
        can_renew=can_renew,
    )
    plan = snapshot.team_plan()
    if plan is None or state in ("not_required", "none"):
        return details
    return details.model_copy(update=_shown(plan, state, can_renew))


def plan_state(snapshot: OrgPlanSnapshot, now: datetime | None = None) -> OrgPlanState:
    """``ended`` exactly when the gates refuse for it, and ``active`` or
    ``grace`` exactly when the plan counts."""
    if not is_platform_payment_enabled():
        return "not_required"
    now = now or datetime.now(timezone.utc)
    plan = snapshot.team_plan()
    if plan is None:
        return "none"
    if snapshot.ended_plan(now) is not None:
        return "ended"
    if plan.counts(now):
        return "grace" if plan.ends_at is not None and plan.ends_at <= now else "active"
    return "none" if plan.status == ACTIVE_STATUS else "canceled"


def _shown(plan: OrgPlan, state: OrgPlanState, can_renew: bool) -> dict[str, object]:
    fields: dict[str, object] = {"tier": plan.tier}
    if state in ("grace", "ended") or (state == "active" and can_renew):
        fields["ends_at"] = plan.ends_at
        fields["full_access_until"] = plan.full_access_until()
    if state in ("active", "grace") and can_renew:
        fields["seats"] = plan.seats
    return fields
