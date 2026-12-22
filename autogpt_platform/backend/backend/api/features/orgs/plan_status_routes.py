"""A team organization's plan, as its people see it: where it stands against
its end date, for the banner (``backend.data.org_plan_status``), and the plan
itself, for the Billing page (``backend.data.org_plan_details``)."""

from typing import Annotated

from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction
from fastapi import APIRouter, HTTPException

from backend.api.live_auth import requires_live_org_permission
from backend.data.db import prisma
from backend.data.org_plan_details import OrgPlanDetails, org_plan_details
from backend.data.org_plan_status import OrgPlanStatus, org_plan_status

from .rollout import require_org_collaboration
from .seats import seats_in_use

router = APIRouter()


class OrgPlanResponse(OrgPlanDetails):
    # Members plus pending invitations; shown with the seats.
    seats_in_use: int | None = None


@router.get(
    "/{org_id}/plan-status",
    summary="Get organization plan status",
    tags=["orgs"],
)
async def get_org_plan_status(
    org_id: str,
    ctx: Annotated[
        RequestContext,
        requires_live_org_permission(OrgAction.VIEW_ORG),
    ],
) -> OrgPlanStatus:
    """Whether the organization's plan ends within two weeks, is in its grace
    days, or has ended and left the organization read-only, with the dates
    and names the banner shows. Every member may read it; ``can_renew`` says
    whether the caller is one of those it asks to renew."""
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return await org_plan_status(org_id, can_renew=_can_renew(ctx))


@router.get(
    "/{org_id}/plan",
    summary="Get organization plan",
    tags=["orgs"],
)
async def get_org_plan(
    org_id: str,
    ctx: Annotated[
        RequestContext,
        requires_live_org_permission(OrgAction.VIEW_ORG),
    ],
) -> OrgPlanResponse:
    """The organization's plan, for its Billing page. Every member may read its
    tier and state; its seats and coming last day only those who can renew it."""
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    details = await org_plan_details(org_id, can_renew=_can_renew(ctx))
    used = await seats_in_use(prisma, org_id) if details.seats is not None else None
    return OrgPlanResponse(**details.model_dump(), seats_in_use=used)


def _can_renew(ctx: RequestContext) -> bool:
    return ctx.is_org_owner or ctx.is_org_admin or ctx.is_org_billing_manager
