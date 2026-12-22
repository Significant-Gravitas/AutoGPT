"""Where a team organization's plan stands against its end date, for the
banner its people see (``backend.data.org_plan_status``)."""

from typing import Annotated

from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction
from fastapi import APIRouter, HTTPException

from backend.api.live_auth import requires_live_org_permission
from backend.data.org_plan_status import OrgPlanStatus, org_plan_status

from .rollout import require_org_collaboration

router = APIRouter()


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
    return await org_plan_status(
        org_id,
        can_renew=ctx.is_org_owner or ctx.is_org_admin or ctx.is_org_billing_manager,
    )
