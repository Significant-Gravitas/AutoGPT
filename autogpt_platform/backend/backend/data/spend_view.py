"""Which of an organization's charges each person sees.

A charge to an organization's credits is content of its own, read by role:

- everyone sees their own charges, and, when their role covers the
  organization's workflows (``OrgAction.VIEW_RESOURCES``), what each was for:
  its workflow, its steps and their run;
- a team's admin (``TeamAction.VIEW_SPEND``) also sees the charges for work in
  that team, per person, with the same detail where their role covers the
  team's workflows (``get_user_team_ids``);
- the owner and admins (``OrgAction.VIEW_CHARGE_DETAILS``) see every charge,
  with that detail;
- a billing manager (``OrgAction.VIEW_SPEND``) sees every charge's money: its
  amount, time, person and team, and the totals by team and person, but not
  what it was for (workflow and step names, run and chat ids), since their
  role covers none of the organization's workflows.

Opening a run is another matter: runs stay private to whoever started them
(``run_visibility.run_access_filters``), so a charge links only to a run its
reader may open.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import (
    OrgAction,
    TeamAction,
    check_org_permission,
    check_team_permission,
)
from prisma.enums import OrgMemberStatus
from pydantic import BaseModel, ConfigDict

from backend.data.db import prisma
from backend.data.model import SpendViewKind
from backend.data.tenancy import get_user_team_ids, live_org_context_barrier


class SpendView(BaseModel):
    """The charges one person sees in one organization (`read_spend_view`)."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    organization_id: str
    kind: SpendViewKind
    every_charge: bool = False
    details_everywhere: bool = False
    own_details: bool = False
    # The teams whose charges they see, everyone's, beside their own...
    team_ids: list[str] = []
    # ...and of those, the teams whose charges they see in detail.
    detail_team_ids: list[str] = []


@asynccontextmanager
async def live_spend_view(
    user_id: str, organization_id: str, *, bounded_wait: bool = False
) -> AsyncIterator[SpendView | None]:
    """*user_id*'s view in *organization_id*, from their membership read under
    the organization's live-tenancy locks, which stay held while the caller
    reads the charges. None when they aren't an active member."""
    async with live_org_context_barrier(
        user_id, organization_id, bounded_wait=bounded_wait
    ) as ctx:
        if ctx is None or not check_org_permission(ctx, OrgAction.VIEW_ORG):
            yield None
            return
        yield await read_spend_view(ctx)


async def read_spend_view(ctx: RequestContext) -> SpendView:
    """The view of the reader whose live membership at the organization's
    home is *ctx*."""
    every_charge = check_org_permission(ctx, OrgAction.VIEW_SPEND)
    details_everywhere = check_org_permission(ctx, OrgAction.VIEW_CHARGE_DETAILS)
    team_ids = [] if every_charge else await _teams_whose_spend_they_see(ctx)
    covered = (
        set(await get_user_team_ids(ctx.user_id, ctx.org_id)) if team_ids else set()
    )
    kind: SpendViewKind = (
        "org"
        if details_everywhere
        else "billing" if every_charge else "teams" if team_ids else "own"
    )
    return SpendView(
        user_id=ctx.user_id,
        organization_id=ctx.org_id,
        kind=kind,
        every_charge=every_charge,
        details_everywhere=details_everywhere,
        own_details=check_org_permission(ctx, OrgAction.VIEW_RESOURCES),
        team_ids=team_ids,
        detail_team_ids=[team_id for team_id in team_ids if team_id in covered],
    )


async def _teams_whose_spend_they_see(ctx: RequestContext) -> list[str]:
    memberships = await prisma.teammember.find_many(
        where={
            "userId": ctx.user_id,
            "status": OrgMemberStatus.ACTIVE,
            "Team": {"is": {"orgId": ctx.org_id, "archivedAt": None}},
        }
    )
    return sorted(
        membership.teamId
        for membership in memberships
        if check_team_permission(
            ctx.in_team(
                membership.teamId,
                is_admin=membership.isAdmin,
                is_billing_manager=membership.isBillingManager,
            ),
            TeamAction.VIEW_SPEND,
        )
    )
