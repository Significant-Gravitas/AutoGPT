"""Which of an organization's charges each person sees.

A charge to an organization's credits is content of its own, read by role:

- everyone sees their own charges in full: what each was for, its workflow,
  its steps and their run, since a run is its starter's
  (``run_visibility.run_access_filters``);
- a team's admin or billing manager (``TeamAction.VIEW_SPEND``) also sees the
  charges for work in that team, per person: in full where their roles cover
  the team's workflows (``OrgAction.VIEW_RESOURCES`` and
  ``TeamAction.VIEW_EXECUTIONS``), else their money only;
- the owner and admins (``OrgAction.VIEW_CHARGE_DETAILS``) see every charge
  in full;
- a billing manager (``OrgAction.VIEW_SPEND``) sees every charge's money: its
  amount, time, person and team, and the totals by team and person, but not
  what it was for (workflow and step names, run and chat ids), since their
  role covers none of the organization's workflows.

A charge shown for its money only keeps, on purpose, what identifies no run:
the kind of activity it was (a workflow run, an expert's tools, a block), how
many steps it had, and the type of each entry (a step, a run's fee, an
adjustment).

What a charge links to is another matter: only what its reader may open. Runs
stay private to whoever started them, and a role that covers none of the
organization's workflows (a billing manager's) opens none of them, nor their
runs and chats, its own included.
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
from prisma.models import TeamMember
from pydantic import BaseModel, ConfigDict

from backend.data.model import SpendViewKind
from backend.data.tenancy import live_org_context_barrier, live_team_memberships


class SpendView(BaseModel):
    """The charges one person sees in one organization (`spend_view_for`)."""

    model_config = ConfigDict(frozen=True)

    user_id: str
    organization_id: str
    kind: SpendViewKind
    every_charge: bool = False
    details_everywhere: bool = False
    # Whether their role opens the organization's workflows, runs and chats.
    opens_workflows: bool = False
    # The teams whose charges they see, everyone's, beside their own...
    team_ids: list[str] = []
    # ...and of those, the teams whose charges they see in full.
    detail_team_ids: list[str] = []


@asynccontextmanager
async def live_spend_view(
    user_id: str, organization_id: str, *, bounded_wait: bool = False
) -> AsyncIterator[SpendView | None]:
    """*user_id*'s view in *organization_id*, from their roles read under the
    organization's live-tenancy locks, which stay held while the caller reads
    the charges. None when they aren't an active member."""
    async with live_org_context_barrier(
        user_id, organization_id, bounded_wait=bounded_wait
    ) as ctx:
        if ctx is None or not check_org_permission(ctx, OrgAction.VIEW_ORG):
            yield None
            return
        memberships = (
            []
            if check_org_permission(ctx, OrgAction.VIEW_SPEND)
            else await live_team_memberships(user_id, organization_id)
        )
        yield spend_view_for(ctx, memberships)


def spend_view_for(ctx: RequestContext, memberships: list[TeamMember]) -> SpendView:
    """The view of the reader whose live roles are *ctx* at the organization's
    home and *memberships* in its teams."""
    every_charge = check_org_permission(ctx, OrgAction.VIEW_SPEND)
    details_everywhere = check_org_permission(ctx, OrgAction.VIEW_CHARGE_DETAILS)
    opens_workflows = check_org_permission(ctx, OrgAction.VIEW_RESOURCES)
    teams = (
        []
        if every_charge
        else [
            ctx.in_team(
                membership.teamId,
                is_admin=membership.isAdmin,
                is_billing_manager=membership.isBillingManager,
            )
            for membership in memberships
        ]
    )
    managed = [
        team for team in teams if check_team_permission(team, TeamAction.VIEW_SPEND)
    ]
    return SpendView(
        user_id=ctx.user_id,
        organization_id=ctx.org_id,
        kind=_kind(details_everywhere, every_charge, bool(managed)),
        every_charge=every_charge,
        details_everywhere=details_everywhere,
        opens_workflows=opens_workflows,
        team_ids=sorted(team.team_id for team in managed if team.team_id),
        detail_team_ids=sorted(
            team.team_id
            for team in managed
            if team.team_id
            and opens_workflows
            and check_team_permission(team, TeamAction.VIEW_EXECUTIONS)
        ),
    )


def _kind(
    details_everywhere: bool, every_charge: bool, manages_teams: bool
) -> SpendViewKind:
    if details_everywhere:
        return "org"
    if every_charge:
        return "billing"
    if manages_teams:
        return "teams"
    return "own"
