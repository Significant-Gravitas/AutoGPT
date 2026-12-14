"""What the All teams page shows of each team beyond the list's own fields
(``GET /orgs/{org_id}/workspaces?detail=full``): how many workflows it has,
where the caller may view its workflows, and its admins, for the
organization's owners and admins. Two queries, whatever the number of teams;
the app's own team list doesn't ask for them."""

import asyncio

from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import (
    OrgAction,
    TeamAccess,
    TeamAction,
    check_org_permission,
    check_team_permission,
    team_access,
)
from prisma.enums import OrgMemberStatus, TeamJoinPolicy
from prisma.models import Team, TeamMember

from backend.data.db import prisma

from .team_model import TeamAdminResponse, TeamResponse


async def add_details(
    org_id: str,
    teams: list[TeamResponse],
    viewable_team_ids: set[str],
    include_admins: bool,
) -> list[TeamResponse]:
    """*teams* with their workflow counts, null for a team outside
    *viewable_team_ids*, and, with *include_admins*, their admins."""
    counts, admins = await asyncio.gather(
        _workflow_counts(org_id, sorted(viewable_team_ids)),
        _admins_by_team([team.id for team in teams] if include_admins else []),
    )
    return [
        team.model_copy(
            update={
                "workflow_count": (
                    counts.get(team.id, 0) if team.id in viewable_team_ids else None
                ),
                "admins": admins.get(team.id, []) if include_admins else None,
            }
        )
        for team in teams
    ]


def may_view_workflows(
    viewer: RequestContext, team: Team, membership: TeamMember | None
) -> bool:
    """Whether *viewer* may see *team*'s workflows, as the row rule decides a
    view (`backend.data.ownership.shared_role_refusal`): their org role covers
    workflows, and they are a member whose team role does too, or they may
    look at the team without joining it (`team_access`)."""
    if not check_org_permission(viewer, OrgAction.VIEW_RESOURCES):
        return False
    access = team_access(
        is_org_owner=viewer.is_org_owner,
        is_org_admin=viewer.is_org_admin,
        # The check above: an org role that may view resources covers them.
        org_role_grants_resources=True,
        org_is_personal=viewer.org_is_personal,
        team_is_live=team.archivedAt is None,
        team_is_open=team.joinPolicy == TeamJoinPolicy.OPEN,
        is_active_team_member=membership is not None,
    )
    if access is TeamAccess.VIEW:
        return True
    if access is not TeamAccess.MEMBER or membership is None:
        return False
    in_team = viewer.in_team(
        team.id,
        is_admin=membership.isAdmin,
        is_billing_manager=membership.isBillingManager,
    )
    return check_team_permission(in_team, TeamAction.VIEW_AGENTS)


async def _workflow_counts(org_id: str, team_ids: list[str]) -> dict[str, int]:
    """Each team's library entries as the library lists a team's
    (`library.db.list_library_agents` with the team named, and hidden entries
    left out, as the Workflows page asks): not deleted, not archived."""
    if not team_ids:
        return {}
    rows = await prisma.libraryagent.group_by(
        by=["teamId"],
        where={
            "organizationId": org_id,
            "teamId": {"in": team_ids},
            "isDeleted": False,
            "isArchived": False,
            "isHidden": False,
        },
        count=True,
    )
    return {
        row["teamId"]: (row.get("_count") or {}).get("_all") or 0
        for row in rows
        if "teamId" in row and row["teamId"] is not None
    }


async def _admins_by_team(team_ids: list[str]) -> dict[str, list[TeamAdminResponse]]:
    if not team_ids:
        return {}
    rows = await prisma.teammember.find_many(
        where={
            "teamId": {"in": team_ids},
            "isAdmin": True,
            "status": OrgMemberStatus.ACTIVE,
        },
        include={"User": True},
        order=[{"joinedAt": "asc"}, {"id": "asc"}],
    )
    admins: dict[str, list[TeamAdminResponse]] = {}
    for row in rows:
        admins.setdefault(row.teamId, []).append(
            TeamAdminResponse(
                user_id=row.userId,
                name=row.User.name if row.User else None,
                email=row.User.email if row.User else "",
            )
        )
    return admins
