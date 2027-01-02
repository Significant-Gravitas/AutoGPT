"""What the All teams page shows of each team beyond the list's own fields
(``GET /orgs/{org_id}/workspaces?detail=full``): how many workflows it has,
where the caller may view its workflows, and its admins, for the
organization's owners and admins. Two queries, whatever the number of teams;
the app's own team list doesn't ask for them."""

import asyncio

from autogpt_libs.auth.models import RequestContext
from prisma.enums import OrgMemberStatus
from prisma.models import Team, TeamMember

from backend.api.features.library.shared_entries import usable_entries_where
from backend.data import ownership
from backend.data.db import prisma

from .team_model import TeamAdminResponse, TeamResponse


async def add_details(
    org_id: str,
    teams: list[TeamResponse],
    viewable_team_ids: set[str],
    viewer_id: str,
    include_admins: bool,
) -> list[TeamResponse]:
    """*teams* with their workflow counts, null for a team outside
    *viewable_team_ids*, and, with *include_admins*, their admins."""
    counts, admins = await asyncio.gather(
        _workflow_counts(org_id, sorted(viewable_team_ids), viewer_id),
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


async def with_workflow_count(
    team: TeamResponse, viewer_id: str, *, viewable: bool
) -> TeamResponse:
    """One team with its workflow count, as `add_details` has it."""
    count = None
    if viewable:
        count = (await _workflow_counts(team.org_id, [team.id], viewer_id)).get(
            team.id, 0
        )
    return team.model_copy(update={"workflow_count": count})


def may_view_workflows(
    viewer: RequestContext, team: Team, membership: TeamMember | None
) -> bool:
    """Whether *viewer* may see *team*'s workflows: the row rule's answer to a
    view (`ownership.decide_in_team`). That counts a team for someone who may
    look at it from outside, to whom the library doesn't list its workflows:
    it refuses them that team's `X-Team-Id`."""
    refusal, _ = ownership.decide_in_team(
        viewer, team, membership, ownership.SharedAction.VIEW
    )
    return refusal is None


async def _workflow_counts(
    org_id: str, team_ids: list[str], viewer_id: str
) -> dict[str, int]:
    """Each team's library entries as the library lists a team's to *viewer_id*
    (`library.db.list_library_agents` with the team named, and hidden entries
    left out, as the Workflows page asks): not deleted, not archived, and no
    colleague's own."""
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
            **usable_entries_where(viewer_id),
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
        # Always read, as the include asks; typed optional all the same.
        if row.User is None:
            continue
        admins.setdefault(row.teamId, []).append(
            TeamAdminResponse(
                user_id=row.userId, name=row.User.name, email=row.User.email
            )
        )
    return admins
