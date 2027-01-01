"""An organization's waiting invitations, as those who may list them read them."""

import asyncio

from prisma.enums import TeamJoinPolicy
from prisma.models import OrgInvitation, Team

from backend.data.org_people import person_names

from .model import InvitationResponse, InvitedTeam


async def described(
    invitations: list[OrgInvitation], organization_id: str
) -> list[InvitationResponse]:
    """*invitations*, all of *organization_id*, with who sent each and the teams it is
    for by name, private ones included: a reader may be in none of them."""
    senders, teams = await asyncio.gather(
        person_names({row.invitedByUserId for row in invitations}, organization_id),
        _teams(
            {team_id for row in invitations for team_id in row.teamIds}, organization_id
        ),
    )
    return [
        InvitationResponse.from_db(row).model_copy(
            update={
                "invited_by": senders.get(row.invitedByUserId),
                "teams": [
                    teams[team_id] for team_id in row.teamIds if team_id in teams
                ],
            }
        )
        for row in invitations
    ]


async def _teams(team_ids: set[str], organization_id: str) -> dict[str, InvitedTeam]:
    """Without those deleted since: whoever accepts doesn't join them."""
    if not team_ids:
        return {}
    teams = await Team.prisma().find_many(
        where={
            "id": {"in": sorted(team_ids)},
            "orgId": organization_id,
            "archivedAt": None,
        }
    )
    return {
        team.id: InvitedTeam(
            id=team.id,
            name=team.name,
            is_private=team.joinPolicy != TeamJoinPolicy.OPEN,
        )
        for team in teams
    }
