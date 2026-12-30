"""The names an organization's charges and spend show: of its people, and of
the teams their work was in."""

import asyncio

from prisma.enums import OrgMemberStatus, TeamJoinPolicy
from prisma.models import OrgMember, Team, User
from pydantic import BaseModel

from backend.data.model import CreditTransactionItem


class NamedTeam(BaseModel):
    name: str
    is_private: bool


async def name_people_and_teams(
    items: list[CreditTransactionItem], reader_id: str, organization_id: str
) -> list[CreditTransactionItem]:
    """*items* with the names of the people and teams they carry ids of, and
    which of them are *reader_id*'s own."""
    people, teams = await asyncio.gather(
        person_names({item.initiated_by_user_id for item in items}, organization_id),
        team_names({item.team_id for item in items}, organization_id),
    )
    return [
        item.model_copy(
            update={
                "initiated_by_name": people.get(item.initiated_by_user_id or ""),
                "initiated_by_you": item.initiated_by_user_id == reader_id,
                "team_name": teams.get(item.team_id or ""),
            }
        )
        for item in items
    ]


async def person_names(
    user_ids: set[str | None], organization_id: str
) -> dict[str, str]:
    """Each person's name. A current member of *organization_id* without one
    goes by their email, which its members see in its member list; a former
    member, and a deleted account, only by a name they gave, never by their
    email."""
    ids = sorted(user_id for user_id in user_ids if user_id)
    if not ids:
        return {}
    users, members = await asyncio.gather(
        User.prisma().find_many(where={"id": {"in": ids}}),
        OrgMember.prisma().find_many(
            where={
                "orgId": organization_id,
                "userId": {"in": ids},
                "status": OrgMemberStatus.ACTIVE,
            }
        ),
    )
    current = {member.userId for member in members}
    names = {
        user.id: user.name or (user.email if user.id in current else None)
        for user in users
    }
    return {user_id: name for user_id, name in names.items() if name}


async def team_names(team_ids: set[str | None], organization_id: str) -> dict[str, str]:
    """Each of *organization_id*'s teams' names; another organization's team
    has none here."""
    teams = await named_teams(team_ids, organization_id)
    return {team_id: team.name for team_id, team in teams.items()}


async def named_teams(
    team_ids: set[str | None], organization_id: str
) -> dict[str, NamedTeam]:
    """As :func:`team_names`, each with whether it is private."""
    ids = sorted(team_id for team_id in team_ids if team_id)
    if not ids:
        return {}
    teams = await Team.prisma().find_many(
        where={"id": {"in": ids}, "orgId": organization_id}
    )
    return {
        team.id: NamedTeam(
            name=team.name, is_private=team.joinPolicy != TeamJoinPolicy.OPEN
        )
        for team in teams
    }
