"""The names an organization's charges and spend show: of its people, and of
the teams their work was in."""

import asyncio

from prisma.enums import CreditTransactionType, OrgMemberStatus, TeamJoinPolicy
from prisma.models import OrgMember, Team, User
from pydantic import BaseModel

from backend.data.model import CreditTransactionItem
from backend.data.spend_view import SpendView


class NamedTeam(BaseModel):
    # None for a private team its reader can't see.
    name: str | None
    is_private: bool


async def name_people_and_teams(
    items: list[CreditTransactionItem], view: SpendView
) -> list[CreditTransactionItem]:
    """*items* with the names of the people and teams they carry ids of, as the
    reader of *view* may know them, and which of them are the reader's own.

    Work keeps the name of whoever did it, also once they left. Credits given
    name their giver only while a member: an administrator of the platform gives
    them too, whom the organization doesn't know."""
    givers = {item.initiated_by_user_id for item in items if _is_given(item)}
    people, teams, members = await asyncio.gather(
        person_names(
            {item.initiated_by_user_id for item in items}, view.organization_id
        ),
        named_teams({item.team_id for item in items}, view),
        _current_members(givers, view.organization_id),
    )
    strangers = givers - members
    return [
        item.model_copy(
            update={
                "initiated_by_name": (
                    None
                    if _is_given(item) and item.initiated_by_user_id in strangers
                    else people.get(item.initiated_by_user_id or "")
                ),
                "initiated_by_you": item.initiated_by_user_id == view.user_id,
                "team_name": team.name if team else None,
                "team_is_private": team is not None and team.is_private,
            }
        )
        for item in items
        for team in [teams.get(item.team_id or "")]
    ]


def _is_given(item: CreditTransactionItem) -> bool:
    return item.transaction_type == CreditTransactionType.GRANT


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
    users, current = await asyncio.gather(
        User.prisma().find_many(where={"id": {"in": ids}}),
        _current_members(user_ids, organization_id),
    )
    names = {
        user.id: user.name or (user.email if user.id in current else None)
        for user in users
    }
    return {user_id: name for user_id, name in names.items() if name}


async def _current_members(user_ids: set[str | None], organization_id: str) -> set[str]:
    ids = sorted(user_id for user_id in user_ids if user_id)
    if not ids:
        return set()
    members = await OrgMember.prisma().find_many(
        where={
            "orgId": organization_id,
            "userId": {"in": ids},
            "status": OrgMemberStatus.ACTIVE,
        }
    )
    return {member.userId for member in members}


async def named_teams(
    team_ids: set[str | None], view: SpendView
) -> dict[str, NamedTeam]:
    """The teams of *view*'s organization, each with whether it is private; another
    organization's team isn't in it. A private team's name shows only to those who
    can see the team: whoever sees every charge, and the people in it now. Somebody
    who worked there and left keeps their charges, without the name it has today."""
    ids = sorted(team_id for team_id in team_ids if team_id)
    if not ids:
        return {}
    teams = await Team.prisma().find_many(
        where={"id": {"in": ids}, "orgId": view.organization_id}
    )
    return {
        team.id: NamedTeam(
            name=(
                team.name
                if view.every_charge
                or team.id in view.member_team_ids
                or team.joinPolicy == TeamJoinPolicy.OPEN
                else None
            ),
            is_private=team.joinPolicy != TeamJoinPolicy.OPEN,
        )
        for team in teams
    }
