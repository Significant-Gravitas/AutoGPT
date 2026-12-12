"""Who each of an organization's charges was for, and the team it was in."""

import asyncio

from prisma.models import Team, User

from backend.data.model import CreditTransactionItem


async def name_people_and_teams(
    items: list[CreditTransactionItem], reader_id: str
) -> list[CreditTransactionItem]:
    """*items* with the names of the people and teams they carry ids of, and
    which of them are *reader_id*'s own."""
    people, teams = await asyncio.gather(
        person_names({item.initiated_by_user_id for item in items}),
        team_names({item.team_id for item in items}),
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


async def person_names(user_ids: set[str | None]) -> dict[str, str]:
    """Each account's name, else its email. An account that has since been
    deleted has none."""
    ids = sorted(user_id for user_id in user_ids if user_id)
    if not ids:
        return {}
    users = await User.prisma().find_many(where={"id": {"in": ids}})
    return {user.id: user.name or user.email for user in users}


async def team_names(team_ids: set[str | None]) -> dict[str, str]:
    ids = sorted(team_id for team_id in team_ids if team_id)
    if not ids:
        return {}
    teams = await Team.prisma().find_many(where={"id": {"in": ids}})
    return {team.id: team.name for team in teams}
