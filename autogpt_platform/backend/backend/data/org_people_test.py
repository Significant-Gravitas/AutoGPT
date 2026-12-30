"""The names an organization's charges and spend show."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import TeamJoinPolicy
from prisma.models import Team

from backend.data import org_people


@pytest.mark.asyncio
async def test_a_team_is_named_only_within_its_organization(mocker):
    """A team id from another organization's ledger gets no name here."""
    teams = MagicMock()
    teams.find_many = AsyncMock(
        return_value=[
            Team.model_construct(
                id="alpha", name="Alpha", orgId="org", joinPolicy=TeamJoinPolicy.OPEN
            )
        ]
    )
    mocker.patch.object(org_people.Team, "prisma", return_value=teams)

    names = await org_people.team_names({"alpha", "elsewhere", None}, "org")

    assert names == {"alpha": "Alpha"}
    teams.find_many.assert_awaited_once_with(
        where={"id": {"in": ["alpha", "elsewhere"]}, "orgId": "org"}
    )


@pytest.mark.asyncio
async def test_no_teams_need_no_lookup(mocker):
    teams = MagicMock()
    teams.find_many = AsyncMock()
    mocker.patch.object(org_people.Team, "prisma", return_value=teams)

    assert await org_people.team_names({None}, "org") == {}
    teams.find_many.assert_not_awaited()
