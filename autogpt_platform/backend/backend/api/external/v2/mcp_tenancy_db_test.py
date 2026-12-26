"""What the MCP server's id check reads (`mcp_tenancy.py`), against Postgres:
every library entry and workflow an id names that the user may reach, which
is their own and those a team or an organization owns where they are an
active member; none where they aren't, or no longer are."""

import uuid
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
import pytest_mock
from pydantic import BaseModel

from backend.api.features.library.db import get_library_agent_scopes_by_any_id
from backend.data.db import prisma
from backend.data.graph import get_owned_graph_scopes
from backend.data.org_migration import create_personal_org

from .key_scope_test_support import Rows, clean_up, make_rows

# The user's own rows in their personal organization, their team's in a
# company one, and the rows of a company they were never in and one they left.
MINE, TEAM, STRANGER, LEFT = "mine", "team", "stranger", "left"


class World(BaseModel):
    user: str
    scopes: dict[str, tuple[str | None, str | None]]
    rows: dict[str, Rows]


@pytest.fixture(autouse=True)
def no_background_work(mocker: pytest_mock.MockFixture) -> None:
    mocker.patch("backend.api.features.library.db.add_generated_agent_image")
    mocker.patch("backend.api.features.library.db.schedule_library_agent_embedding")


@pytest_asyncio.fixture(loop_scope="session")
async def world() -> AsyncIterator[World]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    users: list[str] = []
    orgs: list[str] = []
    try:
        yield await _build_world(users, orgs)
    finally:
        try:
            if prisma.is_connected():
                await clean_up(users, orgs)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_id_names_the_entries_its_user_may_reach(world: World):
    """By an entry's own id or by its graph's."""
    asked = [world.rows[p].entry for p in world.rows] + [
        world.rows[p].graph for p in world.rows
    ]

    named = await get_library_agent_scopes_by_any_id(world.user, asked)

    assert named == {
        getattr(world.rows[place], field): [world.scopes[place]]
        for place in (MINE, TEAM)
        for field in ("entry", "graph")
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_an_id_names_the_workflows_its_user_may_reach(world: World):
    named = await get_owned_graph_scopes(
        world.user, [rows.graph for rows in world.rows.values()]
    )

    assert named == {
        world.rows[place].graph: world.scopes[place] for place in (MINE, TEAM)
    }


async def _build_world(users: list[str], orgs: list[str]) -> World:
    suffix = uuid.uuid4().hex[:8]
    user, other = f"mcp-ids-{suffix}", f"mcp-ids-other-{suffix}"
    for person in (user, other):
        await prisma.user.create(data={"id": person, "email": f"{person}@example.com"})
        users.append(person)
    personal = (await create_personal_org(user, user, user)).id
    orgs.append(personal)
    home = await prisma.team.find_first(where={"orgId": personal, "isDefault": True})
    assert home is not None
    scopes: dict[str, tuple[str | None, str | None]] = {MINE: (personal, home.id)}
    rows = {MINE: await make_rows(user, personal, home.id, MINE, company=False)}
    for place in (TEAM, STRANGER, LEFT):
        # The other person makes the rows of the two companies the user isn't in.
        maker = user if place == TEAM else other
        org = await prisma.organization.create(
            data={"name": f"MCP ids {place}", "slug": f"mcp-ids-{place}-{suffix}"}
        )
        orgs.append(org.id)
        team = await prisma.team.create(data={"name": "Team", "orgId": org.id})
        for person in {maker, user} if place == LEFT else {maker}:
            await prisma.orgmember.create(
                data={"orgId": org.id, "userId": person, "status": "ACTIVE"}
            )
            await prisma.teammember.create(
                data={"teamId": team.id, "userId": person, "status": "ACTIVE"}
            )
        scopes[place] = (org.id, team.id)
        rows[place] = await make_rows(maker, org.id, team.id, place, company=True)
    await prisma.orgmember.update_many(
        where={"orgId": scopes[LEFT][0], "userId": user}, data={"status": "REMOVED"}
    )
    return World(user=user, scopes=scopes, rows=rows)
