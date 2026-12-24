"""A library PATCH that names a graph version and changes other fields, against
Postgres: both land together, or neither does."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import NamedTuple
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from backend.api.features.library import _schedule_info
from backend.api.features.library import db as library_db
from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.util.exceptions import NotAuthorizedError, NotFoundError

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


@pytest.fixture(autouse=True)
def _no_scheduler(monkeypatch: pytest.MonkeyPatch) -> None:
    """A library entry's read asks the scheduler for schedules; there are
    none."""
    scheduler = SimpleNamespace(
        get_graph_execution_schedules=AsyncMock(return_value=[])
    )
    monkeypatch.setattr(_schedule_info, "get_scheduler_client", lambda: scheduler)


class _Place(NamedTuple):
    org_id: str
    team_id: str


async def _saved(accounts: Accounts, me: Account, where: str) -> tuple[_Place, str]:
    """A workflow in *where*, at version 1, and the place it lives in."""
    if where == "personal":
        workflow = await accounts.workflow(me)
        return _Place(me.org_id, me.team_id), workflow.graph_id
    place = _Place(*await accounts.team_org(me))
    if where == "my own, in a team":
        return place, await accounts.own_workflow(me, *place)
    graph, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="The team's", description=""),
        me.user_id,
        organization_id=place.org_id,
        team_id=place.team_id,
    )
    return place, graph.id


async def _add_version(me: Account, graph_id: str, place: _Place) -> None:
    """Version 2 of the workflow, owned as version 1 is, saved in *place*."""
    first = await prisma.agentgraph.find_first_or_raise(
        where={"id": graph_id, "version": 1}
    )
    await prisma.agentgraph.create(
        data={
            "id": graph_id,
            "version": 2,
            "userId": first.userId,
            "ownerType": first.ownerType,
            "createdByUserId": me.user_id,
            "name": "Second version",
            "description": "",
            "organizationId": place.org_id,
            "teamId": place.team_id,
        }
    )


async def _entry_in(graph_id: str, place: _Place) -> str:
    row = await prisma.libraryagent.find_first_or_raise(
        where={"agentGraphId": graph_id, "organizationId": place.org_id}
    )
    return row.id


async def _entry_elsewhere(accounts: Accounts, me: Account, graph_id: str) -> str:
    """My entry for the same workflow in a second organization of mine."""
    org_id, team_id = await accounts.team_org(me)
    row = await prisma.libraryagent.create(
        data={
            "userId": me.user_id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return row.id


async def _state(library_agent_id: str) -> tuple[int, bool, bool]:
    row = await prisma.libraryagent.find_unique_or_raise(where={"id": library_agent_id})
    return row.agentGraphVersion, row.isFavorite, row.isArchived


@pytest.mark.parametrize("where", ["personal", "my own, in a team", "the team's"])
async def test_the_version_and_the_other_fields_land_together_or_not_at_all(
    accounts: Accounts, where: str
):
    me = await accounts.personal()
    place, graph_id = await _saved(accounts, me, where)
    entry_id = await _entry_in(graph_id, place)
    elsewhere_id = await _entry_elsewhere(accounts, me, graph_id)
    before = await _state(entry_id)
    patch = {
        "is_favorite": not before[1],
        "is_archived": True,
        "organization_id": place.org_id,
        "team_id_restriction": place.team_id,
        "organization_ids": frozenset({place.org_id}),
    }

    with pytest.raises(NotFoundError):
        await library_db.update_library_agent(
            entry_id, me.user_id, graph_version=2, **patch
        )
    assert await _state(entry_id) == before

    await _add_version(me, graph_id, place)
    updated = await library_db.update_library_agent(
        entry_id, me.user_id, graph_version=2, **patch
    )

    assert (updated.graph_version, updated.is_favorite) == (2, not before[1])
    assert await _state(entry_id) == (2, not before[1], True)
    # The same workflow's entry in another organization stays as it was.
    assert await _state(elsewhere_id) == (1, False, False)


async def test_a_version_in_another_organization_changes_nothing(accounts: Accounts):
    me = await accounts.personal()
    place, graph_id = await _saved(accounts, me, "personal")
    await _add_version(me, graph_id, _Place(*await accounts.team_org(me)))
    entry_id = await _entry_in(graph_id, place)
    before = await _state(entry_id)

    with pytest.raises(NotAuthorizedError):
        await library_db.update_library_agent(
            entry_id,
            me.user_id,
            graph_version=2,
            is_archived=True,
            organization_id=place.org_id,
            organization_ids=frozenset({place.org_id}),
        )

    assert await _state(entry_id) == before


async def test_a_member_who_left_the_team_changes_nothing(accounts: Accounts):
    owner, member = await accounts.personal(), await accounts.personal()
    place, graph_id = await _saved(accounts, owner, "the team's")
    await _add_version(owner, graph_id, place)
    await accounts.join(member, *place)
    entry_id = await _entry_in(graph_id, place)
    await prisma.teammember.delete_many(
        where={"teamId": place.team_id, "userId": member.user_id}
    )

    with pytest.raises((NotFoundError, NotAuthorizedError)):
        await library_db.update_library_agent(
            entry_id, member.user_id, graph_version=2, is_archived=True
        )

    assert await _state(entry_id) == (1, False, False)
