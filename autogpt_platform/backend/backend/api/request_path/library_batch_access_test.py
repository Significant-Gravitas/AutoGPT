"""The batch read of the library gives a person the entries that
`GET /library/agents/{id}` gives them, and no others. A request to
`GET /library/agents/batch` gets those of the place it names; a caller inside the
backend that names none gets those of every place. End to end through the real app and
Postgres."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OrgMemberStatus, OwnerType
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.features.library import model as library_model
from backend.api.features.library._get_many import get_library_agents_by_ids
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.google.sheets import GoogleSheetsReadBlock
from backend.data import graph as graph_db
from backend.data import tenancy
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

SUSPENDED = {"status": OrgMemberStatus.SUSPENDED}
# Told apart on purpose: a card shows every run, and asks no more of the marketplace.
TOLD_APART = {"execution_count", "store_listing_version_id"}
PICKED_FILE = {
    "_credentials_id": "a-login",
    "id": "a-file",
    "name": "Budget.xlsx",
    "mimeType": "application/vnd.google-apps.spreadsheet",
}


class Entry(BaseModel):
    id: str
    place: str
    # A colleague's own is in no one else's library.
    shown: bool = True


class Scene(BaseModel):
    """Entries of one person's own: in their space, in an organization's home and in
    two teams there, and in a team of another organization. Beside them, wherever there
    are colleagues, one that the team or organization owns and one of a colleague's."""

    person: Account
    org_id: str
    other_org_id: str
    places: dict[str, tuple[str, str | None]]
    entries: dict[str, Entry]

    def headers(self, place: str) -> dict[str, str]:
        org, team = self.places[place]
        headers = self.person.headers(org, team)
        if team is None:
            del headers["X-Team-Id"]
        return headers

    def ids(self) -> list[str]:
        return [entry.id for entry in self.entries.values()]


@pytest_asyncio.fixture(loop_scope="session")
async def scene(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> AsyncIterator[Scene]:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    person, owner = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    other_org_id, others_general = await accounts.team_org(owner)
    await accounts.join(person, org_id, general)
    await accounts.join(person, other_org_id, others_general)
    squad = await accounts.team(org_id, owner)
    await prisma.teammember.create(data={"teamId": squad, "userId": person.user_id})
    places: dict[str, tuple[str, str | None]] = {
        "own space": (person.org_id, person.team_id),
        "home": (org_id, None),
        "general": (org_id, general),
        "squad": (org_id, squad),
        "other organization": (other_org_id, others_general),
    }
    entries: dict[str, Entry] = {}
    for name, place in places.items():
        mine = await _entry(name, place, person)
        entries[f"mine, {name}"] = Entry(id=mine, place=name)
        if name == "own space":
            continue
        shared = await _entry(name, place, None)
        entries[f"shared, {name}"] = Entry(id=shared, place=name)
        colleagues = await _entry(name, place, owner)
        entries[f"a colleague's, {name}"] = Entry(
            id=colleagues, place=name, shown=False
        )
    yield Scene(
        person=person,
        org_id=org_id,
        other_org_id=other_org_id,
        places=places,
        entries=entries,
    )


every_change = pytest.mark.parametrize(
    ("change", "lost"),
    [
        ("nothing", set()),
        ("suspended in the organization", {"home", "general", "squad"}),
        ("removed from the organization", {"home", "general", "squad"}),
        ("the organization deleted", {"home", "general", "squad"}),
        ("suspended in the team", {"squad"}),
        ("removed from the team", {"squad"}),
        ("the team archived", {"squad"}),
    ],
)
# An organization open with no team shows its home and the person's teams there.
SHOWN_WITH_NO_TEAM = {"home", "general", "squad"}


@every_change
async def test_a_request_gets_what_the_single_read_gives_in_the_place_it_names(
    api: httpx.AsyncClient, scene: Scene, change: str, lost: set[str]
) -> None:
    await _apply(change, scene)

    for place in scene.places:
        headers = scene.headers(place)
        seen = (SHOWN_WITH_NO_TEAM if place == "home" else {place}) - lost
        expected = [e.id for e in scene.entries.values() if e.shown and e.place in seen]

        batch = await api.get(
            "/api/library/agents/batch", params={"ids": scene.ids()}, headers=headers
        )
        # Someone who may not open the place at all is refused.
        assert batch.status_code in ((200, 403) if place in lost else (200,))
        found = (
            {entry["id"]: entry for entry in batch.json()} if batch.is_success else {}
        )
        assert list(found) == expected, place

        for name, entry in scene.entries.items():
            one = await api.get(f"/api/library/agents/{entry.id}", headers=headers)
            assert (one.status_code == 200) is (entry.id in expected), (place, name)
            if one.is_success:
                assert _compared(found[entry.id]) == _compared(one.json()), (
                    place,
                    name,
                )


@every_change
async def test_a_caller_that_names_no_organization_gets_every_place_still_open(
    scene: Scene, change: str, lost: set[str]
) -> None:
    await _apply(change, scene)

    found = await get_library_agents_by_ids(scene.ids(), scene.person.user_id)

    assert [entry.id for entry in found] == [
        e.id for e in scene.entries.values() if e.shown and e.place not in lost
    ]


async def test_a_teams_entry_shows_no_file_picked_in_a_members_own_workflow(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    """The team has a workflow that the reader published, which runs another one, each
    with a file they picked. In their own entry for it they still have both."""
    person, squad = scene.person, scene.places["squad"]
    graph = await _with_picked_files(person)
    teams = await _entry("the team's", squad, None, graph)
    mine = await _entry("mine", squad, person, graph)

    shown = mocker.spy(library_model.LibraryAgent, "from_db")

    batch = await api.get(
        "/api/library/agents/batch",
        params={"ids": [teams, mine]},
        headers=scene.headers("squad"),
    )

    assert [entry["id"] for entry in batch.json()] == [teams, mine]
    files = {
        call.args[0].id: [
            node.input_default["spreadsheet"]
            for part in (call.kwargs["graph"], *call.kwargs["graph"].sub_graphs)
            for node in part.nodes
            if "spreadsheet" in node.input_default
        ]
        for call in shown.call_args_list
    }
    assert files == {teams: [None, None], mine: [PICKED_FILE, PICKED_FILE]}


async def test_all_places_are_checked_in_one_query(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[Any] = []
    real = tenancy.prisma.query_raw

    async def query_raw(query: Any, *args: Any, **kwargs: Any) -> Any:
        if query == tenancy._LIVE_MEMBERSHIPS:
            asked.append(args)
        return await real(query, *args, **kwargs)

    monkeypatch.setattr(tenancy.prisma, "query_raw", query_raw)

    found = await get_library_agents_by_ids(scene.ids(), scene.person.user_id)

    assert len(found) == 9
    assert len(asked) == 1


def _compared(entry: dict[str, Any]) -> dict[str, Any]:
    return {field: value for field, value in entry.items() if field not in TOLD_APART}


async def _entry(
    name: str,
    place: tuple[str, str | None],
    person: Account | None,
    graph: graph_db.GraphModel | None = None,
) -> str:
    """An entry of *person*'s, or of the team or organization there, for *graph* or for a
    workflow of its own."""
    org, team = place
    owned: dict[str, Any] = {"organizationId": org, "teamId": team}
    if person is not None:
        owned["userId"] = person.user_id
    else:
        owned["ownerType"] = OwnerType.TEAM if team else OwnerType.ORG
    graph_id, version = (graph.id, graph.version) if graph else (None, 1)
    if graph_id is None:
        graph_id = (await prisma.agentgraph.create(data={**owned, "name": name})).id
    entry = await prisma.libraryagent.create(
        data={**owned, "agentGraphId": graph_id, "agentGraphVersion": version}
    )
    return entry.id


async def _with_picked_files(person: Account) -> graph_db.GraphModel:
    """A workflow in *person*'s own space that reads a file and runs another that does
    too."""

    async def saved(name: str, *nodes: graph_db.Node) -> graph_db.GraphModel:
        graph = graph_db.Graph(name=name, description="", nodes=list(nodes))
        return await graph_db.create_graph(
            graph_db.make_graph_model(graph, person.user_id),
            person.user_id,
            organization_id=person.org_id,
            team_id=person.team_id,
        )

    def reading() -> graph_db.Node:
        return graph_db.Node(
            block_id=GoogleSheetsReadBlock().id,
            input_default={"spreadsheet": PICKED_FILE, "range": "A1"},
        )

    inner = await saved("Inner", reading())
    running = graph_db.Node(
        block_id=AgentExecutorBlock().id,
        input_default={
            "user_id": person.user_id,
            "graph_id": inner.id,
            "graph_version": inner.version,
            "inputs": {},
            "input_schema": {},
            "output_schema": {},
        },
    )
    return await saved("Outer", reading(), running)


async def _apply(change: str, scene: Scene) -> None:
    person = {"userId": scene.person.user_id}
    in_org = {"orgId": scene.org_id, **person}
    in_team = {"teamId": scene.places["squad"][1] or "", **person}
    now = datetime.now(UTC)
    if change == "suspended in the organization":
        await prisma.orgmember.update_many(where=in_org, data=SUSPENDED)
    elif change == "removed from the organization":
        await prisma.orgmember.delete_many(where=in_org)
    elif change == "the organization deleted":
        await prisma.organization.update(
            where={"id": scene.org_id}, data={"deletedAt": now}
        )
    elif change == "suspended in the team":
        await prisma.teammember.update_many(where=in_team, data=SUSPENDED)
    elif change == "removed from the team":
        await prisma.teammember.delete_many(where=in_team)
    elif change == "the team archived":
        await prisma.team.update(
            where={"id": in_team["teamId"]}, data={"archivedAt": now}
        )
    else:
        assert change == "nothing"
