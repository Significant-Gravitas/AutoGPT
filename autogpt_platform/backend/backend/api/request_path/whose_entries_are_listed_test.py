"""The library lists what its reader can open, end to end through the real app: of the
entries in a team or at the organization's home, their own and those kept for everyone
there, and never one a colleague added for themselves. The search, the counts and the
favorites agree with the list."""

import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission, OwnerType
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.features.library import db as library_db
from backend.api.features.search import service as search_service
from backend.api.request_path.conftest import USER_HEADER, Account, Accounts
from backend.api.request_path.team_experts_test import _listing
from backend.data import graph as graph_db
from backend.data.auth.api_key import create_api_key
from backend.data.db import prisma
from backend.data.profile import ensure_profile

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Company(BaseModel):
    owner: Account
    lead: Account
    adder: Account
    colleague: Account
    org_id: str
    general: str
    design: str
    listing_id: str

    def in_design(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.design)

    def at_home(self, person: Account) -> dict[str, str]:
        return {**person.signed_in(), "X-Org-Id": self.org_id}


class Seen(BaseModel):
    """What one person's library shows them, by the names of the entries."""

    listed: list[str]
    total: int
    # In the library's search, and in the one at the top of every page.
    found: list[str]
    found_from_the_top: list[str]
    # By an API key of theirs for the same place.
    by_key: list[str]
    favorites: list[str]
    counted: int


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest.fixture(autouse=True)
def nothing_in_the_background(mocker: MockerFixture) -> None:
    """A saved workflow gets its picture and its place in the search after the answer."""
    mocker.patch.object(library_db, "add_generated_agent_image", AsyncMock())
    mocker.patch.object(library_db, "schedule_library_agent_embedding")


@pytest.fixture(autouse=True)
def nothing_from_the_marketplace(mocker: MockerFixture) -> None:
    """The search at the top asks the marketplace too, whose listings are everybody's,
    and an embedding service."""
    mocker.patch.object(search_service, "_search_bucket", AsyncMock(return_value=[]))


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts) -> AsyncIterator[Company]:
    """Design has a lead and two members; the organization's owner isn't in it."""
    owner, lead, adder, colleague, publisher = [
        await accounts.personal() for _ in range(5)
    ]
    org_id, general = await accounts.team_org(owner)
    for person in (lead, adder, colleague):
        await accounts.join(person, org_id, general)
    design = await accounts.team(org_id, lead)
    await prisma.teammember.update_many(
        where={"teamId": design}, data={"isAdmin": True}
    )
    for person in (adder, colleague):
        await _joins(design, person)
    await ensure_profile(publisher.user_id, f"{publisher.user_id}@example.com")
    yield Company(
        owner=owner,
        lead=lead,
        adder=adder,
        colleague=colleague,
        org_id=org_id,
        general=general,
        design=design,
        listing_id=await _listing(accounts, publisher, "Zebra finder"),
    )
    await prisma.libraryagent.delete_many(where={"organizationId": org_id})
    await prisma.storelisting.delete_many(where={"owningUserId": publisher.user_id})


NOTHING = Seen(
    listed=[],
    total=0,
    found=[],
    found_from_the_top=[],
    by_key=[],
    favorites=[],
    counted=0,
)


@pytest.mark.parametrize("where", ["the team", "the organization's home"])
async def test_a_marketplace_workflow_somebody_added_is_listed_to_them_alone(
    api: httpx.AsyncClient, company: Company, where: str
) -> None:
    here = company.in_design if where == "the team" else company.at_home
    entry = await _adds(api, company, here(company.adder))
    await _joins(company.design, company.owner)

    mine = ["Zebra finder"]
    assert await _seen(api, here(company.adder)) == Seen(
        listed=mine,
        total=1,
        found=mine,
        found_from_the_top=mine,
        by_key=mine,
        favorites=mine,
        counted=1,
    )
    for person in (company.colleague, company.lead, company.owner):
        opened = await api.get(f"/api/library/agents/{entry}", headers=here(person))
        assert opened.status_code == 404
        assert await _seen(api, here(person)) == NOTHING
        # Nor with every team of theirs in one list.
        assert await _seen(api, company.at_home(person)) == NOTHING

    # So a colleague adds it for themselves, and each has their own.
    own = await _adds(api, company, here(company.colleague))
    assert own != entry
    assert (await _seen(api, here(company.colleague))).listed == mine
    assert (await _seen(api, here(company.adder))).total == 1


async def test_what_the_team_keeps_is_listed_to_everyone_in_it(
    api: httpx.AsyncClient, company: Company
) -> None:
    """Made or imported there, or kept for an expert of the team. Older work that is
    still its maker's own is listed to them, until they give it to the team."""
    for source, name in (("builder", "Made here"), ("upload", "Imported")):
        await _saves(api, name, company.in_design(company.adder), source)
    experts = await _adds(api, company, company.in_design(company.adder))
    await prisma.libraryagent.update(
        where={"id": experts},
        data={"userId": None, "ownerType": OwnerType.TEAM, "isFavorite": False},
    )
    older = await _older_work(company)
    teams = ["Imported", "Made here", "Zebra finder"]

    for person in (company.colleague, company.lead):
        seen = await _seen(api, company.in_design(person))
        assert (seen.listed, seen.total, seen.counted) == (teams, 3, 3)
        assert (seen.by_key, seen.found_from_the_top) == (teams, ["Zebra finder"])
        assert await _workflow_count(api, company, person) == 3
    makers = await _seen(api, company.in_design(company.adder))
    assert (makers.listed, makers.counted) == (sorted([*teams, "Older work"]), 4)
    assert await _workflow_count(api, company, company.adder) == 4

    given = await api.post(
        f"/api/graphs/{older}/give-to-team", headers=company.in_design(company.adder)
    )
    assert given.is_success, given.text
    seen = await _seen(api, company.in_design(company.colleague))
    assert (seen.total, seen.counted) == (4, 4)
    assert await _workflow_count(api, company, company.colleague) == 4


async def test_the_owner_outside_the_team_counts_what_the_team_keeps(
    api: httpx.AsyncClient, company: Company
) -> None:
    await _adds(api, company, company.in_design(company.adder))
    await _saves(api, "Made here", company.in_design(company.adder), "builder")

    assert await _workflow_count(api, company, company.owner) == 1
    assert await _seen(api, company.at_home(company.owner)) == NOTHING
    refused = await api.get(
        "/api/library/agents", headers=company.in_design(company.owner)
    )
    assert refused.status_code == 403, refused.text


async def _joins(team_id: str, person: Account) -> None:
    await prisma.teammember.create(
        data={"teamId": team_id, "userId": person.user_id, "status": "ACTIVE"}
    )


async def _adds(
    api: httpx.AsyncClient, company: Company, headers: dict[str, str]
) -> str:
    """The marketplace workflow, added and made a favorite; its entry."""
    added = await api.post(
        "/api/library/agents",
        json={"store_listing_version_id": company.listing_id},
        headers=headers,
    )
    assert added.status_code == 201, added.text
    entry = added.json()
    assert entry["owner_type"] == "USER"
    favored = await api.patch(
        f"/api/library/agents/{entry['id']}",
        json={"is_favorite": True},
        headers=headers,
    )
    assert favored.status_code == 200, favored.text
    return entry["id"]


async def _saves(
    api: httpx.AsyncClient, name: str, headers: dict[str, str], source: str
) -> None:
    graph = graph_db.Graph(name=name, description="")
    saved = await api.post(
        "/api/graphs",
        json={"graph": graph.model_dump(mode="json"), "source": source},
        headers=headers,
    )
    assert saved.status_code == 200, saved.text


async def _older_work(company: Company) -> str:
    """As saved before a team owned new work there."""
    graph_id = str(uuid.uuid4())
    place = {"organizationId": company.org_id, "teamId": company.design}
    await prisma.agentgraph.create(
        data={
            "id": graph_id,
            "userId": company.adder.user_id,
            "createdByUserId": company.adder.user_id,
            "name": "Older work",
            "description": "",
            **place,
        }
    )
    await prisma.libraryagent.create(
        data={
            "userId": company.adder.user_id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "isCreatedByUser": True,
            **place,
        }
    )
    return graph_id


async def _seen(api: httpx.AsyncClient, headers: dict[str, str]) -> Seen:
    async def read(path: str, **params: str) -> dict[str, Any]:
        answered = await api.get(path, params=params, headers=headers)
        assert answered.status_code == 200, answered.text
        return answered.json()

    def names(answer: dict[str, Any]) -> list[str]:
        return sorted(entry["name"] for entry in answer["agents"])

    whole = await read("/api/library/agents")
    from_the_top = await read("/api/search/global", q="zebra")
    return Seen(
        found_from_the_top=[found["title"] for found in from_the_top["agents"]],
        by_key=await _listed_by_key(api, headers),
        listed=names(whole),
        total=whole["pagination"]["total_items"],
        found=names(await read("/api/library/agents", search_term="zebra")),
        favorites=names(await read("/api/library/agents/favorites")),
        counted=(await read("/api/builder/counts"))["my_agents"],
    )


async def _listed_by_key(api: httpx.AsyncClient, headers: dict[str, str]) -> list[str]:
    _, key = await create_api_key(
        name="whose entries",
        user_id=headers[USER_HEADER],
        permissions=[APIKeyPermission.READ_LIBRARY],
        organization_id=headers["X-Org-Id"],
        team_id_restriction=headers.get("X-Team-Id"),
    )
    answered = await api.get("/api/v2/library/agents", headers={"X-API-Key": key})
    assert answered.status_code == 200, answered.text
    return sorted(entry["name"] for entry in answered.json()["items"])


async def _workflow_count(
    api: httpx.AsyncClient, company: Company, person: Account
) -> int | None:
    answered = await api.get(
        f"/api/orgs/{company.org_id}/workspaces",
        params={"detail": "full"},
        headers=person.headers(company.org_id, company.general),
    )
    assert answered.status_code == 200, answered.text
    counts = {team["id"]: team["workflow_count"] for team in answered.json()}
    return counts[company.design]
