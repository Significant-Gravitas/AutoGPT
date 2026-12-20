"""A v2 search pages and counts only what the key reaches, end to end
against Postgres: library agents and workspace files it can't reach, ranked
above the ones it can, take no place on a page and no part in the count.

The search runs on text alone here (no embedding model), so a match's rank
is how often it says the word searched for.
"""

import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
import pytest_mock
from prisma.enums import ContentType, OwnerType
from prisma.errors import UniqueViolationError
from pydantic import BaseModel

from backend.api.external.v2.app import v2_app
from backend.api.features.library._add_to_library import library_scope_key
from backend.api.features.search.embeddings import (
    EMBEDDING_DIM,
    store_content_embedding,
)
from backend.data import graph as graph_db
from backend.data.db import prisma

from .key_scope_test_support import clean_up, make_key

WORD = "quarterly"
# Where each match is; the key pinned to team A reaches A's only, the other
# key all of its organization's and the user's untagged ones.
A, B, HOME, ELSEWHERE, UNTAGGED = "a", "b", "home", "elsewhere", "untagged"


class World(BaseModel):
    user: str
    orgs: list[str]
    pinned: dict[str, str]
    unpinned: dict[str, str]
    matches: dict[str, list[str]]

    def at(self, *places: str) -> set[str]:
        return {match for place in places for match in self.matches[place]}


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
                await prisma.unifiedcontentembedding.delete_many(
                    where={"userId": {"in": users}}
                )
                await clean_up(users, orgs)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest.fixture(autouse=True)
def text_only(mocker: pytest_mock.MockFixture) -> None:
    mocker.patch(
        "backend.api.features.search.hybrid_search.embed_query",
        new_callable=AsyncMock,
        return_value=None,
    )
    mocker.patch("backend.api.external.v2.search.enforce", new_callable=AsyncMock)


@pytest_asyncio.fixture(loop_scope="session")
async def v2(world: World) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=v2_app), base_url="http://test"
    ) as client:
        yield client


@pytest.mark.xfail(
    strict=True,
    raises=UniqueViolationError,
    reason="One person's entry for a version in three places needs data step "
    "3 to drop the old per-person key (data_steps/20261219150000_data_step_3).",
)
@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    ("key", "places"),
    [("pinned", (A,)), ("unpinned", (A, B, HOME, UNTAGGED))],
)
async def test_a_search_pages_and_counts_only_what_the_key_reaches(
    v2: httpx.AsyncClient, world: World, key: str, places: tuple[str, ...]
):
    """One page as long as what the key reaches holds all of it, ahead of
    the better-ranked matches it doesn't, and the count is of it alone."""
    reached = world.at(*places)

    found = await v2.get(
        "/search",
        params={
            "query": WORD,
            "content_types": ["LIBRARY_AGENT", "WORKSPACE_FILE"],
            "limit": len(reached),
        },
        headers=getattr(world, key),
    )

    assert found.status_code == 200, found.text
    assert {item["content_id"] for item in found.json()["items"]} == reached
    assert found.json()["total_count"] == len(reached)


async def _build_world(users: list[str], orgs: list[str]) -> World:
    suffix = uuid.uuid4().hex[:8]
    user = f"search-reach-{suffix}"
    await prisma.user.create(data={"id": user, "email": f"{user}@example.com"})
    users.append(user)
    org, other = [await _org(user, f"{name}-{suffix}", orgs) for name in ("o", "x")]
    team_a, team_b = [await _team(org, user, name) for name in ("A", "B")]
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name="Quarterly workflow", description=""), user
        ),
        user,
        organization_id=org,
        team_id=team_a,
    )
    workspace = await prisma.userworkspace.create(data={"userId": user})
    scopes: dict[str, tuple[str | None, str | None]] = {
        A: (org, team_a),
        B: (org, team_b),
        HOME: (org, None),
        ELSEWHERE: (other, None),
        UNTAGGED: (None, None),
    }
    matches: dict[str, list[str]] = {place: [] for place in scopes}
    for place, (organization_id, team_id) in scopes.items():
        # The ones the pinned key can't reach say the word more, so rank first.
        times = 1 if place == A else 5
        if place in (A, B, HOME):
            entry = await prisma.libraryagent.create(
                data={
                    "ownerType": OwnerType.USER,
                    "userId": user,
                    "agentGraphId": graph.id,
                    "agentGraphVersion": graph.version,
                    "isCreatedByUser": False,
                    "organizationId": organization_id,
                    "teamId": team_id,
                    "scopeKey": library_scope_key(organization_id, team_id),
                }
            )
            await _index(ContentType.LIBRARY_AGENT, entry.id, user, times)
            matches[place].append(entry.id)
        file = await prisma.userworkspacefile.create(
            data={
                "workspaceId": workspace.id,
                "name": f"{place}.txt",
                "path": f"/{place}.txt",
                "storagePath": f"local/{suffix}/{place}.txt",
                "mimeType": "text/plain",
                "sizeBytes": 1,
                "organizationId": organization_id,
                "teamId": team_id,
            }
        )
        await _index(ContentType.WORKSPACE_FILE, file.id, user, times)
        matches[place].append(file.id)
    return World(
        user=user,
        orgs=orgs,
        pinned={"X-API-Key": await make_key(user, org, team_a)},
        unpinned={"X-API-Key": await make_key(user, org)},
        matches=matches,
    )


async def _org(user: str, slug: str, orgs: list[str]) -> str:
    org = await prisma.organization.create(
        data={"name": f"Search reach {slug}", "slug": f"search-reach-{slug}"}
    )
    orgs.append(org.id)
    await prisma.orgmember.create(
        data={"orgId": org.id, "userId": user, "status": "ACTIVE"}
    )
    return org.id


async def _team(org: str, user: str, name: str) -> str:
    team = await prisma.team.create(data={"name": f"Team {name}", "orgId": org})
    await prisma.teammember.create(
        data={"teamId": team.id, "userId": user, "status": "ACTIVE"}
    )
    return team.id


async def _index(content_type: ContentType, content_id: str, user: str, times: int):
    """A search row for the user's row *content_id*, saying the word *times*
    times."""
    await store_content_embedding(
        content_type=content_type,
        content_id=content_id,
        embedding=[float(i % 10) / 10.0 for i in range(EMBEDDING_DIM)],
        searchable_text=" ".join([WORD] * times + ["report"]),
        user_id=user,
    )
