"""A key pinned to a team lists exactly the workflows it opens by id, at the
version it opens them, end to end against Postgres.

`get_graph` (the by-id read) and `list_team_graphs_paginated` (the listing)
each resolve the team's own workflows, then the user's library entries there
that were submitted to the marketplace, then the team's grants. One set of
workflows drives both here: each path alone, each pair where two paths would
open different versions, and one of each path that belongs to the other team.
A change to either's order shows as a workflow listed at another version than
it opens, or opened and not listed.
"""

import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from prisma.enums import (
    GrantCapability,
    GrantPrincipalType,
    OwnerType,
    SubmissionStatus,
)
from prisma.models import AgentGraph
from pydantic import BaseModel

from backend.api.external.v2.app import v2_app
from backend.api.features.library._add_to_library import library_scope_key
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.org_migration import create_personal_org
from backend.data.organization_settings import with_company_workflow_managers
from backend.util.json import SafeJson

from .key_scope_test_support import clean_up, make_key

# Where each test workflow is, how it reaches team A (if it does), and the
# version a key pinned to A opens it at; None for one it can't open.
OWN = "own"  # A's own: v2 active over v1.
OWN_DRAFT = "own draft"  # A's own: v1 active, a newer v2 not.
OWN_OVER_GRANT = "own over grant"  # A's own at v2, and granted to A at v1.
IN_LIBRARY = "in library"  # B's, v2 active; v1 submitted, in A's library.
LIBRARY_OVER_GRANT = "library over grant"  # Home's; v1 in A's library, A follows v2.
GRANTED = "granted at v1"  # B's, v2 active; granted to A at v1.
GRANT_FOLLOWED = "grant followed"  # Home's, v2 active; A follows it.
GRANTED_TO_B = "granted to B"  # Home's; granted to B only.
IN_B_LIBRARY = "in B's library"  # B's; submitted, in the user's library in B.
LIBRARY_TWICE = "in library twice"  # Home's; v1 and v2 submitted, in A's library.
OWN_ELSEWHERE = (
    "own elsewhere"  # The user's own, in their personal org; in A's library.
)
OPENS = {
    OWN: 2,
    OWN_DRAFT: 1,
    OWN_OVER_GRANT: 2,
    IN_LIBRARY: 1,
    LIBRARY_OVER_GRANT: 1,
    GRANTED: 1,
    GRANT_FOLLOWED: 2,
    GRANTED_TO_B: None,
    IN_B_LIBRARY: None,
    LIBRARY_TWICE: 2,
    OWN_ELSEWHERE: None,
}


class World(BaseModel):
    org: str
    user: str
    team_a: str
    team_b: str
    pinned: dict[str, str]
    graphs: dict[str, str]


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
                await _clean_up(users, orgs)
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest_asyncio.fixture(loop_scope="session")
async def v2(world: World) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=v2_app), base_url="http://test"
    ) as client:
        yield client


@pytest.mark.asyncio(loop_scope="session")
async def test_the_listing_holds_what_the_key_opens_by_id(
    v2: httpx.AsyncClient, world: World
):
    """Each workflow listed opens by id at the version listed; each that
    opens by id is listed; the count and the pages hold that set."""
    pages = await _pages(v2, world.pinned)
    listed = {item["id"]: item["version"] for page in pages for item in page["items"]}
    opened: dict[str, int] = {}
    for graph_id in world.graphs.values():
        read = await v2.get(f"/graphs/{graph_id}", headers=world.pinned)
        assert read.status_code in (200, 404), read.text
        if read.status_code == 200:
            opened[graph_id] = read.json()["version"]

    assert listed == opened
    assert {page["total_count"] for page in pages} == {len(opened)}
    assert opened == {
        world.graphs[name]: version
        for name, version in OPENS.items()
        if version is not None
    }


async def _pages(v2: httpx.AsyncClient, headers: dict[str, str]) -> list[dict]:
    """Every page of the listing, two workflows a page."""
    pages: list[dict] = []
    params: dict[str, str | int] = {"limit": 2}
    while True:
        page = await v2.get("/graphs", params=params, headers=headers)
        assert page.status_code == 200, page.text
        pages.append(page.json())
        if not (cursor := page.json()["next_cursor"]):
            return pages
        params = {"limit": 2, "cursor": cursor}


async def _build_world(users: list[str], orgs: list[str]) -> World:
    suffix = uuid.uuid4().hex[:8]
    user = f"team-listing-{suffix}"
    await prisma.user.create(data={"id": user, "email": f"{user}@example.com"})
    users.append(user)
    org = await prisma.organization.create(
        data={
            "name": f"Team listing {suffix}",
            "slug": f"team-listing-{suffix}",
            # Its plain members save in its home as well.
            "settings": SafeJson(with_company_workflow_managers({}, "MEMBERS")),
        }
    )
    orgs.append(org.id)
    await prisma.orgmember.create(
        data={"orgId": org.id, "userId": user, "status": "ACTIVE"}
    )
    personal = (await create_personal_org(user, user, user)).id
    orgs.append(personal)
    personal_team = await prisma.team.find_first(
        where={"orgId": personal, "isDefault": True}
    )
    assert personal_team is not None
    team_a, team_b = [await _team(org.id, user, name) for name in ("Team A", "Team B")]
    await prisma.profile.create(
        data={
            "userId": user,
            "name": "Creator",
            "username": f"team-listing-{suffix}",
            "description": "",
            "links": [],
        }
    )
    places = {"a": team_a, "b": team_b, "home": None}
    graphs = {
        OWN: await _workflow(user, org.id, places["a"], versions=2),
        OWN_DRAFT: await _workflow(user, org.id, places["a"], versions=2, active=1),
        OWN_OVER_GRANT: await _workflow(user, org.id, places["a"], versions=2),
        IN_LIBRARY: await _workflow(user, org.id, places["b"], versions=2),
        LIBRARY_OVER_GRANT: await _workflow(user, org.id, places["home"], versions=2),
        GRANTED: await _workflow(user, org.id, places["b"], versions=2),
        GRANT_FOLLOWED: await _workflow(user, org.id, places["home"], versions=2),
        GRANTED_TO_B: await _workflow(user, org.id, places["home"], versions=1),
        IN_B_LIBRARY: await _workflow(user, org.id, places["b"], versions=1),
        LIBRARY_TWICE: await _workflow(user, org.id, places["home"], versions=2),
        OWN_ELSEWHERE: await _workflow(user, personal, personal_team.id, versions=1),
    }
    for name, version, team in (
        (IN_LIBRARY, 1, team_a),
        (LIBRARY_OVER_GRANT, 1, team_a),
        (IN_B_LIBRARY, 1, team_b),
        (LIBRARY_TWICE, 1, team_a),
        (LIBRARY_TWICE, 2, team_a),
        (OWN_ELSEWHERE, 1, team_a),
    ):
        await _in_library(user, org.id, team, graphs[name], version)
    for name, version, team, follow in (
        (OWN_OVER_GRANT, 1, team_a, False),
        (LIBRARY_OVER_GRANT, 2, team_a, True),
        (GRANTED, 1, team_a, False),
        (GRANT_FOLLOWED, 2, team_a, True),
        (GRANTED_TO_B, 1, team_b, True),
    ):
        await _grant(user, org.id, team, graphs[name], version, follow)
    # A grant to a person that names team A's id: a listing reads a team's
    # grants alone, as no read by id resolves one of another kind.
    await _grant(
        user,
        org.id,
        team_a,
        await _workflow(user, org.id, places["home"], versions=1),
        1,
        False,
        principal=GrantPrincipalType.USER,
    )
    return World(
        org=org.id,
        user=user,
        team_a=team_a,
        team_b=team_b,
        pinned={"X-API-Key": await make_key(user, org.id, team_a)},
        graphs=graphs,
    )


async def _team(org_id: str, user: str, name: str) -> str:
    team = await prisma.team.create(data={"name": name, "orgId": org_id})
    await prisma.teammember.create(
        data={"teamId": team.id, "userId": user, "status": "ACTIVE"}
    )
    return team.id


async def _workflow(
    user: str, org: str, team: str | None, *, versions: int, active: int = 0
) -> str:
    """A workflow of *team* (or the organization's home) with *versions*
    versions, version *active* active: the newest by default."""
    first = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name=f"Workflow {uuid.uuid4().hex[:6]}", description=""),
            user,
        ),
        user,
        organization_id=org,
        team_id=team,
    )
    row = await AgentGraph.prisma().find_unique(
        where={"graphVersionId": {"id": first.id, "version": first.version}}
    )
    assert row is not None
    for version in range(2, versions + 1):
        await AgentGraph.prisma().create(
            data={
                "id": row.id,
                "version": version,
                "name": row.name,
                "isActive": False,
                "ownerType": row.ownerType,
                "userId": row.userId,
                "createdByUserId": row.createdByUserId,
                "organizationId": row.organizationId,
                "teamId": row.teamId,
            }
        )
    await AgentGraph.prisma().update_many(
        where={"id": row.id}, data={"isActive": False}
    )
    await AgentGraph.prisma().update_many(
        where={"id": row.id, "version": active or versions}, data={"isActive": True}
    )
    return row.id


async def _in_library(
    user: str, org: str, team: str, graph_id: str, version: int
) -> None:
    """*graph_id* at *version* submitted to the marketplace, and in *user*'s
    library in *team*."""
    graph = await AgentGraph.prisma().find_unique(
        where={"graphVersionId": {"id": graph_id, "version": version}}
    )
    assert graph is not None
    # One listing a workflow, a version of it for each version submitted.
    listing = await prisma.storelisting.find_first(
        where={"agentGraphId": graph_id}
    ) or await prisma.storelisting.create(
        data={
            "slug": f"team-listing-{uuid.uuid4().hex[:8]}",
            "agentGraphId": graph_id,
            "owningUserId": user,
            "owningOrgId": graph.organizationId,
        }
    )
    await prisma.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            # A listing version is where its workflow is.
            "organizationId": graph.organizationId,
            "teamId": graph.teamId,
            "version": version,
            "agentGraphId": graph_id,
            "agentGraphVersion": version,
            "name": "Listed",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.PENDING,
        }
    )
    await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.USER,
            "userId": user,
            "agentGraphId": graph_id,
            "agentGraphVersion": version,
            "isCreatedByUser": False,
            "organizationId": org,
            "teamId": team,
            "scopeKey": library_scope_key(org, team),
        }
    )


async def _grant(
    user: str,
    org: str,
    team: str,
    graph_id: str,
    version: int,
    follow: bool,
    principal: GrantPrincipalType = GrantPrincipalType.TEAM,
) -> None:
    await prisma.agentgraphgrant.create(
        data={
            "agentGraphId": graph_id,
            "agentGraphVersion": version,
            "followLatest": follow,
            "principalType": principal,
            "principalId": team,
            "capability": GrantCapability.VIEW,
            "organizationId": org,
            "createdByUserId": user,
        }
    )


async def _clean_up(users: list[str], orgs: list[str]) -> None:
    """What `clean_up` can't delete first: grants and listings point at the
    workflows."""
    await prisma.agentgraphgrant.delete_many(where={"organizationId": {"in": orgs}})
    await prisma.storelistingversion.delete_many(where={"organizationId": {"in": orgs}})
    await prisma.storelisting.delete_many(where={"owningUserId": {"in": users}})
    await prisma.profile.delete_many(where={"userId": {"in": users}})
    await clean_up(users, orgs)
