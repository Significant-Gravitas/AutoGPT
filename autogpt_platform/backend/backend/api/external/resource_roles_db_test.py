"""Org and team roles on the External API, end to end: the real v1 and v2 apps,
real API keys, and membership rows in Postgres.

A billing manager, of the organization or of a team, is a member like any
other there, so their key reaches the organization's workflows, runs and
library as a member's does, on v1, v2 and MCP, and still reads the
organization's credits. Nothing else widens: runs stay private to whoever
started them, and a key pinned to a team reaches that team's rows alone,
whatever its owner's role.

These tests need only Postgres, so they connect Prisma themselves.
"""

import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission, OwnerType
from pydantic import BaseModel

from backend.api.external import rate_limit
from backend.api.external.fastapi_app import external_api
from backend.api.external.v2.app import v2_app
from backend.api.external.v2.mcp_server import (
    ExternalAPITokenVerifier,
    TenantedAccessToken,
)
from backend.api.features.library._add_to_library import library_scope_key
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.data.org_migration import create_personal_org
from backend.data.organization_settings import with_company_workflow_managers
from backend.util.json import SafeJson

GRAPH = {"name": "From a key", "description": "", "nodes": [], "links": []}
SECRET = "notes only the owner should read"


class World(BaseModel):
    """One shared org with two teams, Squad and Other. ``org_billing`` manages
    the org's billing and is a plain member of Squad; ``team_billing`` is a
    plain org member who also manages Squad's billing. Only the owner is in
    Other."""

    org: str
    team: str
    other_team: str
    owner: str
    member: str
    org_billing: str
    team_billing: str
    owner_graph: str
    other_graph: str
    owner_team_run: str
    owner_home_run: str
    keys: dict[str, str]
    team_keys: dict[str, str]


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
                # A team's or the org's workflows and entries have no person,
                # so they go by their organization.
                await prisma.libraryagent.delete_many(
                    where={
                        "OR": [
                            {"userId": {"in": users}},
                            {"organizationId": {"in": orgs}},
                        ]
                    }
                )
                await prisma.agentgraph.delete_many(
                    where={
                        "OR": [
                            {"userId": {"in": users}},
                            {"organizationId": {"in": orgs}},
                        ]
                    }
                )
                await prisma.user.delete_many(where={"id": {"in": users}})
                await prisma.organization.delete_many(where={"id": {"in": orgs}})
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


async def _build_world(users: list[str], orgs: list[str]) -> World:
    suffix = uuid.uuid4().hex[:8]
    owner, member, org_billing, team_billing = [
        await _user(f"{role}-{suffix}", users)
        for role in ("owner", "member", "orgbill", "teambill")
    ]
    for user_id in users:
        orgs.append((await create_personal_org(user_id, user_id, user_id)).id)
    org = await prisma.organization.create(
        data={
            "name": f"Key roles {suffix}",
            "slug": f"key-roles-{suffix}",
            # Its home is every member's to save in, as a billing manager's.
            "settings": SafeJson(with_company_workflow_managers({}, "MEMBERS")),
        }
    )
    orgs.append(org.id)
    team = await prisma.team.create(data={"name": "Squad", "orgId": org.id})
    other_team = await prisma.team.create(data={"name": "Other", "orgId": org.id})
    for user_id, org_flags, team_flags in (
        (owner, {"isOwner": True, "isAdmin": True}, {"isAdmin": True}),
        (member, {}, {}),
        (org_billing, {"isBillingManager": True}, {}),
        (team_billing, {}, {"isBillingManager": True}),
    ):
        await prisma.orgmember.create(
            data={"orgId": org.id, "userId": user_id, "status": "ACTIVE", **org_flags}
        )
        await prisma.teammember.create(
            data={
                "teamId": team.id,
                "userId": user_id,
                "status": "ACTIVE",
                **team_flags,
            }
        )
    await prisma.teammember.create(
        data={"teamId": other_team.id, "userId": owner, "status": "ACTIVE"}
    )
    graph = await _team_workflow(owner, org.id, team.id, "Briefing")
    other_graph = await _team_workflow(owner, org.id, other_team.id, "Elsewhere")
    return World(
        org=org.id,
        team=team.id,
        other_team=other_team.id,
        owner=owner,
        member=member,
        org_billing=org_billing,
        team_billing=team_billing,
        owner_graph=graph.id,
        other_graph=other_graph.id,
        owner_team_run=await _run(owner, graph, org.id, team.id),
        owner_home_run=await _run(owner, graph, org.id, None),
        keys={
            who: await _key(user_id, org.id)
            for who, user_id in (
                ("member", member),
                ("org_billing", org_billing),
                ("team_billing", team_billing),
            )
        },
        team_keys={
            who: await _key(user_id, org.id, team.id)
            for who, user_id in (
                ("member", member),
                ("org_billing", org_billing),
                ("team_billing", team_billing),
            )
        },
    )


async def _user(tag: str, users: list[str]) -> str:
    user_id = f"key-roles-{tag}"
    await prisma.user.create(data={"id": user_id, "email": f"{user_id}@example.com"})
    users.append(user_id)
    return user_id


async def _team_workflow(
    owner: str, organization_id: str, team_id: str, name: str
) -> graph_db.GraphModel:
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name=name, description="Summarises the week"), owner
        ),
        owner,
        organization_id=organization_id,
        team_id=team_id,
    )
    # A run is only created for a workflow in a library. New work in a team
    # belongs to the team, so the entry is the team's, not its author's.
    await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": organization_id,
            "teamId": team_id,
            "scopeKey": library_scope_key(organization_id, team_id),
        }
    )
    return graph


async def _run(user_id: str, graph, organization_id: str, team_id: str | None) -> str:
    run = await execution_db.create_graph_execution(
        graph_id=graph.id,
        graph_version=graph.version,
        starting_nodes_input=[],
        inputs={"brief": SECRET},
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
    )
    return run.id


async def _key(user_id: str, organization_id: str, team_id: str | None = None) -> str:
    _, plaintext = await api_key.create_api_key(
        name="roles",
        user_id=user_id,
        permissions=list(APIKeyPermission),
        organization_id=organization_id,
        team_id_restriction=team_id,
    )
    return plaintext


@pytest_asyncio.fixture(loop_scope="session")
async def v2(world: World) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=v2_app), base_url="http://test"
    ) as client:
        yield client


@pytest_asyncio.fixture(loop_scope="session")
async def v1(world: World) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=external_api), base_url="http://test"
    ) as client:
        yield client


@pytest.fixture(autouse=True)
def no_background_work(mocker):
    mocker.patch("backend.api.features.library.db.add_generated_agent_image")
    mocker.patch("backend.api.features.library.db.schedule_library_agent_embedding")
    # v1's per-key request counter lives in Redis; its own tests cover it.
    mocker.patch.object(rate_limit, "_incr_window", return_value=1)
    # The scheduler is a service of its own, an RPC away, which these tests
    # don't start: it holds no schedules.
    scheduler = MagicMock()
    scheduler.get_graph_execution_schedules = AsyncMock(return_value=[])
    mocker.patch(
        "backend.api.external.v2.schedules.get_scheduler_client",
        return_value=scheduler,
    )


# What a key reads of the organization's workflows, runs, library and
# schedules, at the org's home or in the team the request names.
READS = (
    "GET /graphs",
    "GET /runs",
    "GET /library/agents",
    "GET /library/folders",
    "GET /library/presets",
    "GET /schedules",
    "GET /runs/reviews",
)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_org_billing_managers_key_reaches_what_a_members_does(
    v2: httpx.AsyncClient, world: World
):
    """And still reads the organization's credits, which a member's doesn't;
    the owner's runs stay the owner's."""
    billing = {"X-API-Key": world.keys["org_billing"]}
    member = {"X-API-Key": world.keys["member"]}

    for headers in (billing, {**billing, "X-Team-Id": world.team}):
        for call in READS:
            response = await v2.request(*call.split(" ", 1), headers=headers)
            assert response.status_code == 200, f"{call}: {response.text}"
    owners_run = await v2.get(f"/runs/{world.owner_home_run}", headers=billing)
    created = await v2.post("/graphs", headers=billing, json=GRAPH)
    in_team = await v2.post(
        "/graphs", headers={**billing, "X-Team-Id": world.team}, json=GRAPH
    )
    credits, members_credits = (
        await v2.get("/credits", headers=billing),
        await v2.get("/credits", headers=member),
    )

    assert owners_run.status_code == 404, owners_run.text
    assert SECRET not in owners_run.text
    assert (created.status_code, in_team.status_code) == (201, 201)
    assert await _workflows(world.org_billing, world.org) == 2
    assert await _workflows(world.org_billing, world.org, world.team) == 1
    assert (credits.status_code, members_credits.status_code) == (200, 403)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_billing_managers_key_reaches_the_team_as_a_members_does(
    v2: httpx.AsyncClient, world: World
):
    """Whether the team comes from the request or is pinned on the key. The
    owner's run in the team stays the owner's: a run is private to whoever
    started it."""
    for who in ("team_billing", "member"):
        by_header = {"X-API-Key": world.keys[who], "X-Team-Id": world.team}
        pinned = {"X-API-Key": world.team_keys[who]}
        for headers in (by_header, pinned):
            listed = await v2.get("/runs", headers=headers)
            read = await v2.get(f"/runs/{world.owner_team_run}", headers=headers)
            workflows = await v2.get("/graphs", headers=headers)
            created = await v2.post("/graphs", headers=headers, json=GRAPH)

            assert listed.status_code == 200, listed.text
            assert world.owner_team_run not in listed.text
            assert read.status_code == 404, read.text
            assert SECRET not in read.text
            assert workflows.status_code == 200, workflows.text
            assert world.owner_graph in {g["id"] for g in workflows.json()["items"]}
            assert created.status_code == 201, created.text
    for user in (world.team_billing, world.member):
        assert await _workflows(user, world.org, world.team) == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_a_key_pinned_to_a_team_stays_there_whatever_its_owners_role(
    v2: httpx.AsyncClient, world: World
):
    """A billing manager's pinned key reaches no further than a member's: not
    another team's workflow, not the org's home, and no other team asked for
    by header."""
    for who in ("org_billing", "team_billing", "member"):
        pinned = {"X-API-Key": world.team_keys[who]}

        listed = await v2.get("/graphs", headers=pinned)
        elsewhere = await v2.get(f"/graphs/{world.other_graph}", headers=pinned)
        home_run = await v2.get(f"/runs/{world.owner_home_run}", headers=pinned)
        other_team = await v2.get(
            "/graphs", headers={**pinned, "X-Team-Id": world.other_team}
        )

        assert listed.status_code == 200, listed.text
        assert world.other_graph not in {g["id"] for g in listed.json()["items"]}
        assert elsewhere.status_code == 404, (who, elsewhere.text)
        assert home_run.status_code == 404, (who, home_run.text)
        assert other_team.status_code == 403, (who, other_team.text)


@pytest.mark.asyncio(loop_scope="session")
async def test_v1_gives_a_billing_managers_key_its_workflow_routes(
    v1: httpx.AsyncClient, world: World
):
    """As a plain member's: it creates workflows, and the owner's run stays
    the owner's."""
    results = (
        f"/v1/graphs/{world.owner_graph}/executions/{world.owner_home_run}/results"
    )
    for key in (
        world.keys["org_billing"],
        world.team_keys["team_billing"],
        world.keys["member"],
    ):
        headers = {"X-API-Key": key}
        identity = await v1.get("/v1/me", headers=headers)
        created = await v1.post("/v1/graphs", headers=headers, json=GRAPH)
        owners_run = await v1.get(results, headers=headers)

        assert identity.status_code == 200, identity.text
        assert created.status_code == 201, created.text
        assert owners_run.status_code == 404, owners_run.text
        assert SECRET not in owners_run.text
    assert await _workflows(world.org_billing, world.org) == 1
    assert await _workflows(world.team_billing, world.org, world.team) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_an_mcp_token_of_a_billing_manager_acts_where_its_key_does(world: World):
    """The MCP server reads the tenant once per request, and holds a billing
    manager's token to it as it does a member's: a key pinned to a team stays
    there."""
    verifier = ExternalAPITokenVerifier()

    org_billing = await verifier.verify_token(world.keys["org_billing"])
    team_billing = await verifier.verify_token(world.team_keys["team_billing"])
    member = await verifier.verify_token(world.team_keys["member"])

    assert isinstance(org_billing, TenantedAccessToken)
    assert (org_billing.organization_id, org_billing.team_id_restriction) == (
        world.org,
        None,
    )
    for pinned in (team_billing, member):
        assert isinstance(pinned, TenantedAccessToken)
        assert (pinned.team_id, pinned.team_id_restriction) == (world.team, world.team)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_keys_folder_goes_only_into_its_teams_folders(
    v2: httpx.AsyncClient, world: World
):
    """A folder made inside another takes the parent's team, so a key pinned to
    a team makes one only inside that team's folders. To it, a folder of
    another team, even one the user is on, or of the org's home, isn't found."""
    key = {"X-API-Key": world.team_keys["member"]}
    own = await _folder(world.member, world.org, world.team)
    elsewhere = [
        await _folder(world.member, world.org, await _team(world, world.member)),
        await _folder(world.member, world.org, None),
    ]

    created = await v2.post(
        "/library/folders", headers=key, json={"name": "Acme", "parent_id": own}
    )
    refused = [
        await v2.post(
            "/library/folders", headers=key, json={"name": "Acme", "parent_id": parent}
        )
        for parent in elsewhere
    ]

    assert created.status_code == 201, created.text
    assert created.json()["team_id"] == world.team
    for response in refused:
        assert response.status_code == 404, response.text
    assert await _folders(world.member) == 4


@pytest.mark.asyncio(loop_scope="session")
async def test_an_org_keys_folder_goes_only_into_the_orgs_home_folders(
    v2: httpx.AsyncClient, world: World
):
    """A key acting in the org's home makes a folder only inside one of the
    home's own: to it, a team's folder isn't found, even one of a team the
    user works in, and a billing manager's key is answered as a member's."""
    member = {"X-API-Key": world.keys["member"]}
    team_billing = {"X-API-Key": world.keys["team_billing"]}
    home = await _folder(world.member, world.org, None)
    in_team = await _folder(world.member, world.org, world.team)
    billing_managers = await _folder(world.team_billing, world.org, world.team)
    before = {who: await _folders(who) for who in (world.member, world.team_billing)}

    created = await v2.post(
        "/library/folders", headers=member, json={"name": "Acme", "parent_id": home}
    )
    refused = [
        await v2.post(
            "/library/folders",
            headers=headers,
            json={"name": "Acme", "parent_id": parent},
        )
        for headers, parent in ((member, in_team), (team_billing, billing_managers))
    ]

    assert created.status_code == 201, created.text
    assert created.json()["team_id"] is None
    for response in refused:
        assert response.status_code == 404, response.text
    assert await _folders(world.member) == before[world.member] + 1
    assert await _folders(world.team_billing) == before[world.team_billing]


async def _team(world: World, *members: str) -> str:
    """Another team in the world's org, with *members* on it."""
    team = await prisma.team.create(data={"name": "Ops", "orgId": world.org})
    for user_id in members:
        await prisma.teammember.create(
            data={"teamId": team.id, "userId": user_id, "status": "ACTIVE"}
        )
    return team.id


async def _folder(user_id: str, organization_id: str, team_id: str | None) -> str:
    """A parent folder, written straight to the database: the route under test
    makes the child."""
    folder = await prisma.libraryfolder.create(
        data={
            "name": f"Clients {uuid.uuid4().hex[:8]}",
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
        }
    )
    return folder.id


async def _folders(user_id: str) -> int:
    return await prisma.libraryfolder.count(where={"userId": user_id})


async def _workflows(user_id: str, organization_id: str, team_id: str | None = None):
    """The workflows *user_id* made there. New work in a team organization
    belongs to its team or to the org, so it has no `userId`; its maker is
    `createdByUserId`."""
    where = {"createdByUserId": user_id, "organizationId": organization_id}
    if team_id:
        where["teamId"] = team_id
    return await prisma.agentgraph.count(where=where)
