"""Two members of a team organization, end to end: a run stays its runner's.

Through the real app, its sign-in and organization checks, the executor, the
websocket's request handler and the External API. Alice makes a team
organization and invites Bob, who accepts. Alice saves a workflow at the
organization's home, where both open it. Alice runs it and the executor
finishes it: Bob can't list the run, open it, read its output, through the app
or the External API, or subscribe to it, while Alice reads its output. Then
the other way round: Bob's run is his alone, though Alice owns the
organization.
"""

import json
import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import httpx
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from fastapi import WebSocket
from prisma.enums import APIKeyPermission
from pydantic import BaseModel

import backend.data.redis_client as redis_client
from backend.api import ws_api
from backend.api.conn_manager import ConnectionManager
from backend.api.external import middleware, rate_limit
from backend.api.model import CreateGraph, WSMessage, WSMethod
from backend.api.rest_api import app
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.data import graph as graph_db
from backend.data.auth import api_key
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer, wait_execution


class Member(BaseModel):
    user_id: str
    email: str
    key: str = ""

    def payload(self) -> dict[str, str]:
        return {"sub": self.user_id, "role": "user", "email": self.email}


class Workflow(BaseModel):
    id: str
    version: int


class Reads(BaseModel):
    """What one member got back from each way of reading a run."""

    workflow: int
    listed: bool
    listed_for_workflow: bool
    opened: int
    output: list | None
    v1_results: int
    v2_run: int
    v2_listed: bool
    subscribed: bool


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch, mocker):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    # v1's per-key request counter lives in Redis; its own tests cover it.
    mocker.patch.object(rate_limit, "_incr_window", AsyncMock(return_value=1))
    middleware.holds_membership.cache_clear()
    yield
    middleware.holds_membership.cache_clear()


@pytest_asyncio.fixture(loop_scope="session")
async def client(server: SpinTestServer) -> AsyncIterator[httpx.AsyncClient]:
    # Restored, not cleared: the session's SpinTestServer keeps its own
    # get_user_id override on this app.
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest_asyncio.fixture(loop_scope="session")
async def members(server: SpinTestServer) -> AsyncIterator[tuple[Member, Member]]:
    """Alice and Bob. Afterwards they go, with every organization they're in."""
    alice, bob = await _member("alice"), await _member("bob")
    try:
        yield alice, bob
    finally:
        await _clean_up(alice, bob)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_run_in_a_team_organization_is_read_only_by_whoever_started_it(
    client: httpx.AsyncClient, members: tuple[Member, Member]
):
    alice, bob = members
    org_id = await _team_organization(client, alice, bob)
    for member in (alice, bob):
        member.key = await _key(member, org_id)
    graph = await _save_workflow(client, alice, org_id)

    for runner, other in ((alice, bob), (bob, alice)):
        notes = f"{runner.email}'s notes"
        run_id = await _run(client, runner, org_id, graph, notes)

        theirs = await _reads(client, other, org_id, graph, run_id)
        assert theirs == Reads(
            workflow=200,
            listed=False,
            listed_for_workflow=False,
            opened=404,
            output=None,
            v1_results=404,
            v2_run=404,
            v2_listed=False,
            subscribed=False,
        ), f"{other.email} reading {runner.email}'s run"
        own = await _reads(client, runner, org_id, graph, run_id)
        assert own == Reads(
            workflow=200,
            listed=True,
            listed_for_workflow=True,
            opened=200,
            output=[notes],
            v1_results=200,
            v2_run=200,
            v2_listed=True,
            subscribed=True,
        ), f"{runner.email} reading their own run"


async def _team_organization(
    client: httpx.AsyncClient, owner: Member, invitee: Member
) -> str:
    """Made by *owner*; *invitee* accepts an invitation and so joins its
    default team, as an emailed invitation would."""
    slug = f"private-runs-{uuid.uuid4().hex[:8]}"
    created = await _as(
        client, owner, "POST", "/api/orgs", json={"name": "Acme", "slug": slug}
    )
    assert created.status_code == 200, created.text
    org_id = created.json()["id"]
    invited = await _as(
        client,
        owner,
        "POST",
        f"/api/orgs/{org_id}/invitations",
        json={"email": invitee.email},
        headers={"X-Org-Id": org_id},
    )
    assert invited.status_code == 200, invited.text
    accepted = await _as(
        client, invitee, "POST", f"/api/invitations/{invited.json()['token']}/accept"
    )
    assert accepted.status_code == 200, accepted.text
    await prisma.models.OrgBalance.prisma().upsert(
        where={"orgId": org_id},
        data={
            "create": {"orgId": org_id, "balance": 10_000},
            "update": {"balance": 10_000},
        },
    )
    return org_id


async def _save_workflow(
    client: httpx.AsyncClient, member: Member, org_id: str
) -> Workflow:
    """Its input straight to its output, at the organization's home."""
    nodes = [
        graph_db.Node(block_id=AgentInputBlock().id, input_default={"name": "brief"}),
        graph_db.Node(block_id=AgentOutputBlock().id, input_default={"name": "notes"}),
    ]
    workflow = graph_db.Graph(
        name="Weekly notes",
        description="",
        nodes=nodes,
        links=[
            graph_db.Link(
                source_id=nodes[0].id,
                sink_id=nodes[1].id,
                source_name="result",
                sink_name="value",
            )
        ],
    )
    saved = await _as(
        client,
        member,
        "POST",
        "/api/graphs",
        json=CreateGraph(graph=workflow).model_dump(mode="json"),
        headers={"X-Org-Id": org_id},
    )
    assert saved.status_code == 200, saved.text
    return Workflow(id=saved.json()["id"], version=saved.json()["version"])


async def _run(
    client: httpx.AsyncClient,
    member: Member,
    org_id: str,
    graph: Workflow,
    notes: str,
) -> str:
    started = await _as(
        client,
        member,
        "POST",
        f"/api/graphs/{graph.id}/execute/{graph.version}",
        json={"inputs": {"brief": notes}, "credentials_inputs": {}},
        headers={"X-Org-Id": org_id},
    )
    assert started.status_code == 200, started.text
    run_id = started.json()["id"]
    await wait_execution(member.user_id, run_id, 60)
    return run_id


async def _reads(
    client: httpx.AsyncClient,
    member: Member,
    org_id: str,
    graph: Workflow,
    run_id: str,
) -> Reads:
    in_org = {"X-Org-Id": org_id}
    workflow = await _as(
        client, member, "GET", f"/api/graphs/{graph.id}", headers=in_org
    )
    every = await _as(client, member, "GET", "/api/executions", headers=in_org)
    of_workflow = await _as(
        client, member, "GET", f"/api/graphs/{graph.id}/executions", headers=in_org
    )
    opened = await _as(
        client,
        member,
        "GET",
        f"/api/graphs/{graph.id}/executions/{run_id}",
        headers=in_org,
    )
    by_key = {"X-API-Key": member.key}
    v1_results = await client.get(
        f"/external-api/v1/graphs/{graph.id}/executions/{run_id}/results",
        headers=by_key,
    )
    v2_run = await client.get(f"/api/v2/runs/{run_id}", headers=by_key)
    v2_listed = await client.get("/api/v2/runs", headers=by_key)
    for response in (every, of_workflow, v2_listed):
        assert response.status_code == 200, response.text
    return Reads(
        workflow=workflow.status_code,
        listed=run_id in {run["id"] for run in every.json()},
        listed_for_workflow=run_id
        in {run["id"] for run in of_workflow.json()["executions"]},
        opened=opened.status_code,
        output=opened.json()["outputs"].get("notes") if opened.is_success else None,
        v1_results=v1_results.status_code,
        v2_run=v2_run.status_code,
        v2_listed=run_id in v2_listed.text,
        subscribed=await _subscribes(member, run_id),
    )


async def _subscribes(member: Member, run_id: str) -> bool:
    """Whether the websocket's request handler accepts the member's
    subscription to the run, as the server answers a client asking for it.

    A subscription finds the run among the member's own runs (channels are per
    user), so this answer is the same with or without run_reader_filter."""
    manager = ConnectionManager()
    websocket = AsyncMock(spec=WebSocket)
    replies: list[dict] = []
    websocket.send_text = AsyncMock(
        side_effect=lambda text: replies.append(json.loads(text))
    )
    redis_client.get_redis.cache_clear()
    try:
        await ws_api._handle_request(
            manager,
            websocket,
            member.user_id,
            WSMessage(
                method=WSMethod.SUBSCRIBE_GRAPH_EXEC, data={"graph_exec_id": run_id}
            ),
            set(),
        )
    finally:
        await manager.disconnect_socket(websocket, user_id=member.user_id)
        redis_client.disconnect()
    (reply,) = replies
    return reply.get("success") is True


async def _as(
    client: httpx.AsyncClient, member: Member, method: str, url: str, **kwargs
) -> httpx.Response:
    app.dependency_overrides[get_jwt_payload] = member.payload
    app.dependency_overrides[get_user_id] = lambda: member.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: member.user_id
    return await client.request(method, url, **kwargs)


async def _member(name: str) -> Member:
    email = f"private-runs-{name}-{uuid.uuid4().hex[:8]}@example.com"
    user = await get_or_create_user({"sub": str(uuid.uuid4()), "email": email})
    return Member(user_id=user.id, email=email)


async def _clean_up(*members: Member) -> None:
    """The members, and every organization they belong to: the team one and
    their personal ones."""
    users = [member.user_id for member in members]
    memberships = await prisma.models.OrgMember.prisma().find_many(
        where={"userId": {"in": users}}
    )
    orgs = sorted({membership.orgId for membership in memberships})
    # Their runs and keys go with them; the organization's workflow and its
    # library entry go by the organization.
    await prisma.models.User.prisma().delete_many(where={"id": {"in": users}})
    await prisma.models.LibraryAgent.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.AgentGraph.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.Organization.prisma().delete_many(where={"id": {"in": orgs}})


async def _key(member: Member, org_id: str) -> str:
    _, plaintext = await api_key.create_api_key(
        name="private runs",
        user_id=member.user_id,
        permissions=list(APIKeyPermission),
        organization_id=org_id,
    )
    return plaintext
