"""A run's public link, end to end: only its own workflow's address changes it.

Through the real app, its sign-in and organization checks, and the executor.
Alice sent a run's public link to someone. A request naming that run under any
other address, another of Alice's workflows, one that doesn't exist, another
organization of Alice's or a colleague's session, must be refused and leave
the link that was sent out working: sharing again would replace it, and
unsharing would end it, with nobody having asked for either.
"""

import uuid
from collections.abc import AsyncIterator

import httpx
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import BaseModel

from backend.api.model import CreateGraph
from backend.api.rest_api import app
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.data import graph as graph_db
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer, wait_execution

NOTES = "what Alice's customer was sent"


class Member(BaseModel):
    user_id: str
    email: str


class Workflow(BaseModel):
    id: str
    version: int


class Shared(BaseModel):
    """Alice's run in an organization Bob is in too, and its public link."""

    alice: Member
    bob: Member
    org_id: str
    personal_org_id: str
    workflow: Workflow
    other_workflow: Workflow
    run: str
    token: str


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def client(server: SpinTestServer) -> AsyncIterator[httpx.AsyncClient]:
    # Restored, not cleared: the session's SpinTestServer keeps its own
    # get_user_id override on this app.
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            yield c
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


@pytest_asyncio.fixture(loop_scope="session")
async def shared(client: httpx.AsyncClient) -> AsyncIterator[Shared]:
    members: list[Member] = []
    try:
        for name in ("alice", "bob"):
            members.append(await _member(name))
        yield await _shared_run(client, *members)
    finally:
        await _clean_up(*members)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("method", ["POST", "DELETE"], ids=["share", "unshare"])
@pytest.mark.parametrize(
    "address", ["another workflow", "no workflow", "another organization", "colleague"]
)
async def test_a_link_already_sent_out_survives_a_request_at_a_wrong_address(
    client: httpx.AsyncClient, shared: Shared, method: str, address: str
):
    workflow = {
        "another workflow": shared.other_workflow.id,
        "no workflow": str(uuid.uuid4()),
    }.get(address, shared.workflow.id)
    refused = await _as(
        client,
        shared.bob if address == "colleague" else shared.alice,
        method,
        f"/api/graphs/{workflow}/executions/{shared.run}/share",
        org_id=(
            shared.personal_org_id
            if address == "another organization"
            else shared.org_id
        ),
    )

    assert refused.status_code == 404, refused.text
    assert await _served(client, shared.token) == [NOTES]
    stored = await prisma.models.AgentGraphExecution.prisma().find_unique_or_raise(
        where={"id": shared.run}
    )
    assert (stored.isShared, stored.shareToken) == (True, shared.token)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_organizations_owner_cannot_share_a_members_run(
    client: httpx.AsyncClient, shared: Shared
):
    """A run is private to whoever started it, and the organization's owner is
    no exception (`backend/data/run_visibility.py`)."""
    run, token = await _run_and_share(
        client, shared.bob, shared.org_id, shared.workflow
    )

    refused = await _as(
        client,
        shared.alice,
        "POST",
        f"/api/graphs/{shared.workflow.id}/executions/{run}/share",
        org_id=shared.org_id,
    )

    assert refused.status_code == 404, refused.text
    assert await _served(client, token) == [NOTES]


@pytest.mark.asyncio(loop_scope="session")
async def test_its_own_address_replaces_the_link_and_ends_it(
    client: httpx.AsyncClient, shared: Shared
):
    own = f"/api/graphs/{shared.workflow.id}/executions/{shared.run}/share"

    again = await _as(client, shared.alice, "POST", own, org_id=shared.org_id)
    assert again.status_code == 200, again.text
    replacement = again.json()["share_token"]
    assert await _served(client, shared.token) is None
    assert await _served(client, replacement) == [NOTES]

    ended = await _as(client, shared.alice, "DELETE", own, org_id=shared.org_id)
    assert ended.status_code == 204, ended.text
    assert await _served(client, replacement) is None


async def _served(client: httpx.AsyncClient, token: str) -> list | None:
    """What anyone holding the link reads there, or None once it is dead."""
    page = await client.get(f"/api/public/shared/{token}")
    assert page.status_code in (200, 404), page.text
    return page.json()["outputs"]["notes"] if page.is_success else None


async def _shared_run(client: httpx.AsyncClient, alice: Member, bob: Member) -> Shared:
    slug = f"acme-{uuid.uuid4().hex[:8]}"
    created = await _as(
        client, alice, "POST", "/api/orgs", json={"name": "Acme", "slug": slug}
    )
    assert created.status_code == 200, created.text
    org_id = created.json()["id"]
    invited = await _as(
        client,
        alice,
        "POST",
        f"/api/orgs/{org_id}/invitations",
        org_id=org_id,
        json={"email": bob.email},
    )
    assert invited.status_code == 200, invited.text
    accepted = await _as(
        client, bob, "POST", f"/api/invitations/{invited.json()['token']}/accept"
    )
    assert accepted.status_code == 200, accepted.text
    await prisma.models.OrgBalance.prisma().upsert(
        where={"orgId": org_id},
        data={
            "create": {"orgId": org_id, "balance": 10_000},
            "update": {"balance": 10_000},
        },
    )
    workflow = await _save_workflow(client, alice, org_id)
    other_workflow = await _save_workflow(client, alice, org_id)
    run, token = await _run_and_share(client, alice, org_id, workflow)
    personal = await prisma.models.Organization.prisma().find_first_or_raise(
        where={"bootstrapUserId": alice.user_id, "isPersonal": True}
    )
    return Shared(
        alice=alice,
        bob=bob,
        org_id=org_id,
        personal_org_id=personal.id,
        workflow=workflow,
        other_workflow=other_workflow,
        run=run,
        token=token,
    )


async def _run_and_share(
    client: httpx.AsyncClient, member: Member, org_id: str, workflow: Workflow
) -> tuple[str, str]:
    """A finished run of *member*'s and the token of its public link."""
    started = await _as(
        client,
        member,
        "POST",
        f"/api/graphs/{workflow.id}/execute/{workflow.version}",
        org_id=org_id,
        json={"inputs": {"brief": NOTES}, "credentials_inputs": {}},
    )
    assert started.status_code == 200, started.text
    run = started.json()["id"]
    await wait_execution(member.user_id, run, 60)
    link = await _as(
        client,
        member,
        "POST",
        f"/api/graphs/{workflow.id}/executions/{run}/share",
        org_id=org_id,
    )
    assert link.status_code == 200, link.text
    token = link.json()["share_token"]
    assert await _served(client, token) == [NOTES]
    return run, token


async def _save_workflow(
    client: httpx.AsyncClient, member: Member, org_id: str
) -> Workflow:
    """Its input straight to its output, at the organization's home."""
    nodes = [
        graph_db.Node(block_id=AgentInputBlock().id, input_default={"name": "brief"}),
        graph_db.Node(block_id=AgentOutputBlock().id, input_default={"name": "notes"}),
    ]
    link = graph_db.Link(
        source_id=nodes[0].id,
        sink_id=nodes[1].id,
        source_name="result",
        sink_name="value",
    )
    workflow = graph_db.Graph(
        name="Weekly notes", description="", nodes=nodes, links=[link]
    )
    saved = await _as(
        client,
        member,
        "POST",
        "/api/graphs",
        org_id=org_id,
        json=CreateGraph(graph=workflow).model_dump(mode="json"),
    )
    assert saved.status_code == 200, saved.text
    return Workflow(id=saved.json()["id"], version=saved.json()["version"])


async def _as(
    client: httpx.AsyncClient,
    member: Member,
    method: str,
    url: str,
    org_id: str | None = None,
    json: dict | None = None,
) -> httpx.Response:
    payload = {"sub": member.user_id, "role": "user", "email": member.email}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: member.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: member.user_id
    headers = {"X-Org-Id": org_id} if org_id else {}
    return await client.request(method, url, json=json, headers=headers)


async def _member(name: str) -> Member:
    email = f"share-address-{name}-{uuid.uuid4().hex[:8]}@example.com"
    user = await get_or_create_user({"sub": str(uuid.uuid4()), "email": email})
    return Member(user_id=user.id, email=email)


async def _clean_up(*members: Member) -> None:
    """The members, and every organization they belong to."""
    users = [member.user_id for member in members]
    memberships = await prisma.models.OrgMember.prisma().find_many(
        where={"userId": {"in": users}}
    )
    orgs = sorted({membership.orgId for membership in memberships})
    await prisma.models.User.prisma().delete_many(where={"id": {"in": users}})
    await prisma.models.LibraryAgent.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.AgentGraph.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.Organization.prisma().delete_many(where={"id": {"in": orgs}})
