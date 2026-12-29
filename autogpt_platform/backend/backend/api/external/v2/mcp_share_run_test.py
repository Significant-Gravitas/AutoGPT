"""An MCP client shares a run as a public page and stops sharing it.

End to end, on both protocol eras (2026-07-28's `server/discover` and the
older `initialize` handshake): the MCP SDK's own client calls the platform's
app over HTTP at its MCP endpoint, with a real credential (an OAuth sign-in,
an OAuth token issued before the server asked for Share Run, or an API key),
and every row is in Postgres. The public page is read from the route the
share page loads it from, signed out.
"""

import json
import re
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import urlparse

import httpx2
import prisma.models
import pytest
import pytest_asyncio
from mcp.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.auth import OAuthClientMetadata, OAuthToken
from mcp.types.version import LATEST_HANDSHAKE_VERSION, LATEST_MODERN_VERSION
from prisma.enums import APIKeyPermission
from pydantic import BaseModel

from backend.api.external.v2.mcp_oauth_test_helpers import (
    REDIRECT_URI,
    Storage,
    own_address,
    sign_in,
)
from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.external.v2.mcp_server import mcp_mount, mcp_resource_url
from backend.api.features import oauth_registration
from backend.api.features.graph_executions import sharing
from backend.api.features.orgs.db import get_user_default_team
from backend.api.rest_api import app
from backend.blocks.io import AgentOutputBlock
from backend.data import execution as execution_db
from backend.data.auth import api_key, oauth
from backend.data.org_migration import create_personal_org
from backend.data.sharing.tokens import SHARE_TOKEN_PATTERN
from backend.util.test import SpinTestServer

SHARE_TOOLS = {"share_run", "unshare_run"}
GREETING = "Hello, Ada!"

ERAS = pytest.mark.parametrize(
    "mode, era",
    [("auto", LATEST_MODERN_VERSION), ("legacy", LATEST_HANDSHAKE_VERSION)],
    ids=["2026-07-28", "handshake"],
)


class Person(BaseModel):
    user_id: str
    org_id: str
    team_id: str
    run_id: str


@pytest_asyncio.fixture(loop_scope="session")
async def owner(server: SpinTestServer) -> Person:
    """A person with a run in their own organization, whose output greets Ada."""
    return await _person()


@pytest_asyncio.fixture(loop_scope="session")
async def someone_else(server: SpinTestServer) -> Person:
    return await _person()


@pytest_asyncio.fixture(loop_scope="session")
async def signed_in(
    owner: Person, monkeypatch: pytest.MonkeyPatch, fresh_registration_limits: None
) -> AsyncIterator[OAuthToken]:
    """The owner's tokens from an MCP sign-in, as a client gets them: it
    registers itself, asks for what the server's metadata lists, and the
    owner approves on the consent page."""
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", True
    )
    storage = Storage(None)
    try:
        await sign_in(
            owner.user_id,
            storage,
            OAuthClientMetadata(
                redirect_uris=[REDIRECT_URI],
                token_endpoint_auth_method="none",
                client_name="MCP share test client",
            ),
            monkeypatch,
        )
        assert storage.tokens is not None
        yield storage.tokens
    finally:
        if storage.client_info:
            await prisma.models.OAuthApplication.prisma().delete_many(
                where={"clientId": storage.client_info.client_id}
            )


@pytest.mark.asyncio(loop_scope="session")
@ERAS
async def test_a_signed_in_client_shares_a_run_and_then_stops_sharing_it(
    owner: Person, signed_in: OAuthToken, mode: str, era: str
):
    """The sign-in asks for Share Run, the link the client gets opens the run's
    shared page to anyone, and once the share stops the page is not found."""
    assert "SHARE_RUN" in (signed_in.scope or "").split()

    async with _mcp(signed_in.access_token, mode) as client:
        assert client.protocol_version == era
        listed = await _listed(client)
        shared_failed, shared = await _call(client, "share_run", owner.run_id)
        assert not shared_failed, shared
        page = await _open(shared["share_url"])
        unshared_failed, unshared = await _call(client, "unshare_run", owner.run_id)

    assert SHARE_TOOLS <= listed
    assert shared["type"] == "run_share" and shared["shared"] is True
    page_path = urlparse(shared["share_url"]).path
    assert page_path.startswith("/share/")
    assert re.fullmatch(SHARE_TOKEN_PATTERN, page_path.removeprefix("/share/"))
    assert page.status_code == 200, page.text
    assert page.json()["id"] == owner.run_id
    assert page.json()["outputs"] == {"greeting": [GREETING]}
    assert not unshared_failed, unshared
    assert unshared["shared"] is False
    assert (await _open(shared["share_url"])).status_code == 404


@pytest.mark.asyncio(loop_scope="session")
@ERAS
async def test_sharing_a_run_again_gives_a_new_link_and_the_old_one_stops_working(
    owner: Person, mode: str, era: str
):
    key = await _key(owner, [APIKeyPermission.READ_RUN, APIKeyPermission.SHARE_RUN])

    async with _mcp(key, mode) as client:
        _, first = await _call(client, "share_run", owner.run_id)
        _, second = await _call(client, "share_run", owner.run_id)

    assert second["share_url"] != first["share_url"]
    assert (await _open(first["share_url"])).status_code == 404
    page = await _open(second["share_url"])
    assert page.status_code == 200, page.text
    assert page.json()["id"] == owner.run_id


@pytest.mark.asyncio(loop_scope="session")
@ERAS
@pytest.mark.parametrize(
    "whose", ["someone else's", "the caller's own, in another organization"]
)
async def test_a_run_the_credential_cannot_reach_is_neither_shared_nor_unshared(
    owner: Person, someone_else: Person, mode: str, era: str, whose: str
):
    """Answered as a run that doesn't exist, so the reply doesn't say it does,
    and its share is left as it was."""
    if whose == "someone else's":
        run_id, run_owner = someone_else.run_id, someone_else.user_id
    else:
        elsewhere = await _another_org(owner, isOwner=True, isAdmin=True)
        run_id, run_owner = await _run(owner.user_id, elsewhere), owner.user_id
    link = sharing.share_url(await sharing.share_execution(run_owner, run_id))
    key = await _key(owner, [APIKeyPermission.READ_RUN, APIKeyPermission.SHARE_RUN])

    async with _mcp(key, mode) as client:
        share_failed, share = await _call(client, "share_run", run_id)
        unshare_failed, unshare = await _call(client, "unshare_run", run_id)

    for failed, reply in ((share_failed, share), (unshare_failed, unshare)):
        assert failed
        assert reply["error"] == "execution_not_found"
        assert reply["message"] == f"Execution '{run_id}' not found"
    page = await _open(link)
    assert page.status_code == 200, page.text
    assert page.json()["id"] == run_id


@pytest.mark.asyncio(loop_scope="session")
@ERAS
async def test_a_sign_in_without_share_run_neither_lists_nor_runs_the_tools(
    owner: Person, mode: str, era: str
):
    """As a client signed in before the server asked for Share Run holds:
    every other permission the server asks for, and not that one."""
    token = await _token_without(owner, APIKeyPermission.SHARE_RUN)
    link = sharing.share_url(await sharing.share_execution(owner.user_id, owner.run_id))

    async with _mcp(token, mode) as client:
        listed = await _listed(client)
        share = await client.call_tool("share_run", {"run_id": owner.run_id})
        unshare = await client.call_tool("unshare_run", {"run_id": owner.run_id})

    assert "view_agent_output" in listed
    assert not SHARE_TOOLS & listed
    for result in (share, unshare):
        assert result.is_error
        assert "Missing required permission(s): SHARE_RUN" in result.content[0].text
    assert (await _open(link)).status_code == 200


@pytest.mark.asyncio(loop_scope="session")
@ERAS
async def test_a_key_without_read_run_neither_shares_nor_stops_a_share(
    owner: Person, mode: str, era: str
):
    """The public page shows the run's outputs, so a key that can't read them
    can't share them, nor stop a share, as over REST's share routes in both
    directions."""
    key = await _key(owner, [APIKeyPermission.SHARE_RUN])
    link = sharing.share_url(await sharing.share_execution(owner.user_id, owner.run_id))

    async with _mcp(key, mode) as client:
        listed = await _listed(client)
        share = await client.call_tool("share_run", {"run_id": owner.run_id})
        unshare = await client.call_tool("unshare_run", {"run_id": owner.run_id})

    assert not SHARE_TOOLS & listed
    for result in (share, unshare):
        assert result.is_error
        assert "Missing required permission(s): READ_RUN" in result.content[0].text
    assert (await _open(link)).status_code == 200


async def _person() -> Person:
    """A person with a run in their personal organization's default team,
    where personal rows live."""
    user_id = str(uuid.uuid4())
    await prisma.models.User.prisma().create(
        data={"id": user_id, "email": f"share-run-{user_id}@example.com"}
    )
    await create_personal_org(user_id, user_id, user_id)
    org_id, team_id = await get_user_default_team(user_id)
    assert org_id and team_id
    return Person(
        user_id=user_id,
        org_id=org_id,
        team_id=team_id,
        run_id=await _run(user_id, org_id, team_id),
    )


async def _run(
    user_id: str,
    organization_id: str,
    team_id: str | None = None,
    expert_id: str | None = None,
) -> str:
    """A run of a one-block workflow whose output, `greeting`, greets Ada, in
    `team_id` when one is named, started by `expert_id` when one is named."""
    graph_id = str(uuid.uuid4())
    await prisma.models.AgentGraph.prisma().create(
        data={
            "id": graph_id,
            "version": 1,
            "name": "Greeter",
            "userId": user_id,
            "isActive": True,
            "organizationId": organization_id,
            **({"teamId": team_id} if team_id else {}),
        }
    )
    # A run starts only from a workflow in the person's library, there.
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "isCreatedByUser": True,
            "useGraphIsActiveVersion": True,
            "organizationId": organization_id,
            **({"teamId": team_id} if team_id else {}),
        }
    )
    node = await prisma.models.AgentNode.prisma().create(
        data={
            "agentBlockId": AgentOutputBlock().id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
        }
    )
    run = await execution_db.create_graph_execution(
        graph_id=graph_id,
        graph_version=1,
        starting_nodes_input=[(node.id, {"name": "greeting", "value": GREETING})],
        inputs={},
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
        expert_id=expert_id,
    )
    return run.id


async def _another_org(person: Person, **role: bool) -> str:
    """An organization beside `person`'s personal one, where they hold `role`."""
    org = await prisma.models.Organization.prisma().create(
        data={"name": "Elsewhere", "slug": f"elsewhere-{uuid.uuid4().hex[:12]}"}
    )
    await prisma.models.OrgMember.prisma().create(
        data={"orgId": org.id, "userId": person.user_id, "status": "ACTIVE", **role}
    )
    return org.id


async def _team(organization_id: str, user_id: str) -> str:
    """A team of the organization, with `user_id` a plain member of it."""
    team = await prisma.models.Team.prisma().create(
        data={"orgId": organization_id, "name": f"Team {uuid.uuid4().hex[:8]}"}
    )
    await prisma.models.TeamMember.prisma().create(
        data={"teamId": team.id, "userId": user_id, "status": "ACTIVE"}
    )
    return team.id


async def _key(
    person: Person,
    permissions: list[APIKeyPermission],
    organization_id: str | None = None,
) -> str:
    """An API key of `person`'s, bound to their personal organization unless
    another is named."""
    _, plaintext = await api_key.create_api_key(
        name="MCP share test",
        user_id=person.user_id,
        permissions=permissions,
        organization_id=organization_id or person.org_id,
    )
    return plaintext


async def _token_without(person: Person, permission: APIKeyPermission) -> str:
    """An access token from a registered MCP app allowed every permission the
    server asks for but `permission`, holding all of those."""
    scopes = [APIKeyPermission(s) for s in mcp_scopes() if s != permission.value]
    application = await prisma.models.OAuthApplication.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "name": "MCP client from before",
            "clientId": f"test_client_{uuid.uuid4().hex}",
            "redirectUris": [REDIRECT_URI],
            "scopes": scopes,
            "ownerId": person.user_id,
        }
    )
    token = await oauth.create_access_token(application.id, person.user_id, scopes)
    return token.token.get_secret_value()


@asynccontextmanager
async def _mcp(credential: str, mode: str) -> AsyncIterator[Client]:
    """An MCP client of `mode`'s era calling the platform's app over HTTP."""
    transport = httpx2.ASGITransport(app=app, client=(own_address(), 1234))
    async with (
        mcp_mount.running(),
        httpx2.AsyncClient(
            transport=transport, headers={"Authorization": f"Bearer {credential}"}
        ) as http,
        Client(
            streamable_http_client(f"{mcp_resource_url()}/", http_client=http),
            mode=mode,
        ) as client,
    ):
        yield client


async def _listed(client: Client) -> set[str]:
    return {tool.name for tool in (await client.list_tools()).tools}


async def _call(client: Client, tool: str, run_id: str) -> tuple[bool, dict[str, Any]]:
    """Whether the call failed, and the JSON object the tool answered."""
    result = await client.call_tool(tool, {"run_id": run_id})
    return result.is_error, json.loads(result.content[0].text)


async def _open(link: str) -> httpx2.Response:
    """What the share page at `link` loads, signed out."""
    token = urlparse(link).path.removeprefix("/share/")
    transport = httpx2.ASGITransport(app=app, client=(own_address(), 1234))
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as http:
        return await http.get(f"/api/public/shared/{token}")


async def _is_shared(run_id: str) -> bool:
    run = await prisma.models.AgentGraphExecution.prisma().find_unique_or_raise(
        where={"id": run_id}
    )
    return run.isShared
