"""The `/mcp` endpoint answers over HTTP once the host app's lifespan has run.

Starlette never runs a mounted app's lifespan, and the MCP app starts the
session manager that every request goes through in its lifespan. Mounted as-is,
every request to `/api/v2/mcp/` was a 500: "Task group is not initialized".
"""

import contextlib
from datetime import UTC, datetime
from typing import Literal
from unittest.mock import AsyncMock

import fastapi
import httpx2
import pytest
import pytest_mock
from autogpt_libs.auth import forget_account_state, remember_account_closed
from fastapi.testclient import TestClient
from mcp.client import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.types.version import LATEST_HANDSHAKE_VERSION, LATEST_MODERN_VERSION

from backend.api.external.middleware import VerifiedCredential
from backend.api.external.v2.body_limit import MAX_BODY_BYTES
from backend.api.external.v2.mcp_idempotency import ToolReply
from backend.api.external.v2.mcp_server import (
    ExternalAPITokenVerifier,
    MCPMount,
    TenantedAccessToken,
)
from backend.data.auth.base import APIAuthorizationInfo
from backend.data.auth.oauth import ACCESS_TOKEN_PREFIX, InvalidTokenError

INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1"},
    },
}
HEADERS = {
    "Authorization": "Bearer agpt_test",
    "Accept": "application/json, text/event-stream",
}


def _host(mount: MCPMount) -> fastapi.FastAPI:
    """A host app wired the way the platform's own app wires the mount."""
    host = fastapi.FastAPI(lifespan=_lifespan(mount))
    host.mount("/mcp", mount)
    return host


def _lifespan(mount: MCPMount):
    @contextlib.asynccontextmanager
    async def lifespan(_: fastapi.FastAPI):
        async with mount.running():
            yield

    return lifespan


def test_an_authenticated_initialize_succeeds_through_the_mount(
    mocker: pytest_mock.MockFixture,
) -> None:
    mocker.patch(
        "backend.api.external.v2.mcp_server.ExternalAPITokenVerifier.verify_token",
        new_callable=AsyncMock,
        return_value=TenantedAccessToken(
            token="agpt_test",
            client_id="user-1",
            scopes=["IDENTITY"],
            organization_id="org-1",
        ),
    )

    # A public hostname: the SDK's default host check admits only localhost.
    with TestClient(_host(MCPMount()), base_url="https://backend.agpt.co") as client:
        response = client.post("/mcp/", headers=HEADERS, json=INITIALIZE)

    assert response.status_code == 200, response.text
    assert "autogpt-platform" in response.text


@pytest.mark.parametrize(
    "mode, era",
    [("auto", LATEST_MODERN_VERSION), ("legacy", LATEST_HANDSHAKE_VERSION)],
)
async def test_a_client_of_either_protocol_era_works_through_the_mount(
    mocker: pytest_mock.MockFixture, mode: Literal["auto", "legacy"], era: str
) -> None:
    """A 2026-07-28 client asks once with `server/discover` and has no
    handshake; an older client runs `initialize` first. Over real HTTP, the
    server answers both, and both list and call its tools."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.ExternalAPITokenVerifier.verify_token",
        new_callable=AsyncMock,
        return_value=TenantedAccessToken(
            token="agpt_test",
            client_id="user-1",
            scopes=[],
            organization_id="org-1",
        ),
    )
    # The call path up to the tool, not the tool: no plan or database here.
    mocker.patch(
        "backend.api.external.v2.mcp_server._run_tool",
        new_callable=AsyncMock,
        return_value=ToolReply(text="checked", is_error=False),
    )
    mount = MCPMount()

    async with (
        mount.running(),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=mount),
            headers={"Authorization": "Bearer agpt_test"},
        ) as http,
        Client(
            streamable_http_client("https://mcp.agpt.co/", http_client=http),
            mode=mode,
        ) as client,
    ):
        negotiated = client.protocol_version
        listed = await client.list_tools()
        validated = await client.call_tool(
            "validate_agent_graph", {"agent_json": {"nodes": [], "links": []}}
        )

    assert negotiated == era
    assert "validate_agent_graph" in {tool.name for tool in listed.tools}
    assert not validated.is_error
    assert validated.content[0].text == "checked"


async def test_a_tool_call_under_the_v2_body_limit_reaches_the_tool(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The v2 app holds an MCP call to `MAX_BODY_BYTES`, so a large file or
    workflow under it must not be refused first by the SDK's own, smaller
    default (4 MiB on SDK 2)."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.ExternalAPITokenVerifier.verify_token",
        new_callable=AsyncMock,
        return_value=TenantedAccessToken(
            token="agpt_test",
            client_id="user-1",
            scopes=[],
            organization_id="org-1",
        ),
    )
    run_tool = mocker.patch(
        "backend.api.external.v2.mcp_server._run_tool",
        new_callable=AsyncMock,
        return_value=ToolReply(text="checked", is_error=False),
    )
    description = "x" * (MAX_BODY_BYTES - 1024 * 1024)
    assert len(description) > 4 * 1024 * 1024  # over the SDK's own default
    mount = MCPMount()

    async with (
        mount.running(),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=mount),
            headers={"Authorization": "Bearer agpt_test"},
        ) as http,
        Client(
            streamable_http_client("https://mcp.agpt.co/", http_client=http)
        ) as client,
    ):
        result = await client.call_tool(
            "validate_agent_graph",
            {"agent_json": {"nodes": [], "links": [], "description": description}},
        )

    assert not result.is_error, result.content
    sent = run_tool.await_args.args[1]["agent_json"]["description"]
    assert len(sent) == len(description)


def test_a_request_is_answered_by_a_pod_that_never_saw_the_client(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The platform runs several pods behind one URL, so a client's next
    request can land anywhere: the server keeps no session to look up."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.ExternalAPITokenVerifier.verify_token",
        new_callable=AsyncMock,
        return_value=TenantedAccessToken(
            token="agpt_test",
            client_id="user-1",
            scopes=[],
            organization_id="org-1",
        ),
    )
    base = "https://mcp.agpt.co"

    with (
        TestClient(_host(MCPMount()), base_url=base) as pod_a,
        TestClient(_host(MCPMount()), base_url=base) as pod_b,
    ):
        initialized = pod_a.post("/mcp/", headers=HEADERS, json=INITIALIZE)
        listed = pod_b.post(
            "/mcp/",
            headers={**HEADERS, "MCP-Protocol-Version": "2025-06-18"},
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )

    assert initialized.status_code == 200, initialized.text
    # Stateless: pod A hands out no session for pod B to look up.
    assert "mcp-session-id" not in initialized.headers
    assert listed.status_code == 200, listed.text
    assert "validate_agent_graph" in listed.text


def test_the_host_lifespan_can_run_more_than_once(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A session manager runs once, so each lifespan needs its own server."""
    mount = MCPMount()
    for _ in range(2):
        with TestClient(_host(mount)):
            pass


def test_a_server_that_fails_to_start_leaves_the_host_up_answering_503(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The REST API must not go down with its MCP endpoint."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.create_mcp_app",
        side_effect=RuntimeError("no tools today"),
    )

    with TestClient(_host(MCPMount())) as client:
        response = client.post("/mcp/", headers=HEADERS, json=INITIALIZE)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"


def test_before_the_lifespan_runs_the_mount_answers_in_the_v2_envelope() -> None:
    host = fastapi.FastAPI()
    host.mount("/mcp", MCPMount())

    response = TestClient(host).post("/mcp/", headers=HEADERS, json=INITIALIZE)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "service_unavailable"


def test_a_credential_the_rate_limiter_verified_is_not_verified_again(
    mocker: pytest_mock.MockFixture,
) -> None:
    """An API key costs a Scrypt hash; the request pays for one, not two."""
    validate = mocker.patch(
        "backend.api.external.v2.mcp_server.validate_api_key", new_callable=AsyncMock
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.resolve_credential_tenancy",
        new_callable=AsyncMock,
        return_value=("org-1", None),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.resource_role_refusal",
        new_callable=AsyncMock,
        return_value=None,
    )
    auth = APIAuthorizationInfo(
        user_id="user-1", scopes=[], type="api_key", created_at=datetime.now(UTC)
    )

    async def verified_by_the_limiter(scope, receive, send):
        scope.setdefault("state", {})["external_api_auth"] = VerifiedCredential(
            credential="agpt_test", auth=auth
        )
        await mount(scope, receive, send)

    mount = MCPMount()
    host = fastapi.FastAPI(lifespan=_lifespan(mount))
    host.mount("/mcp", verified_by_the_limiter)

    with TestClient(host, base_url="https://backend.agpt.co") as client:
        response = client.post("/mcp/", headers=HEADERS, json=INITIALIZE)

    assert response.status_code == 200, response.text
    validate.assert_not_awaited()


async def test_a_token_shaped_bearer_is_never_tried_as_an_api_key_over_mcp(
    mocker: pytest_mock.MockFixture,
) -> None:
    """FastMCP's own check follows the middleware's rule when it runs alone."""
    validate_key = mocker.patch(
        "backend.api.external.v2.mcp_server.validate_api_key", new_callable=AsyncMock
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.validate_access_token",
        new_callable=AsyncMock,
        side_effect=InvalidTokenError("not found"),
    )

    assert await ExternalAPITokenVerifier().verify_token("agpt_xt_forged") is None
    validate_key.assert_not_awaited()


async def test_the_token_carries_why_the_callers_role_keeps_them_from_workflows(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Read with the tenant, once per request, for the tool handlers to apply."""
    owner = APIAuthorizationInfo(
        user_id="user-1", scopes=[], type="api_key", created_at=datetime.now(UTC)
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.validate_api_key",
        new_callable=AsyncMock,
        return_value=owner,
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.owner_is_banned",
        new_callable=AsyncMock,
        return_value=False,
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.resolve_credential_tenancy",
        new_callable=AsyncMock,
        return_value=("org-1", "team-1"),
    )
    refusal = mocker.patch(
        "backend.api.external.v2.mcp_server.resource_role_refusal",
        new_callable=AsyncMock,
        return_value="Your role in team team-1 covers its billing",
    )

    verified = await ExternalAPITokenVerifier().verify_token("agpt_key")

    assert isinstance(verified, TenantedAccessToken)
    assert verified.role_refusal == "Your role in team team-1 covers its billing"
    refusal.assert_awaited_once_with("user-1", "org-1", "team-1")


@pytest.mark.parametrize(
    "token",
    ["agpt_key", f"{ACCESS_TOKEN_PREFIX}token"],
    ids=["api-key", "access-token"],
)
@pytest.mark.parametrize("state, admitted", [("banned", False), ("unbanned", True)])
async def test_a_banned_owners_credential_gets_no_mcp_session(
    mocker: pytest_mock.MockFixture, auth_row, token: str, state: str, admitted: bool
) -> None:
    owner = APIAuthorizationInfo(
        user_id=auth_row(state), scopes=[], type="api_key", created_at=datetime.now(UTC)
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.validate_api_key",
        new_callable=AsyncMock,
        return_value=owner,
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.validate_access_token",
        new_callable=AsyncMock,
        return_value=(owner, None),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.resolve_credential_tenancy",
        new_callable=AsyncMock,
        return_value=("org-1", None),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.resource_role_refusal",
        new_callable=AsyncMock,
        return_value=None,
    )

    verified = await ExternalAPITokenVerifier().verify_token(token)

    assert (verified is not None) is admitted


@pytest.mark.parametrize(
    "token",
    ["agpt_key", f"{ACCESS_TOKEN_PREFIX}token"],
    ids=["api-key", "access-token"],
)
async def test_a_closed_accounts_credential_gets_no_mcp_session(
    mocker: pytest_mock.MockFixture, auth_row, token: str
) -> None:
    """Refused even with its ban lifted: closing the account is not undone."""
    owner = APIAuthorizationInfo(
        user_id=auth_row("unbanned"),
        scopes=[],
        type="api_key",
        created_at=datetime.now(UTC),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.validate_api_key",
        new_callable=AsyncMock,
        return_value=owner,
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.validate_access_token",
        new_callable=AsyncMock,
        return_value=(owner, None),
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.resolve_credential_tenancy",
        new_callable=AsyncMock,
        return_value=("org-1", None),
    )
    remember_account_closed(owner.user_id)
    try:
        assert await ExternalAPITokenVerifier().verify_token(token) is None
    finally:
        forget_account_state(owner.user_id)
