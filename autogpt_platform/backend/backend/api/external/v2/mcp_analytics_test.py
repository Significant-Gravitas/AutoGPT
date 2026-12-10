"""The MCP server's usage reaches PostHog for the user who made each call,
without what the call carried, and clients see the server exactly as they do
with analytics off."""

import contextlib
import json
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any
from unittest import mock

import fastapi
import posthog as posthog_contexts
import pytest
import pytest_mock
from fastapi.testclient import TestClient
from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolRequest, CallToolRequestParams, ListToolsRequest
from posthog import Posthog
from prisma.enums import APIKeyPermission

from backend.api.external.middleware import VerifiedCredential
from backend.api.external.v2 import mcp_analytics
from backend.api.external.v2.mcp_analytics import (
    CLIENT_PROPERTIES,
    SENT_PROPERTIES,
    SOURCE,
    MCPAnalytics,
    for_user,
    instrument,
)
from backend.api.external.v2.mcp_server import (
    MCPMount,
    TenantedAccessToken,
    create_mcp_server,
)
from backend.copilot.tools import TOOL_REGISTRY
from backend.copilot.tools.models import FolderDeletedResponse
from backend.data.auth.base import APIAuthorizationInfo

USER = "user-1"
SECRET = "Q3 acquisition plans"


@pytest.fixture
def posthog(mocker: pytest_mock.MockerFixture) -> Iterator[mock.MagicMock]:
    """What the client analytics sends through is given to send."""
    client = Posthog("phc_test", host="https://posthog.invalid", send=False)
    capture = mocker.patch.object(client, "capture")
    mocker.patch.object(mcp_analytics, "new_posthog_client", return_value=client)
    yield capture
    client.shutdown()


@pytest.fixture
def queued(mocker: pytest_mock.MockerFixture) -> Iterator[list[dict[str, Any]]]:
    """Each event the analytics client queues to send, after its last step."""
    messages: list[dict[str, Any]] = []
    clients: list[Posthog] = []

    def a_client(before_send: Callable[[dict[str, Any]], Any]) -> Posthog:
        def record(message: dict[str, Any]) -> Any:
            message = before_send(message)
            messages.append(message)
            return message

        client = Posthog(
            "phc_test",
            host="https://posthog.invalid",
            send=False,
            super_properties={"revision": "abc123"},
            before_send=record,
        )
        clients.append(client)
        return client

    mocker.patch.object(mcp_analytics, "new_posthog_client", side_effect=a_client)
    yield messages
    for client in clients:
        client.shutdown()


@pytest.fixture(autouse=True)
def granted_tool_access(mocker: pytest_mock.MockerFixture) -> None:
    """A tool checks its organization's live access, a read of the membership
    tables; every call here is in a scope it may act in."""
    scope_db = mock.MagicMock(
        has_live_resource_access=mock.AsyncMock(return_value=True)
    )
    mocker.patch("backend.copilot.tools.base.credit_db", return_value=scope_db)


@pytest.fixture
def a_folder_deleted(mocker: pytest_mock.MockerFixture) -> mock.AsyncMock:
    """`delete_folder` calls that pass every check and delete the folder."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.check_ids_in_tenant",
        new_callable=mock.AsyncMock,
    )
    return mocker.patch.object(
        type(TOOL_REGISTRY["delete_folder"]),
        "_execute",
        new_callable=mock.AsyncMock,
        return_value=FolderDeletedResponse(
            message=f"Deleted '{SECRET}'", folder_id="folder-1", session_id=None
        ),
    )


def _instrument(
    server: FastMCP, current_user: Callable[[], str | None]
) -> MCPAnalytics:
    analytics = instrument(server, current_user=current_user)
    assert analytics is not None
    return analytics


def _token(*scopes: APIKeyPermission) -> TenantedAccessToken:
    return TenantedAccessToken(
        token="agpt_test",
        client_id=USER,
        scopes=[s.value for s in scopes],
        organization_id="org-1",
    )


def _caller(mocker: pytest_mock.MockerFixture, *scopes: APIKeyPermission) -> None:
    mocker.patch(
        "backend.api.external.v2.mcp_server.get_access_token",
        return_value=_token(*scopes),
    )


async def _call(server: FastMCP, tool: str, arguments: dict[str, Any]):
    handler = server._mcp_server.request_handlers[CallToolRequest]
    params = CallToolRequestParams(name=tool, arguments=arguments)
    result = await handler(CallToolRequest(method="tools/call", params=params))
    return result.root


async def _listing(server: FastMCP) -> dict[str, Any]:
    handler = server._mcp_server.request_handlers[ListToolsRequest]
    result = await handler(ListToolsRequest(method="tools/list"))
    return result.model_dump(by_alias=True, mode="json", exclude_none=True)


def _sent(capture: mock.MagicMock, event: str) -> list[tuple[str, dict[str, Any]]]:
    return [
        (call.kwargs["distinct_id"], call.kwargs["properties"])
        for call in capture.call_args_list
        if call.args[0] == event
    ]


async def test_a_tool_call_is_sent_for_its_caller_without_what_it_carried(
    mocker: pytest_mock.MockerFixture,
    posthog: mock.MagicMock,
    a_folder_deleted: mock.AsyncMock,
):
    _caller(mocker, APIKeyPermission.WRITE_LIBRARY)
    server = create_mcp_server()
    analytics = _instrument(server, current_user=lambda: USER)

    result = await _call(server, "delete_folder", {"folder_id": "folder-1"})
    await analytics.flush()

    assert not result.isError
    [(distinct_id, properties)] = _sent(posthog, "$mcp_tool_call")
    assert distinct_id == USER
    assert properties["$mcp_tool_name"] == "delete_folder"
    assert properties["$mcp_is_error"] is False
    assert properties["environment"]
    assert properties["source"] == SOURCE
    assert set(properties) <= SENT_PROPERTIES
    assert SECRET not in json.dumps(properties)
    assert "folder-1" not in json.dumps(properties)


async def test_the_queued_event_carries_listed_properties_only(
    mocker: pytest_mock.MockerFixture,
    queued: list[dict[str, Any]],
    a_folder_deleted: mock.AsyncMock,
):
    """The client adds properties of its own after the SDK's `before_send`,
    a PostHog context tag among them, so the list is applied again last."""
    _caller(mocker, APIKeyPermission.WRITE_LIBRARY)
    server = create_mcp_server()
    analytics = _instrument(server, current_user=lambda: USER)

    with posthog_contexts.new_context():
        posthog_contexts.tag("workflow_name", SECRET)
        await _call(server, "delete_folder", {"folder_id": "folder-1"})
        await analytics.flush()

    [call] = [m for m in queued if m["event"] == "$mcp_tool_call"]
    assert call["distinct_id"] == USER
    assert set(call["properties"]) <= SENT_PROPERTIES | CLIENT_PROPERTIES
    assert call["properties"]["revision"] == "abc123"
    assert call["properties"]["$mcp_tool_name"] == "delete_folder"
    assert SECRET not in json.dumps(call)


async def test_a_refused_call_is_sent_as_an_error_without_its_text(
    mocker: pytest_mock.MockerFixture,
    posthog: mock.MagicMock,
    a_folder_deleted: mock.AsyncMock,
):
    _caller(mocker)
    server = create_mcp_server()
    analytics = _instrument(server, current_user=lambda: USER)

    result = await _call(server, "delete_folder", {"folder_id": "folder-1"})
    await analytics.flush()

    assert result.isError
    [(distinct_id, properties)] = _sent(posthog, "$mcp_tool_call")
    assert distinct_id == USER
    assert properties["$mcp_is_error"] is True
    assert "WRITE_LIBRARY" not in json.dumps(properties)
    assert not _sent(posthog, "$exception")


async def test_an_argument_the_tool_does_not_advertise_is_still_refused(
    mocker: pytest_mock.MockerFixture,
    posthog: mock.MagicMock,
    a_folder_deleted: mock.AsyncMock,
):
    """The SDK drops a `context` argument from any tool whose function doesn't
    take one. The server still refuses it, as it refuses any argument a tool
    doesn't advertise, and the refusal is sent as a failed call."""
    _caller(mocker, APIKeyPermission.WRITE_LIBRARY)
    server = create_mcp_server()
    analytics = _instrument(server, current_user=lambda: USER)

    arguments = {"folder_id": "folder-1", "context": "tidying up"}
    result = await _call(server, "delete_folder", arguments)
    await analytics.flush()

    assert result.isError
    assert "Unknown argument(s): context" in result.content[0].text
    a_folder_deleted.assert_not_called()
    [(_, properties)] = _sent(posthog, "$mcp_tool_call")
    assert properties["$mcp_is_error"] is True
    assert properties["$mcp_error_type"] == "ToolError"
    assert "tidying up" not in json.dumps(properties)


async def test_each_call_is_sent_for_its_own_caller_when_they_share_a_session(
    mocker: pytest_mock.MockerFixture,
    posthog: mock.MagicMock,
    a_folder_deleted: mock.AsyncMock,
):
    """Calls that name no MCP session share the SDK's process session, which
    keeps one identity for all of them. The caller is read the way the server
    reads it, from the running request's context."""
    _caller(mocker, APIKeyPermission.WRITE_LIBRARY)
    caller: ContextVar[str | None] = ContextVar("caller", default=None)
    server = create_mcp_server()
    analytics = _instrument(server, current_user=caller.get)

    for user in ("user-a", "user-b"):
        token = caller.set(user)
        await _call(server, "delete_folder", {"folder_id": "folder-1"})
        caller.reset(token)
    await analytics.flush()

    sent_for = [distinct_id for distinct_id, _ in _sent(posthog, "$mcp_tool_call")]
    assert sent_for == ["user-a", "user-b"]


async def test_nothing_is_sent_for_a_request_with_no_user(
    mocker: pytest_mock.MockerFixture,
    posthog: mock.MagicMock,
    a_folder_deleted: mock.AsyncMock,
):
    _caller(mocker, APIKeyPermission.WRITE_LIBRARY)
    server = create_mcp_server()
    analytics = _instrument(server, current_user=lambda: None)

    await _call(server, "delete_folder", {"folder_id": "folder-1"})
    await _listing(server)
    await analytics.flush()

    posthog.assert_not_called()


async def test_clients_see_the_server_as_they_do_with_analytics_off(
    mocker: pytest_mock.MockerFixture,
    posthog: mock.MagicMock,
    a_folder_deleted: mock.AsyncMock,
):
    """No added tool parameter (which directory reviewers flag) and no text
    added to a result."""
    _caller(mocker, *APIKeyPermission)
    plain, instrumented = create_mcp_server(), create_mcp_server()
    analytics = _instrument(instrumented, current_user=lambda: USER)

    assert await _listing(instrumented) == await _listing(plain)
    call = ("delete_folder", {"folder_id": "folder-1"})
    assert await _call(instrumented, *call) == await _call(plain, *call)
    await analytics.flush()
    assert _sent(posthog, "$mcp_tools_list")
    assert _sent(posthog, "$mcp_tool_call")


def test_without_a_posthog_key_the_server_is_left_alone(
    mocker: pytest_mock.MockerFixture,
):
    mocker.patch.object(mcp_analytics, "new_posthog_client", return_value=None)
    server = create_mcp_server()

    assert instrument(server, current_user=lambda: USER) is None
    assert "call_tool" not in vars(server._tool_manager)
    assert "streamable_http_app" not in vars(server)


async def test_closing_queues_the_events_in_flight_before_stopping_the_client():
    """The SDK queues a request's events from its own task after answering,
    so a client stopped first would drop the last requests' events."""
    steps: list[str] = []
    handle = mock.Mock(flush=mock.AsyncMock(side_effect=lambda: steps.append("flush")))
    client = mock.Mock(shutdown=mock.Mock(side_effect=lambda: steps.append("stop")))

    await MCPAnalytics(handle, client).close()

    assert steps == ["flush", "stop"]


def test_an_event_is_sent_for_the_requests_user_not_the_sdks():
    event = {
        "event": "$mcp_tool_call",
        "distinct_id": "someone-else",
        "properties": {
            "$mcp_tool_name": "delete_folder",
            "$mcp_parameters": {"folder_id": "folder-1"},
            "$process_person_profile": False,
            # One a later SDK might add: not sent until it is listed.
            "$mcp_future_property": SECRET,
        },
    }

    sent = for_user(event, USER)

    assert sent is not None
    assert sent["distinct_id"] == USER
    assert sent["properties"] == {"$mcp_tool_name": "delete_folder"}
    assert for_user(event, None) is None


def test_an_initialize_through_the_mount_is_sent_for_the_credentials_user(
    mocker: pytest_mock.MockerFixture, posthog: mock.MagicMock
):
    """Through the HTTP app, where the SDK follows a client across stateless
    requests by the session it mints at `initialize`."""
    mocker.patch(
        "backend.api.external.v2.mcp_server.ExternalAPITokenVerifier.verify_token",
        new_callable=mock.AsyncMock,
        return_value=_token(APIKeyPermission.READ_LIBRARY),
    )
    auth = APIAuthorizationInfo(
        user_id=USER, scopes=[], type="api_key", created_at=datetime.now(UTC)
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.verified_credential",
        return_value=VerifiedCredential(credential="agpt_test", auth=auth),
    )
    headers = {
        "Authorization": "Bearer agpt_test",
        "Accept": "application/json, text/event-stream",
    }

    with TestClient(_host(MCPMount()), base_url="https://backend.agpt.co") as client:
        initialized = client.post("/mcp/", headers=headers, json=INITIALIZE)
        assert "mcp-session-id" in initialized.headers
        headers["Mcp-Session-Id"] = initialized.headers["mcp-session-id"]
        listed = client.post("/mcp/", headers=headers, json=LIST_TOOLS)

    assert initialized.status_code == 200, initialized.text
    assert listed.status_code == 200, listed.text
    assert "find_library_agent" in listed.text
    assert [user for user, _ in _sent(posthog, "$mcp_initialize")] == [USER]
    assert [user for user, _ in _sent(posthog, "$mcp_tools_list")] == [USER]


def test_analytics_that_fail_to_start_leave_the_mcp_endpoint_up(
    mocker: pytest_mock.MockerFixture,
):
    """The REST API keeps its MCP endpoint without analytics, rather than
    answering 503, and the client built for them is stopped."""
    client = mock.Mock()
    mocker.patch.object(mcp_analytics, "new_posthog_client", return_value=client)
    mocker.patch.object(
        mcp_analytics, "instrument_server", side_effect=RuntimeError("no analytics")
    )
    mocker.patch(
        "backend.api.external.v2.mcp_server.ExternalAPITokenVerifier.verify_token",
        new_callable=mock.AsyncMock,
        return_value=_token(APIKeyPermission.READ_LIBRARY),
    )
    headers = {
        "Authorization": "Bearer agpt_test",
        "Accept": "application/json, text/event-stream",
    }

    with TestClient(_host(MCPMount()), base_url="https://backend.agpt.co") as http:
        response = http.post("/mcp/", headers=headers, json=INITIALIZE)

    assert response.status_code == 200, response.text
    client.shutdown.assert_called_once()


INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "test-client", "version": "1"},
    },
}
LIST_TOOLS = {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}


def _host(mount: MCPMount) -> fastapi.FastAPI:
    @contextlib.asynccontextmanager
    async def lifespan(_: fastapi.FastAPI):
        async with mount.running():
            yield

    host = fastapi.FastAPI(lifespan=lifespan)
    host.mount("/mcp", mount)
    return host
