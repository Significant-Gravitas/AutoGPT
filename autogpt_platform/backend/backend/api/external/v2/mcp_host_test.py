"""The MCP server at a host of its own (MCP_BASE_URL), such as
`https://mcp.agpt.co/mcp`: that host serves the server and its protected
resource document and nothing else, and each URL names itself where a strict
client checks it. The sign-in itself, end to end, is in mcp_host_oauth_test.py.
"""

import re

import fastapi
import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send
from starlette.websockets import WebSocket, WebSocketDisconnect

from backend.api.external.v2 import mcp_host
from backend.api.external.v2.app import MCPPathWithoutSlash
from backend.api.external.v2.body_limit import BodySizeLimitMiddleware
from backend.api.external.v2.mcp_host import MCPHostMiddleware, mcp_host_document_url
from backend.api.external.v2.mcp_oauth_test_helpers import INITIALIZE, own_address
from backend.api.external.v2.mcp_server import (
    MCP_PATH,
    MCP_RESOURCE_PATH,
    WELL_KNOWN_PROTECTED_RESOURCE_PATH,
    mcp_mount,
    mcp_resource_url,
)
from backend.api.middleware import body_limit as platform_body_limit
from backend.api.middleware.body_limit import RequestBodyLimitMiddleware
from backend.api.rest_api import app

MCP_BASE_URL = "https://mcp.example.com"
OTHER_HOST = "https://backend.example.com"


@pytest.fixture
def mcp_host_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_host.settings.config, "mcp_base_url", MCP_BASE_URL)


@pytest.mark.usefixtures("mcp_host_set")
@pytest.mark.parametrize(
    "path, reached",
    [
        ("/mcp", f"{MCP_RESOURCE_PATH}/"),
        ("/mcp/", f"{MCP_RESOURCE_PATH}/"),
        (
            "/.well-known/oauth-protected-resource/mcp",
            WELL_KNOWN_PROTECTED_RESOURCE_PATH,
        ),
        ("/.well-known/oauth-protected-resource", WELL_KNOWN_PROTECTED_RESOURCE_PATH),
    ],
)
def test_the_mcp_host_serves_the_server_and_its_document_without_redirecting(
    path: str, reached: str
) -> None:
    response = _send(_platform(), "POST", f"{MCP_BASE_URL}{path}")

    assert response.status_code == 200
    assert response.text == reached


@pytest.mark.usefixtures("mcp_host_set")
@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/health"),
        ("POST", f"{MCP_RESOURCE_PATH}/"),
        ("POST", "/api/internal/oauth/token"),
        ("GET", "/.well-known/oauth-authorization-server"),
        ("GET", WELL_KNOWN_PROTECTED_RESOURCE_PATH),
        ("POST", "/mcpx"),
        ("GET", "/"),
    ],
)
def test_the_mcp_host_serves_nothing_else(method: str, path: str) -> None:
    """The platform's API and its OAuth server stay on the platform's host."""
    response = _send(app, method, f"{MCP_BASE_URL}{path}")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "not_found"


@pytest.mark.usefixtures("mcp_host_set")
def test_the_mcp_host_refuses_a_websocket() -> None:
    # Full URLs: the test client sends a relative one to its own host.
    client = TestClient(_platform())
    try:
        with client.websocket_connect("wss://backend.example.com/ws") as socket:
            assert socket.receive_text() == "open"
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("wss://mcp.example.com/ws"):
                pass
    finally:
        client.close()


@pytest.mark.usefixtures("mcp_host_set")
@pytest.mark.parametrize(
    "host, on_mcp_host",
    [
        ("mcp.example.com:443", True),
        ("mcp.example.com:80", True),
        ("mcp.example.com.", True),
        ("mcp.example.com.:443", True),
        ("MCP.Example.com", True),
        ("mcp.example.com:8443", False),
        ("mcp.example.com.evil", False),
    ],
)
def test_the_host_is_compared_as_the_settings_compare_it(
    host: str, on_mcp_host: bool
) -> None:
    """A client may write out either default port, as the Host header behind a
    proxy doesn't say the scheme, or change the case. The settings refuse an
    MCP host that is the platform's under any of these."""
    response = _send(_platform(), "POST", f"{OTHER_HOST}/mcp", headers={"host": host})

    assert response.status_code == (200 if on_mcp_host else 404)


@pytest.mark.usefixtures("mcp_host_set")
@pytest.mark.parametrize("status_code", [401, 403])
def test_a_challenge_on_the_mcp_host_names_its_document(status_code: int) -> None:
    """FastMCP names the platform host's document in its 401 and 403."""
    challenge = (
        'Bearer error="insufficient_scope", resource_metadata='
        f'"{OTHER_HOST}{WELL_KNOWN_PROTECTED_RESOURCE_PATH}"'
    )

    async def challenges(scope: Scope, receive: Receive, send: Send) -> None:
        response = PlainTextResponse(
            "", status_code=status_code, headers={"WWW-Authenticate": challenge}
        )
        await response(scope, receive, send)

    response = _send(_platform(mcp=challenges), "POST", f"{MCP_BASE_URL}/mcp")

    assert response.status_code == status_code
    assert response.headers["www-authenticate"] == (
        'Bearer error="insufficient_scope", '
        f'resource_metadata="{mcp_host_document_url()}"'
    )


@pytest.mark.usefixtures("mcp_host_set")
def test_the_mcp_host_keeps_the_apps_root_path() -> None:
    """Served under a path prefix, the app's paths keep it."""
    client = TestClient(_platform(), root_path="/x")
    try:
        response = client.post(f"{MCP_BASE_URL}/x/mcp", follow_redirects=False)
    finally:
        client.close()

    assert response.status_code == 200
    assert response.text == f"/x{MCP_RESOURCE_PATH}/"


@pytest.mark.usefixtures("mcp_host_set")
def test_another_host_is_left_alone() -> None:
    assert _send(_platform(), "POST", f"{OTHER_HOST}/mcp").status_code == 404
    response = _send(app, "GET", f"{OTHER_HOST}{WELL_KNOWN_PROTECTED_RESOURCE_PATH}")
    assert response.status_code == 200
    assert response.json()["resource"] == mcp_resource_url()


def test_without_a_setting_no_host_is_the_mcp_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mcp_host.settings.config, "mcp_base_url", "")

    assert _send(_platform(), "POST", f"{MCP_BASE_URL}/mcp").status_code == 404


@pytest.mark.usefixtures("mcp_host_set")
@pytest.mark.parametrize("trailing_slash", ["/", ""])
def test_a_body_gets_v2s_own_limit_on_the_mcp_host(
    monkeypatch: pytest.MonkeyPatch, trailing_slash: str
) -> None:
    """The platform app's body limit stands aside for v2's only if v2 marks
    the very scope the platform app holds, so the path changes in place."""
    monkeypatch.setattr(platform_body_limit.settings.config, "max_request_body_mb", 1)

    async def reads_the_body(scope: Scope, receive: Receive, send: Send) -> None:
        size = 0
        while True:
            message = await receive()
            size += len(message.get("body", b""))
            if not message.get("more_body"):
                break
        await PlainTextResponse(str(size))(scope, receive, send)

    v2 = fastapi.FastAPI()
    v2.mount(MCP_PATH, reads_the_body)
    v2.add_middleware(BodySizeLimitMiddleware)
    v2.add_middleware(MCPPathWithoutSlash)
    platform = fastapi.FastAPI()
    platform.mount("/api/v2", v2)
    platform.add_middleware(MCPHostMiddleware)
    platform.add_middleware(RequestBodyLimitMiddleware)
    body = b"x" * (2 * platform_body_limit.MiB)

    response = _send(platform, "POST", f"{MCP_BASE_URL}/mcp{trailing_slash}", body)

    assert response.status_code == 200, response.text
    assert response.text == str(len(body))


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.usefixtures("mcp_host_set")
@pytest.mark.parametrize("trailing_slash", ["", "/"])
@pytest.mark.parametrize(
    "on_mcp_host", [True, False], ids=["the MCP host", "the platform's host"]
)
async def test_each_url_names_itself_where_a_strict_client_checks(
    on_mcp_host: bool, trailing_slash: str
) -> None:
    """A client follows the 401's `resource_metadata` and keeps the document
    only if its `resource` is the URL it used, as the TypeScript MCP SDK does
    (RFC 9728 §3.3); the Python SDK would fall back and hide a mismatch."""
    url = f"{MCP_BASE_URL}/mcp" if on_mcp_host else mcp_resource_url()
    document_url = (
        mcp_host_document_url()
        if on_mcp_host
        else mcp_resource_url().removesuffix(MCP_RESOURCE_PATH)
        + WELL_KNOWN_PROTECTED_RESOURCE_PATH
    )
    transport = httpx.ASGITransport(app=app, client=(own_address(), 1234))
    async with mcp_mount.running(), httpx.AsyncClient(transport=transport) as client:
        challenge = await client.post(
            f"{url}{trailing_slash}",
            json=INITIALIZE,
            headers={"Accept": "application/json, text/event-stream"},
        )
        named = re.search(
            r'resource_metadata="([^"]*)"', challenge.headers["www-authenticate"]
        )
        document = await client.get(named.group(1) if named else "")

    assert challenge.status_code == 401
    assert named and named.group(1) == document_url
    assert document.status_code == 200
    assert document.json()["resource"] == url


def _platform(mcp: ASGIApp | None = None) -> fastapi.FastAPI:
    """The platform app's shape: v2 at /api/v2 with the MCP server inside it,
    the document at the root, and a websocket. Each says the path it got,
    unless `mcp` stands in for the MCP server."""
    v2 = fastapi.FastAPI()
    v2.mount(MCP_PATH, mcp or _says_its_path)
    v2.add_middleware(MCPPathWithoutSlash)
    platform = fastapi.FastAPI()
    platform.mount("/api/v2", v2)

    @platform.post(WELL_KNOWN_PROTECTED_RESOURCE_PATH)
    async def document(request: Request) -> PlainTextResponse:
        return PlainTextResponse(request.scope["path"])

    @platform.websocket("/ws")
    async def socket(websocket: WebSocket) -> None:
        await websocket.accept()
        await websocket.send_text("open")
        await websocket.close()

    platform.add_middleware(MCPHostMiddleware)
    return platform


async def _says_its_path(scope: Scope, receive: Receive, send: Send) -> None:
    await PlainTextResponse(scope["path"])(scope, receive, send)


def _send(
    asgi_app: ASGIApp,
    method: str,
    url: str,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """As Claude does: following no redirect. Not entered as a context, so the
    platform app's lifespan doesn't start; the host's paths need none of it."""
    client = TestClient(asgi_app)
    try:
        return client.request(
            method, url, content=body, headers=headers, follow_redirects=False
        )
    finally:
        client.close()
