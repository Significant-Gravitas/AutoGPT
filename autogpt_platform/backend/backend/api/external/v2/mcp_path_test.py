"""The MCP server answers at its URL without the trailing slash too.

Claude's connector check sends the server URL that way and follows no
redirect, such as the one Starlette answers a mount's bare path with.
The sign-in itself, end to end, is in mcp_oauth_test.py.
"""

import fastapi
import pytest
from fastapi.testclient import TestClient
from starlette.responses import PlainTextResponse
from starlette.routing import Mount
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.api.external.v2.app import MCPPathWithoutSlash, v2_app
from backend.api.external.v2.body_limit import BodySizeLimitMiddleware
from backend.api.external.v2.mcp_server import MCP_PATH, MCP_RESOURCE_PATH, mcp_mount
from backend.api.middleware import body_limit as platform_body_limit
from backend.api.middleware.body_limit import RequestBodyLimitMiddleware
from backend.api.rest_api import app


async def _mount(scope: Scope, receive: Receive, send: Send) -> None:
    """Stands in for the MCP app and says which path reached it."""
    await PlainTextResponse(scope["path"])(scope, receive, send)


@pytest.mark.parametrize("trailing_slash", ["/", ""])
@pytest.mark.parametrize(
    "root", ["", "/api/v2"], ids=["the v2 app alone", "the v2 app as mounted"]
)
def test_the_mount_answers_with_or_without_the_slash_and_never_redirects(
    root: str, trailing_slash: str
) -> None:
    v2 = fastapi.FastAPI()
    v2.mount(MCP_PATH, _mount)
    v2.add_middleware(MCPPathWithoutSlash)
    host = v2
    if root:
        host = fastapi.FastAPI()
        host.mount(root, v2)

    response = _post(host, f"{root}{MCP_PATH}{trailing_slash}")

    assert response.status_code == 200
    assert response.text == f"{root}{MCP_PATH}/"


def test_another_path_that_starts_alike_is_left_alone() -> None:
    v2 = fastapi.FastAPI()
    v2.mount(MCP_PATH, _mount)
    v2.add_middleware(MCPPathWithoutSlash)

    response = _post(v2, f"{MCP_PATH}x")

    assert response.status_code == 404


def test_the_v2_app_serves_the_url_without_the_slash_before_anything_else() -> None:
    """Outermost, so the rate limiter and the router see the usual path."""
    assert v2_app.user_middleware[0].cls is MCPPathWithoutSlash


def test_the_resource_clients_are_told_is_where_the_mcp_app_is_mounted() -> None:
    v2 = next(r for r in app.routes if isinstance(r, Mount) and r.app is v2_app)
    mcp = next(r for r in v2_app.routes if isinstance(r, Mount) and r.app is mcp_mount)

    assert v2.path + mcp.path == MCP_RESOURCE_PATH


@pytest.mark.parametrize("trailing_slash", ["/", ""])
def test_a_body_gets_v2s_own_limit_by_either_url(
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
    platform.add_middleware(RequestBodyLimitMiddleware)
    platform.mount("/api/v2", v2)
    body = b"x" * (2 * platform_body_limit.MiB)

    response = _post(platform, f"/api/v2{MCP_PATH}{trailing_slash}", body)

    assert response.status_code == 200, response.text
    assert response.text == str(len(body))


def _post(app: ASGIApp, path: str, body: bytes = b""):
    """POST as Claude does: following no redirect."""
    with TestClient(app) as client:
        return client.post(path, content=body, follow_redirects=False)
