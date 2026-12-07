"""The MCP server answers at its URL without the trailing slash too.

Claude's connector check sends the server URL that way and doesn't follow the
redirect Starlette answers a mount's bare path with, so it found no server.
The sign-in itself, end to end, is in mcp_oauth_test.py.
"""

import fastapi
import pytest
from fastapi.testclient import TestClient
from starlette.responses import PlainTextResponse
from starlette.types import Receive, Scope, Send

from backend.api.external.v2.app import MCP_PATH, MCPPathWithoutSlash, v2_app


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

    response = TestClient(host).post(
        f"{root}{MCP_PATH}{trailing_slash}", follow_redirects=False
    )

    assert response.status_code == 200
    assert response.text == f"{root}{MCP_PATH}/"


def test_another_path_that_starts_alike_is_left_alone() -> None:
    v2 = fastapi.FastAPI()
    v2.mount(MCP_PATH, _mount)
    v2.add_middleware(MCPPathWithoutSlash)

    response = TestClient(v2).post(f"{MCP_PATH}x", follow_redirects=False)

    assert response.status_code == 404


def test_the_v2_app_serves_the_url_without_the_slash_before_anything_else() -> None:
    """Outermost, so the rate limiter and the router see the usual path."""
    assert v2_app.user_middleware[0].cls is MCPPathWithoutSlash
