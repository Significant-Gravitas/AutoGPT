"""The MCP routes reach an MCP server on the operator's own network only when
TRUST_ENDPOINTS_FOR_REQUESTS lists its host.

Unlike ``test_routes.py``, nothing here bypasses the URL check: each request
goes through the route, ``validate_url_host`` and the MCP client to a real
MCP server on 127.0.0.1, which the check refuses unless it is trusted.
"""

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.models import RequestContext

from backend.api.features.mcp.routes import router
from backend.blocks.mcp.protocol import era_cache
from backend.blocks.mcp.test_server import TEST_TOOLS, create_test_mcp_app
from backend.util.request_test_helpers import serve, trust_endpoints


def _personal_context(user_id: str) -> RequestContext:
    """The caller naming no organization: their personal scope, where the
    paywall and private connections read no membership row."""
    return RequestContext(
        user_id=user_id,
        org_id=None,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


app = fastapi.FastAPI()
app.include_router(router)
# The caller and the paywall both come from the request context.
app.dependency_overrides[get_request_context] = lambda: _personal_context(
    "test-user-id"
)

REFUSED = (
    "Invalid server URL: Access to blocked or private IP address 127.0.0.1 "
    "for hostname 127.0.0.1 is not allowed."
)


@pytest_asyncio.fixture
async def client():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest_asyncio.fixture
async def mcp_server():
    """A legacy-era MCP server on 127.0.0.1, and the requests it was sent."""
    mcp_app = create_test_mcp_app(era="legacy")
    runner, url = await serve(mcp_app)
    era_cache.clear()
    try:
        yield f"{url}/mcp", mcp_app["requests"]
    finally:
        era_cache.clear()
        await runner.cleanup()


@pytest.fixture
def trust(monkeypatch: pytest.MonkeyPatch):
    def set_trusted(*entries: str) -> None:
        trust_endpoints(monkeypatch, *entries)

    return set_trusted


async def discover(client: httpx.AsyncClient, server_url: str) -> httpx.Response:
    return await client.post(
        "/discover-tools",
        json={"server_url": server_url, "use_saved_credentials": False},
    )


@pytest.mark.asyncio
async def test_a_private_server_nothing_trusts_is_refused_unasked(
    client, mcp_server, trust
):
    url, received = mcp_server
    trust()

    response = await discover(client, url)

    assert (response.status_code, response.json()) == (400, {"detail": REFUSED})
    assert received == []


@pytest.mark.asyncio
async def test_a_trusted_private_server_lists_its_tools(client, mcp_server, trust):
    url, received = mcp_server
    trust("127.0.0.1")

    response = await discover(client, url)

    assert response.status_code == 200, response.text
    assert [tool["name"] for tool in response.json()["tools"]] == [
        tool["name"] for tool in TEST_TOOLS
    ]
    assert [request["method"] for request in received] == [
        "server/discover",
        "initialize",
        "notifications/initialized",
        "tools/list",
    ]


@pytest.mark.asyncio
async def test_only_the_listed_host_is_trusted(client, mcp_server, trust):
    url, received = mcp_server
    trust("mcp.internal", "10.0.0.5")

    response = await discover(client, url)

    assert (response.status_code, response.json()) == (400, {"detail": REFUSED})
    assert received == []


@pytest.mark.asyncio
async def test_a_token_for_a_trusted_server_still_needs_https(
    client, mcp_server, trust
):
    """Trusting a host lets the backend reach it, never send it a credential
    in cleartext."""
    url, received = mcp_server
    trust("127.0.0.1")

    response = await client.post(
        "/token", json={"server_url": url, "token": "journey-token"}
    )

    assert response.status_code == 400
    assert "must be reached over https://" in response.json()["detail"]
    assert received == []
