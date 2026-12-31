"""Sign-in to a server whose details are only where the MCP authorization spec
says to look: behind the link in its 401, and at the OpenID path-insertion URL.

Nothing in discovery is stubbed: the route, the URL check and the MCP client
talk to a real server on 127.0.0.1."""

from unittest.mock import AsyncMock, patch
from urllib.parse import parse_qs, urlsplit

import fastapi
import httpx
import pytest
import pytest_asyncio
from aiohttp import web
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.models import RequestContext

from backend.api.credential_scope import credential_user_id
from backend.api.features.mcp.routes import router
from backend.util.request_test_helpers import serve, trust_endpoints

app = fastapi.FastAPI()
app.include_router(router)
app.dependency_overrides[credential_user_id] = lambda: "test-user-id"
app.dependency_overrides[get_request_context] = lambda: RequestContext(
    user_id="test-user-id",
    org_id="test-org",
    team_id=None,
    is_org_owner=True,
    is_org_admin=True,
    is_org_billing_manager=False,
    is_team_admin=False,
    is_team_billing_manager=False,
    seat_status="ACTIVE",
)


@pytest_asyncio.fixture
async def origin(monkeypatch: pytest.MonkeyPatch):
    """The server's origin, and the issuer paths its authorization server
    metadata declares: the last one counts."""
    server = web.Application()
    issuer_paths = ["/tenant"]

    async def refuse(request: web.Request) -> web.Response:
        challenge = f'Bearer resource_metadata="{url}/meta/mcp"'
        return web.Response(status=401, headers={"WWW-Authenticate": challenge})

    async def resource(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "resource": f"{url}/mcp",
                "authorization_servers": [f"{url}/tenant"],
                "scopes_supported": ["read"],
            }
        )

    async def issuer(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "issuer": f"{url}{issuer_paths[-1]}",
                "authorization_endpoint": f"{url}/tenant/authorize",
                "token_endpoint": f"{url}/tenant/token",
                "registration_endpoint": f"{url}/tenant/register",
                "token_endpoint_auth_methods_supported": ["none"],
            }
        )

    async def register(request: web.Request) -> web.Response:
        return web.json_response({"client_id": "registered"}, status=201)

    server.router.add_post("/mcp", refuse)
    server.router.add_get("/meta/mcp", resource)
    server.router.add_get("/.well-known/openid-configuration/tenant", issuer)
    server.router.add_post("/tenant/register", register)
    runner, url = await serve(server)
    trust_endpoints(monkeypatch, url)
    try:
        yield url, issuer_paths
    finally:
        await runner.cleanup()


async def _login(server_url: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    with (
        patch("backend.api.features.mcp.routes.creds_manager") as creds_manager,
        patch("backend.api.features.mcp.routes.settings") as settings,
    ):
        creds_manager.store.store_state_token = AsyncMock(
            return_value=("state", "challenge")
        )
        settings.config.frontend_base_url = "https://platform.example.com"
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
            return await c.post("/oauth/login", json={"server_url": server_url})


@pytest.mark.asyncio
async def test_login_reaches_a_server_that_only_links_to_its_sign_in(origin):
    url, _ = origin

    response = await _login(f"{url}/mcp")

    assert response.status_code == 200, response.text
    login_url = urlsplit(response.json()["login_url"])
    query = parse_qs(login_url.query)
    assert login_url.path == "/tenant/authorize"
    assert query["client_id"] == ["registered"]
    assert query["resource"] == [f"{url}/mcp"]
    assert query["scope"] == ["read"]


@pytest.mark.asyncio
async def test_login_refuses_path_inserted_metadata_for_another_issuer(origin):
    url, issuer_paths = origin
    issuer_paths.append("/another-tenant")

    response = await _login(f"{url}/mcp")

    assert response.status_code == 400
    assert "does not match where the metadata was published" in (
        response.json()["detail"]
    )
