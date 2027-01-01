"""Sign-in to a server whose details are only where the MCP authorization spec
says to look: behind the link in its 401, and at the OpenID path-insertion URL.

Nothing in discovery is stubbed: the route, the URL check and the MCP client
talk to a real server on 127.0.0.1."""

import asyncio
from typing import Any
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
from backend.api.features.mcp import routes as routes_module
from backend.api.features.mcp.routes import NO_OAUTH_CODE, router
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


LINKED = "/meta/mcp"
WELL_KNOWN = "/.well-known/oauth-protected-resource/mcp"
ISSUER = "/.well-known/openid-configuration/tenant"
OWN_ISSUER = "/.well-known/oauth-authorization-server"


class Server:
    """An MCP server at ``/mcp`` that refuses the call and links to ``LINKED``.
    It publishes *documents*, by path; a test may change them."""

    def __init__(self) -> None:
        self.url = ""
        self.links = True
        self.stalled_path: str | None = None
        self.stopping = asyncio.Event()
        self.documents: dict[str, dict[str, Any]] = {}

    def publish(self, url: str) -> None:
        self.url = url
        self.documents = {
            LINKED: {
                "resource": f"{url}/mcp",
                "authorization_servers": [f"{url}/tenant"],
                "scopes_supported": ["read"],
            },
            ISSUER: {
                "issuer": f"{url}/tenant",
                "authorization_endpoint": f"{url}/tenant/authorize",
                "token_endpoint": f"{url}/tenant/token",
                "registration_endpoint": f"{url}/tenant/register",
                "token_endpoint_auth_methods_supported": ["none"],
            },
        }

    async def refuse(self, request: web.Request) -> web.Response:
        challenge = "Bearer"
        if self.links:
            challenge += f' resource_metadata="{self.url}{LINKED}"'
        return web.Response(status=401, headers={"WWW-Authenticate": challenge})

    async def register(self, request: web.Request) -> web.Response:
        return web.json_response({"client_id": "registered"}, status=201)

    async def document(self, request: web.Request) -> web.Response:
        if request.path == self.stalled_path:
            await self.stopping.wait()
        document = self.documents.get(request.path)
        if document is None:
            return web.Response(status=404)
        return web.json_response(document)


@pytest_asyncio.fixture
async def server(monkeypatch: pytest.MonkeyPatch):
    server, routes = Server(), web.Application()
    routes.router.add_post("/mcp", server.refuse)
    routes.router.add_post("/tenant/register", server.register)
    routes.router.add_get("/{path:.*}", server.document)
    runner, url = await serve(routes)
    server.publish(url)
    trust_endpoints(monkeypatch, url)
    try:
        yield server
    finally:
        server.stopping.set()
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


def _assert_offered_the_manual_form(response: httpx.Response) -> None:
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    # The connect panel offers the manual-token form off this code.
    assert detail["code"] == NO_OAUTH_CODE
    assert "an auth credential manually" in detail["message"]


def _query(response: httpx.Response) -> dict[str, list[str]]:
    assert response.status_code == 200, response.text
    return parse_qs(urlsplit(response.json()["login_url"]).query)


@pytest.mark.asyncio
async def test_login_reaches_a_server_that_only_links_to_its_sign_in(server: Server):
    response = await _login(f"{server.url}/mcp")

    query = _query(response)
    assert urlsplit(response.json()["login_url"]).path == "/tenant/authorize"
    assert query["client_id"] == ["registered"]
    assert query["resource"] == [f"{server.url}/mcp"]
    assert query["scope"] == ["read"]


@pytest.mark.asyncio
async def test_login_refuses_path_inserted_metadata_for_another_issuer(server: Server):
    server.documents[ISSUER]["issuer"] = f"{server.url}/another-tenant"

    response = await _login(f"{server.url}/mcp")

    assert response.status_code == 400
    assert "does not match where the metadata was published" in (
        response.json()["detail"]
    )


@pytest.mark.asyncio
async def test_a_server_found_by_its_link_alone_needs_a_way_to_register(server: Server):
    del server.documents[ISSUER]["registration_endpoint"]

    _assert_offered_the_manual_form(await _login(f"{server.url}/mcp"))


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"authorization_endpoint": None}, id="no-sign-in-page"),
        pytest.param({"token_endpoint": None}, id="no-token-endpoint"),
        pytest.param({"issuer": "https://other.example"}, id="another-issuer"),
        pytest.param({"issuer": "https://["}, id="malformed-issuer"),
        pytest.param({"authorization_endpoint": "javascript:1"}, id="not-a-web-page"),
        pytest.param(
            {"token_endpoint_auth_methods_supported": ["client_secret_post"]},
            id="needs-a-registered-app",
        ),
    ],
)
@pytest.mark.asyncio
async def test_well_known_details_sign_in_would_refuse_do_not_count_as_found(
    server: Server, changes: dict[str, Any]
):
    del server.documents[ISSUER]["registration_endpoint"]
    document = {**server.documents[ISSUER], "issuer": server.url, **changes}
    server.documents[OWN_ISSUER] = {
        key: value for key, value in document.items() if value is not None
    }

    _assert_offered_the_manual_form(await _login(f"{server.url}/mcp"))


@pytest.mark.asyncio
async def test_a_malformed_issuer_is_refused(server: Server):
    server.documents[ISSUER]["issuer"] = "https://["

    response = await _login(f"{server.url}/mcp")

    assert response.status_code == 400
    assert "an issuer that does not match" in response.json()["detail"]


@pytest.mark.asyncio
async def test_a_link_to_a_malformed_authorization_server_leaves_the_well_known_url(
    server: Server,
):
    server.documents[WELL_KNOWN] = server.documents[LINKED]
    server.documents[LINKED] = {
        **server.documents[LINKED],
        "authorization_servers": ["https://["],
    }

    assert _query(await _login(f"{server.url}/mcp"))["client_id"] == ["registered"]


@pytest.mark.parametrize("stalled", [LINKED, WELL_KNOWN, ISSUER])
@pytest.mark.asyncio
async def test_a_server_too_slow_to_describe_its_sign_in_offers_the_manual_form(
    server: Server, monkeypatch: pytest.MonkeyPatch, stalled: str
):
    """One limit covers every lookup, whichever of them is slow."""
    monkeypatch.setattr(routes_module, "_DISCOVERY_TIMEOUT_SECONDS", 0.5)
    del server.documents[ISSUER]["registration_endpoint"]
    server.stalled_path = stalled

    response = await _login(f"{server.url}/mcp")

    _assert_offered_the_manual_form(response)
    assert "took too long" in response.json()["detail"]["message"]


@pytest.mark.asyncio
async def test_a_well_known_url_naming_a_private_address_does_not_count_as_found(
    server: Server,
):
    del server.documents[ISSUER]["registration_endpoint"]
    server.documents[WELL_KNOWN] = {
        **server.documents[LINKED],
        "authorization_servers": ["https://10.0.0.5"],
    }

    _assert_offered_the_manual_form(await _login(f"{server.url}/mcp"))


@pytest.mark.parametrize(
    "broken",
    [
        pytest.param(
            (LINKED, {"authorization_servers": ["https://10.0.0.5"]}),
            id="private-authorization-server",
        ),
        pytest.param((ISSUER, {"issuer": "https://other.example"}), id="wrong-issuer"),
        pytest.param((ISSUER, {"registration_endpoint": None}), id="no-registration"),
        pytest.param(
            (ISSUER, {"registration_endpoint": "https://10.0.0.5/register"}),
            id="private-registration",
        ),
        pytest.param(
            (ISSUER, {"token_endpoint_auth_methods_supported": ["private_key_jwt"]}),
            id="unsupported-client-authentication",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_server_that_signs_in_without_its_link_signs_in_the_same_way(
    server: Server, broken: tuple[str, dict[str, Any]]
):
    """Its well-known details are used in full, its own issuer included."""
    server.documents[OWN_ISSUER] = {
        **server.documents[ISSUER],
        "issuer": server.url,
        "authorization_endpoint": f"{server.url}/own/authorize",
    }
    path, changes = broken
    server.documents[path] = {**server.documents[path], **changes}

    response = await _login(f"{server.url}/mcp")

    assert _query(response)["client_id"] == ["registered"]
    assert "resource" not in _query(response)
    assert urlsplit(response.json()["login_url"]).path == "/own/authorize"


@pytest.mark.asyncio
async def test_a_linked_authorization_server_that_stalls_leaves_time_for_the_others(
    server: Server, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(routes_module, "_LINKED_DETAILS_TIMEOUT_SECONDS", 0.05)
    server.documents[OWN_ISSUER] = {
        **server.documents[ISSUER],
        "issuer": server.url,
        "authorization_endpoint": f"{server.url}/own/authorize",
    }
    server.stalled_path = ISSUER

    response = await _login(f"{server.url}/mcp")

    assert _query(response)["client_id"] == ["registered"]
    assert urlsplit(response.json()["login_url"]).path == "/own/authorize"


@pytest.mark.asyncio
async def test_a_linked_authorization_server_that_stalls_alone_offers_the_manual_form(
    server: Server, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(routes_module, "_LINKED_DETAILS_TIMEOUT_SECONDS", 0.05)
    server.stalled_path = ISSUER

    response = await _login(f"{server.url}/mcp")

    _assert_offered_the_manual_form(response)
    assert "took too long" in response.json()["detail"]["message"]


@pytest.mark.asyncio
async def test_linked_registration_that_cannot_be_used_is_refused(server: Server):
    server.documents[ISSUER]["registration_endpoint"] = "https://10.0.0.5/register"

    response = await _login(f"{server.url}/mcp")

    assert response.status_code == 400
    assert "registration URL is invalid" in response.json()["detail"]


@pytest.mark.asyncio
async def test_a_link_to_a_private_authorization_server_is_refused(server: Server):
    server.documents[LINKED]["authorization_servers"] = ["https://10.0.0.5"]

    response = await _login(f"{server.url}/mcp")

    assert response.status_code == 400
    assert "Invalid authorization server URL" in response.json()["detail"]


@pytest.mark.parametrize("path", [LINKED, WELL_KNOWN])
@pytest.mark.parametrize(
    "authorization_servers",
    [
        [],
        [None],
        [123],
        [{"issuer": "x"}],
        {"issuer": "x"},
        5,
        ["https://["],
        ["https://auth.example.com:99999"],
    ],
)
@pytest.mark.asyncio
async def test_malformed_authorization_servers_offer_the_manual_form(
    server: Server, path: str, authorization_servers: Any
):
    document = server.documents.pop(LINKED)
    server.documents[path] = {
        **document,
        "authorization_servers": authorization_servers,
    }

    _assert_offered_the_manual_form(await _login(f"{server.url}/mcp"))


@pytest.mark.asyncio
async def test_a_malformed_well_known_document_does_not_count_as_found(server: Server):
    del server.documents[ISSUER]["registration_endpoint"]
    server.documents[WELL_KNOWN] = {
        **server.documents[LINKED],
        "authorization_servers": [123],
    }

    _assert_offered_the_manual_form(await _login(f"{server.url}/mcp"))


@pytest.mark.parametrize("links", [True, False], ids=["with-a-link", "without-one"])
@pytest.mark.asyncio
async def test_a_server_at_a_well_known_url_keeps_the_placeholder_client(
    server: Server, links: bool
):
    del server.documents[ISSUER]["registration_endpoint"]
    server.documents[WELL_KNOWN] = server.documents[LINKED]
    server.links = links

    assert _query(await _login(f"{server.url}/mcp"))["client_id"] == [
        "autogpt-platform"
    ]


@pytest.mark.asyncio
async def test_a_linking_server_that_is_its_own_issuer_keeps_the_placeholder_client(
    server: Server,
):
    del server.documents[ISSUER]["registration_endpoint"]
    server.documents[OWN_ISSUER] = {
        **server.documents[ISSUER],
        "issuer": server.url,
        "authorization_endpoint": f"{server.url}/own/authorize",
    }

    response = await _login(f"{server.url}/mcp")

    assert _query(response)["client_id"] == ["autogpt-platform"]
    assert urlsplit(response.json()["login_url"]).path == "/own/authorize"
