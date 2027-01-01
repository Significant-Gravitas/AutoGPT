"""offline_access, which some MCP clients add to the permissions they ask for
(Muse does), asks for a refresh token. Every sign-in gets one, so the server
neither refuses it nor grants anything for it, and doesn't advertise it."""

import base64
import hashlib
import secrets
import uuid
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from prisma.enums import APIKeyPermission
from prisma.models import OAuthApplication as PrismaOAuthApplication

from backend.api.external.v2.mcp_scopes import mcp_scopes
from backend.api.external.v2.mcp_server import WELL_KNOWN_PROTECTED_RESOURCE_PATH
from backend.api.features import oauth, oauth_registration
from backend.api.features.oauth_metadata import WELL_KNOWN_AUTHORIZATION_SERVER_PATH
from backend.api.features.oauth_registration import (
    ClientRegistrationRequest,
    registration_problem,
)
from backend.api.rest_api import app
from backend.data.auth.oauth import register_public_client
from backend.data.user import get_or_create_user_with_status

USER_ID = "b2ce48c6-c284-4037-bc8b-cd5dcf05681b"
REDIRECT_URI = "http://localhost:8765/callback"
OFFLINE = "offline_access"


@pytest_asyncio.fixture(loop_scope="session")
async def client(
    server, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[httpx.AsyncClient, None]:
    await get_or_create_user_with_status(
        {"sub": USER_ID, "email": "oauth-offline-access-test@example.com"}
    )
    # Put back, not removed: the session's server fixture sets its own.
    monkeypatch.setitem(app.dependency_overrides, get_user_id, lambda: USER_ID)
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", True
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as http_client:
        yield http_client


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "scope, granted",
    [
        (f"READ_LIBRARY {OFFLINE}", ["READ_LIBRARY"]),
        # Alone it names no permission, so the client gets the MCP server's,
        # as one that names none does.
        (OFFLINE, None),
    ],
    ids=["beside a permission", "alone"],
)
async def test_a_client_asking_for_offline_access_registers_without_it(
    client: httpx.AsyncClient,
    fresh_registration_limits: None,
    scope: str,
    granted: list[str] | None,
):
    response = await client.post(
        "/api/oauth/register", json={"redirect_uris": [REDIRECT_URI], "scope": scope}
    )
    assert response.status_code == 201, response.text
    client_id = response.json()["client_id"]
    try:
        stored = await PrismaOAuthApplication.prisma().find_unique(
            where={"clientId": client_id}
        )
    finally:
        await PrismaOAuthApplication.prisma().delete_many(where={"clientId": client_id})

    expected = set(granted or mcp_scopes())
    assert set(response.json()["scope"].split()) == expected
    assert stored is not None and set(stored.scopes) == expected


def test_offline_access_doesnt_excuse_a_permission_the_mcp_server_doesnt_use():
    assert "MANAGE_INTEGRATIONS" not in mcp_scopes()
    problem = registration_problem(
        ClientRegistrationRequest(
            redirect_uris=[REDIRECT_URI], scope=f"{OFFLINE} MANAGE_INTEGRATIONS"
        )
    )

    assert problem is not None and problem.error == "invalid_client_metadata"
    assert problem.error_description == (
        "Not a permission the MCP server uses: MANAGE_INTEGRATIONS"
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_sign_in_asking_for_offline_access_gets_tokens_without_it(
    client: httpx.AsyncClient,
):
    public = await register_public_client(
        name="Offline access test",
        redirect_uris=[REDIRECT_URI],
        grant_types=["authorization_code", "refresh_token"],
        scopes=[APIKeyPermission(s) for s in mcp_scopes()],
    )
    verifier = secrets.token_urlsafe(48)
    try:
        # Padded, as a client may send it: each entry is stripped first.
        approved = await _authorize(
            client, public.client_id, [*mcp_scopes(), f" {OFFLINE} "], _s256(verifier)
        )
        tokens = await client.post(
            "/api/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": _query(approved)["code"][0],
                "redirect_uri": REDIRECT_URI,
                "client_id": public.client_id,
                "code_verifier": verifier,
            },
        )
    finally:
        await PrismaOAuthApplication.prisma().delete(where={"id": public.id})

    assert tokens.status_code == 200, tokens.text
    assert tokens.json()["refresh_token"]
    assert set(tokens.json()["scope"].split()) == set(mcp_scopes())


@pytest.mark.asyncio(loop_scope="session")
async def test_offline_access_alone_is_no_permission_to_approve(
    client: httpx.AsyncClient,
):
    public = await register_public_client(
        name="Offline access test",
        redirect_uris=[REDIRECT_URI],
        grant_types=["authorization_code", "refresh_token"],
        scopes=[APIKeyPermission.READ_LIBRARY],
    )
    try:
        response = await _authorize(
            client, public.client_id, [OFFLINE], _s256(secrets.token_urlsafe(48))
        )
    finally:
        await PrismaOAuthApplication.prisma().delete(where={"id": public.id})

    query = _query(response)
    assert query["error"] == ["invalid_scope"]
    assert "code" not in query


@pytest.mark.asyncio(loop_scope="session")
async def test_an_app_allowed_everything_can_ask_for_it_and_offline_access(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
):
    """The request takes one scope per permission plus the ignored ones."""
    monkeypatch.setattr(
        oauth, "is_local_executor_enabled", AsyncMock(return_value=True)
    )
    every = list(APIKeyPermission)
    owned = await PrismaOAuthApplication.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "name": "Offline access test",
            "clientId": f"test_client_{secrets.token_urlsafe(8)}",
            "redirectUris": [REDIRECT_URI],
            "scopes": every,
            "ownerId": USER_ID,
        }
    )
    try:
        response = await _authorize(
            client,
            owned.clientId,
            [*(p.value for p in every), OFFLINE],
            _s256(secrets.token_urlsafe(48)),
        )
    finally:
        await PrismaOAuthApplication.prisma().delete(where={"id": owned.id})

    assert "code" in _query(response), response.text


async def test_neither_metadata_document_advertises_offline_access():
    """Advertised, it would be added by clients that only send what's
    advertised, Antigravity's among them, for nothing."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as http_client:
        resource = await http_client.get(WELL_KNOWN_PROTECTED_RESOURCE_PATH)
        server_metadata = await http_client.get(WELL_KNOWN_AUTHORIZATION_SERVER_PATH)

    assert resource.status_code == server_metadata.status_code == 200
    assert resource.json()["scopes_supported"]
    assert OFFLINE not in resource.json()["scopes_supported"]
    assert server_metadata.json()["scopes_supported"]
    assert OFFLINE not in server_metadata.json()["scopes_supported"]


async def _authorize(
    client: httpx.AsyncClient, client_id: str, scopes: list[str], challenge: str
) -> httpx.Response:
    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": client_id,
            "redirect_uri": REDIRECT_URI,
            "scopes": scopes,
            "state": "state",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
    )
    assert response.status_code == 200, response.text
    return response


def _query(response: httpx.Response) -> dict[str, list[str]]:
    return parse_qs(urlparse(response.json()["redirect_url"]).query)


def _s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
