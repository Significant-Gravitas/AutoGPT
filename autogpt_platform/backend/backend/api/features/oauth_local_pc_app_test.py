"""The Local PC app a self-hosted install registers before any account exists,
so with no owner: a computer signs in through it, an app that registered
itself never passes for it, and none is registered under a client ID that is
a web address."""

import base64
import hashlib
import secrets
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from prisma.enums import APIKeyPermission
from prisma.models import OAuthApplication as PrismaOAuthApplication
from prisma.models import Organization, User

from backend.api.features import oauth, oauth_registration
from backend.api.features.local_executor import oauth_app as local_pc_app
from backend.api.rest_api import app
from backend.cli import register_local_executor_app
from backend.data import db
from backend.data.auth.oauth import (
    OAuthApplicationInfo,
    cleanup_expired_oauth_tokens,
    create_refresh_token,
    introspect_token,
    register_public_client,
)
from backend.data.user import get_or_create_user_with_status

USER_ID = "3b6f9d2e-8a41-4c57-9e0d-5f2c7a1b4e93"
# Where `autogpt-shim auth` listens when the first of its ports is free.
CALLBACK = local_pc_app.REDIRECT_URIS[0]
LOCAL_PC = APIKeyPermission.CONNECT_LOCAL_EXECUTOR.value


@pytest_asyncio.fixture(loop_scope="session")
async def account(server) -> AsyncGenerator[str, None]:
    """The user who signs a computer in, removed afterwards with what signing
    up made for them."""
    try:
        await get_or_create_user_with_status(
            {"sub": USER_ID, "email": "oauth-local-pc-app-test@example.com"}
        )
        yield USER_ID
    finally:
        # The personal org has no FK to its User, so it would outlive the
        # User's cascade; deleting it takes its members, team and balance.
        await Organization.prisma().delete_many(where={"bootstrapUserId": USER_ID})
        await User.prisma().delete_many(where={"id": USER_ID})


@pytest_asyncio.fixture(loop_scope="session")
async def client(
    account: str, monkeypatch: pytest.MonkeyPatch
) -> AsyncGenerator[httpx.AsyncClient, None]:
    # Put back, not removed: the session's server fixture sets its own.
    monkeypatch.setitem(app.dependency_overrides, get_user_id, lambda: account)
    # Linking a computer belongs to the Local PC rollout; this user is in it.
    monkeypatch.setattr(
        oauth, "is_local_executor_enabled", AsyncMock(return_value=True)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as http_client:
        yield http_client


@pytest.fixture
def local_pc_client_id(monkeypatch: pytest.MonkeyPatch) -> str:
    """The deployment's Local PC client ID, one of this test's own, so no
    other test's row is in the way."""
    client_id = f"local-executor-{uuid.uuid4().hex[:8]}"
    monkeypatch.setenv("CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID", client_id)
    return client_id


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("self_registration", [True, False], ids=["on", "off"])
async def test_a_computer_signs_in_through_the_app_an_install_registered(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    local_pc_client_id: str,
    self_registration: bool,
):
    """`autogpt-shim auth` after the installer's step: the consent page, then
    authorize, token and refresh asking for the Local PC permission, and the
    token passes the check a computer's connection makes. Turning
    self-registration off changes nothing: no client registered this app."""
    _allow_registration(monkeypatch, self_registration)
    # The installer's command against this database: the session's connection
    # stands in for the one it opens and closes.
    monkeypatch.setattr(db, "connect", AsyncMock())
    monkeypatch.setattr(db, "disconnect", AsyncMock())
    verifier = secrets.token_urlsafe(48)
    try:
        assert await register_local_executor_app._run() == 0
        stored = await PrismaOAuthApplication.prisma().find_unique_or_raise(
            where={"clientId": local_pc_client_id}
        )
        assert stored.ownerId is None

        shown = await client.get(
            f"/api/oauth/app/{local_pc_client_id}", params={"redirect_uri": CALLBACK}
        )
        assert shown.status_code == 200, shown.text
        assert shown.json()["local_pc"] is True
        assert shown.json()["self_registered"] is False

        query = await _authorize(client, local_pc_client_id, verifier)
        assert "error" not in query, query

        exchanged = await client.post(
            "/api/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": query["code"][0],
                "redirect_uri": CALLBACK,
                "client_id": local_pc_client_id,
                "code_verifier": verifier,
            },
        )
        assert exchanged.status_code == 200, exchanged.text
        assert exchanged.json()["scopes"] == [LOCAL_PC]

        refreshed = await client.post(
            "/api/oauth/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": exchanged.json()["refresh_token"],
                "client_id": local_pc_client_id,
            },
        )
        assert refreshed.status_code == 200, refreshed.text
        assert refreshed.json()["scopes"] == [LOCAL_PC]

        connection = await introspect_token(
            refreshed.json()["access_token"], token_type_hint="access_token"
        )
    finally:
        await PrismaOAuthApplication.prisma().delete_many(
            where={"clientId": local_pc_client_id}
        )

    # What local_executor/websocket.py requires before it binds a computer.
    assert connection.active
    assert connection.client_id == local_pc_client_id
    assert connection.user_id == USER_ID
    assert LOCAL_PC in (connection.scopes or [])


@pytest.mark.asyncio(loop_scope="session")
async def test_an_app_that_registered_itself_cannot_get_the_local_pc_permission(
    client: httpx.AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
    fresh_registration_limits: None,
    local_pc_client_id: str,
):
    """The Local PC app is told apart by its client ID being the one the
    settings name, which no registration is given. Registering can't ask for
    the permission, and an app with no owner that copies everything else
    about the Local PC app, the permission included (an admin can add it), is
    still held to the MCP server's permissions."""
    _allow_registration(monkeypatch, True)
    registered = await client.post(
        "/api/oauth/register",
        json={"redirect_uris": [CALLBACK], "scope": LOCAL_PC},
    )
    lookalike = await register_public_client(
        name=local_pc_app.APP_NAME,
        redirect_uris=local_pc_app.REDIRECT_URIS,
        grant_types=local_pc_app.GRANT_TYPES,
        scopes=local_pc_app.SCOPES,
    )
    try:
        shown = await client.get(
            f"/api/oauth/app/{lookalike.client_id}", params={"redirect_uri": CALLBACK}
        )
        query = await _authorize(client, lookalike.client_id, secrets.token_urlsafe(48))
        refreshed = await _refresh_a_local_pc_grant(client, lookalike)
    finally:
        await PrismaOAuthApplication.prisma().delete_many(where={"id": lookalike.id})

    assert registered.status_code == 400, registered.text
    assert registered.json()["error"] == "invalid_client_metadata"
    assert LOCAL_PC in registered.json()["error_description"]
    assert lookalike.client_id != local_pc_client_id
    assert shown.status_code == 200, shown.text
    assert shown.json()["self_registered"] is True
    assert shown.json()["local_pc"] is False
    assert query["error"] == ["invalid_scope"]
    assert "code" not in query
    assert refreshed.status_code == 400, refreshed.text
    assert LOCAL_PC in refreshed.json()["detail"]


@pytest.mark.asyncio(loop_scope="session")
async def test_cleanup_keeps_the_local_pc_app_an_install_registered(
    client: httpx.AsyncClient, local_pc_client_id: str
):
    """A computer may not sign in for months, and the app must still be there
    when it does."""
    assert await local_pc_app.ensure_local_executor_oauth_app(None) == "created"
    try:
        # No computer has signed in for far longer than the idle limit.
        await PrismaOAuthApplication.prisma().update_many(
            where={"clientId": local_pc_client_id},
            data={"lastUsedAt": datetime.now(UTC) - timedelta(days=400)},
        )
        await cleanup_expired_oauth_tokens()
        remaining = await PrismaOAuthApplication.prisma().find_unique(
            where={"clientId": local_pc_client_id}
        )
    finally:
        await PrismaOAuthApplication.prisma().delete_many(
            where={"clientId": local_pc_client_id}
        )

    assert remaining is not None
    assert remaining.ownerId is None


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "registered, refused",
    [("nothing", True), ("without an owner", True), ("by an admin", False)],
    ids=["unregistered", "no-owner", "admin-owned"],
)
async def test_the_installer_registers_no_app_under_a_client_id_that_is_a_web_address(
    account: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    registered: str,
    refused: bool,
):
    """A client ID that is a metadata document's address belongs to that
    document, and the routes take an app with no owner under it for the client
    the document describes, which can never sign a computer in. So the
    installer's command registers nothing there and fails, saying why, and the
    installer then prints how to retry. An app an admin registered there has
    an owner, which the routes accept, so the command leaves it and succeeds."""
    client_id = f"https://executor-{uuid.uuid4().hex[:8]}.example/oauth/client.json"
    monkeypatch.setenv("CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID", client_id)
    # The session's connection stands in for the one the command opens.
    monkeypatch.setattr(db, "connect", AsyncMock())
    monkeypatch.setattr(db, "disconnect", AsyncMock())
    try:
        if registered != "nothing":
            await local_pc_app.ensure_local_executor_oauth_app(
                account if registered == "by an admin" else None
            )
        before = await PrismaOAuthApplication.prisma().find_unique(
            where={"clientId": client_id}
        )
        status = await register_local_executor_app._run()
        after = await PrismaOAuthApplication.prisma().find_unique(
            where={"clientId": client_id}
        )
    finally:
        await PrismaOAuthApplication.prisma().delete_many(where={"clientId": client_id})

    assert status == (1 if refused else 0)
    assert after == before
    error = capsys.readouterr().err
    assert ("CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID" in error) is refused
    assert ("delete it in the admin area first" in error) is refused


async def _authorize(
    client: httpx.AsyncClient, client_id: str, verifier: str
) -> dict[str, list[str]]:
    """Approve a sign-in asking for the Local PC permission, as the consent
    page does, and return the query of the redirect back to the computer."""
    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": client_id,
            "redirect_uri": CALLBACK,
            "scopes": [LOCAL_PC],
            "state": "state",
            "response_type": "code",
            "code_challenge": _s256(verifier),
            "code_challenge_method": "S256",
        },
    )
    assert response.status_code == 200, response.text
    return parse_qs(urlparse(response.json()["redirect_url"]).query)


async def _refresh_a_local_pc_grant(
    client: httpx.AsyncClient, registered: OAuthApplicationInfo
) -> httpx.Response:
    token = await create_refresh_token(
        registered.id, USER_ID, [APIKeyPermission.CONNECT_LOCAL_EXECUTOR]
    )
    return await client.post(
        "/api/oauth/token",
        data={
            "grant_type": "refresh_token",
            "refresh_token": token.token.get_secret_value(),
            "client_id": registered.client_id,
        },
    )


def _allow_registration(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", enabled
    )


def _s256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
