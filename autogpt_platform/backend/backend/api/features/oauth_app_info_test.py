from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch
from urllib.parse import quote

import httpx
import pytest
from autogpt_libs.auth import get_user_id
from fastapi import FastAPI, HTTPException
from prisma.enums import APIKeyPermission

from backend.api.features import (
    oauth,
    oauth_client_metadata,
    oauth_client_policy,
    oauth_registration,
)
from backend.api.features.oauth_client_metadata import ClientMetadataError
from backend.data.auth.oauth import OAuthApplicationInfo

REGISTERED = "https://client.example/callback"
OTHER = "https://other.example/callback"


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect_uri", [REGISTERED, None])
async def test_app_info_answers_for_a_registered_or_absent_redirect_uri(redirect_uri):
    info = await _get_app_info(redirect_uri)

    assert info.name == "Test app"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "redirect_uri",
    [
        "https://evil.example/phish",
        f"{REGISTERED}/",
        "javascript:alert(document.domain)//",
    ],
)
async def test_app_info_refuses_a_redirect_uri_the_app_did_not_register(
    redirect_uri,
):
    with pytest.raises(HTTPException) as error:
        await _get_app_info(redirect_uri)

    assert error.value.status_code == 400


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_id", "local_pc"),
    [("autogpt-local-executor", True), ("client-123", False)],
)
async def test_app_info_says_which_app_is_the_instances_own_for_a_computer(
    client_id: str, local_pc: bool
):
    """The consent page asks about the computer for that app alone, and goes
    by this answer: an app's name is whatever it was registered with."""
    info = await _get_app_info(REGISTERED, client_id=client_id)

    assert info.local_pc is local_pc


@pytest.mark.asyncio
async def test_a_self_registered_app_is_not_found_while_registration_is_off(
    monkeypatch: pytest.MonkeyPatch,
):
    """The consent page and the setup wizard would otherwise offer a sign-in
    that /authorize refuses."""
    _allow_registration(monkeypatch, False)

    with pytest.raises(HTTPException) as error:
        await _get_app_info(None, owner_id=None)

    assert error.value.status_code == 404


@pytest.mark.asyncio
async def test_a_self_registered_app_is_shown_as_one_while_registration_is_on(
    monkeypatch: pytest.MonkeyPatch,
):
    _allow_registration(monkeypatch, True)

    info = await _get_app_info(None, owner_id=None)

    assert info.self_registered


@pytest.mark.asyncio
async def test_the_local_pc_app_an_install_registered_is_the_instances_own(
    monkeypatch: pytest.MonkeyPatch,
):
    """It has no owner because no account existed yet, but no client
    registered it: the page shows it with registration off too, and not as
    an app nobody reviewed."""
    monkeypatch.setenv(
        "CHAT_LOCAL_PC_EXECUTOR_OAUTH_CLIENT_ID", "autogpt-local-executor"
    )
    _allow_registration(monkeypatch, False)

    info = await _get_app_info(
        REGISTERED, owner_id=None, client_id="autogpt-local-executor"
    )

    assert info.local_pc
    assert not info.self_registered


@pytest.mark.asyncio
@pytest.mark.parametrize("redirect_uri", [REGISTERED, OTHER])
async def test_app_info_refuses_an_app_that_sends_users_to_a_blocked_host(
    monkeypatch: pytest.MonkeyPatch, redirect_uri: str
):
    """Through any of its redirect URIs, so the page offers no sign-in that
    /token would refuse."""
    monkeypatch.setattr(
        oauth_client_policy.settings.config,
        "oauth_blocked_client_hosts",
        ["client.example"],
    )

    with pytest.raises(HTTPException) as error:
        await _get_app_info(redirect_uri, also=OTHER)

    assert error.value.status_code == 404


@pytest.mark.asyncio
async def test_app_info_refuses_an_app_whose_link_scheme_is_blocked(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        oauth_client_policy.settings.config,
        "oauth_blocked_client_hosts",
        ["com.evil.app"],
    )

    with pytest.raises(HTTPException) as error:
        await _get_app_info(REGISTERED, also="com.evil.app:/callback")

    assert error.value.status_code == 404


@pytest.mark.asyncio
async def test_app_info_accepts_a_desktop_apps_registered_link():
    link = "cursor://anysphere.cursor-mcp/oauth/callback"

    info = await _get_app_info(link, registered=link)

    assert info.name == "Test app"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "client_id, host, verified",
    [
        ("https://claude.ai/oauth/claude-code-client-metadata", "claude.ai", True),
        ("https://agents.example/oauth/client.json", "agents.example", False),
        ("https://muse.ai/oauth/client.json", "muse.ai", True),
        ("https://muse.ai/oauth/other.json", "muse.ai", False),
    ],
)
async def test_a_client_identified_by_a_metadata_document_is_shown_by_its_host(
    monkeypatch: pytest.MonkeyPatch, client_id: str, host: str, verified: bool
):
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_client_id_metadata_documents",
        True,
    )
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_verified_client_hosts",
        ["claude.ai", "chatgpt.com"],
    )
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_verified_client_ids",
        ["https://muse.ai/oauth/client.json"],
    )
    app = (_app_info_app(None, REGISTERED)).model_copy(update={"client_id": client_id})
    find = AsyncMock(return_value=app)

    with patch.object(oauth, "find_metadata_document_client", find):
        info = await oauth.get_oauth_app_info(
            client_id, redirect_uri=REGISTERED, user_id="user"
        )

    find.assert_awaited_once_with(client_id, "user")
    assert info.client_host == host
    assert info.verified is verified
    assert info.self_registered


@pytest.mark.asyncio
async def test_the_consent_page_can_look_up_a_client_whose_id_is_a_url(
    monkeypatch: pytest.MonkeyPatch,
):
    """A metadata document's URL is the client ID, and its slashes reach the
    route decoded, as the platform's proxy sends them."""
    client_id = "https://agents.example/oauth/client.json"
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_client_id_metadata_documents",
        True,
    )
    app = (_app_info_app(None, REGISTERED)).model_copy(update={"client_id": client_id})
    find = AsyncMock(return_value=app)
    api = FastAPI()
    api.include_router(oauth.router, prefix="/api/oauth")
    api.dependency_overrides[get_user_id] = lambda: "user"

    with patch.object(oauth, "find_metadata_document_client", find):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=api), base_url="http://test"
        ) as client:
            response = await client.get(
                f"/api/oauth/app/{quote(client_id, safe='')}",
                params={"redirect_uri": REGISTERED},
            )

    assert response.status_code == 200, response.text
    assert response.json()["client_host"] == "agents.example"
    find.assert_awaited_once_with(client_id, "user")


@pytest.mark.asyncio
async def test_a_metadata_document_that_cant_be_used_says_why():
    client_id = "https://agents.example/oauth/client.json"
    find = AsyncMock(side_effect=ClientMetadataError("its client_id isn't the URL"))

    with patch.object(oauth, "find_metadata_document_client", find), pytest.raises(
        HTTPException
    ) as error:
        await oauth.get_oauth_app_info(client_id, redirect_uri=None, user_id="user")

    assert error.value.status_code == 400
    assert "isn't the URL" in error.value.detail


@pytest.mark.asyncio
async def test_approving_a_client_whose_document_cant_be_used_says_why():
    """Approve gets the reason the consent page showed, and no redirect to a
    URI the document no longer vouches for."""
    client_id = "https://agents.example/oauth/client.json"
    find = AsyncMock(side_effect=ClientMetadataError("its client_id isn't the URL"))
    request = oauth.AuthorizeRequest(
        client_id=client_id,
        redirect_uri=REGISTERED,
        scopes=[APIKeyPermission.READ_GRAPH.value],
        state="state-1",
        response_type="code",
        # RFC 7636 appendix B: a valid S256 challenge.
        code_challenge="E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
        code_challenge_method="S256",
    )

    with patch.object(oauth, "find_metadata_document_client", find), pytest.raises(
        HTTPException
    ) as error:
        await oauth.authorize(request=request, user_id="user")

    assert error.value.status_code == 400
    assert error.value.detail == "Invalid OAuth client: its client_id isn't the URL"


def _allow_registration(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", enabled
    )


def _app_info_app(owner_id: str | None, registered: str):
    now = datetime.now(UTC)
    return OAuthApplicationInfo(
        id="app-123",
        name="Test app",
        client_id="client-123",
        redirect_uris=[registered],
        grant_types=["authorization_code"],
        scopes=[APIKeyPermission.READ_GRAPH],
        owner_id=owner_id,
        is_active=True,
        created_at=now,
        updated_at=now,
    )


async def _get_app_info(
    redirect_uri: str | None,
    owner_id: str | None = "owner",
    registered: str = REGISTERED,
    also: str | None = None,
    client_id: str = "client-123",
):
    now = datetime.now(UTC)
    app = OAuthApplicationInfo(
        id="app-123",
        name="Test app",
        client_id=client_id,
        redirect_uris=[registered, *([also] if also else [])],
        grant_types=["authorization_code"],
        scopes=[APIKeyPermission.READ_GRAPH],
        owner_id=owner_id,
        is_active=True,
        created_at=now,
        updated_at=now,
    )
    with patch.object(oauth, "get_oauth_application", AsyncMock(return_value=app)):
        return await oauth.get_oauth_app_info(
            client_id, redirect_uri=redirect_uri, user_id="user"
        )
