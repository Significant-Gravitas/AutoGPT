from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from prisma.enums import APIKeyPermission

from backend.api.features import oauth, oauth_client_policy, oauth_registration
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


def _allow_registration(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", enabled
    )


async def _get_app_info(
    redirect_uri: str | None,
    owner_id: str | None = "owner",
    registered: str = REGISTERED,
    also: str | None = None,
):
    now = datetime.now(UTC)
    app = OAuthApplicationInfo(
        id="app-123",
        name="Test app",
        client_id="client-123",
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
            "client-123", redirect_uri=redirect_uri, user_id="user"
        )
