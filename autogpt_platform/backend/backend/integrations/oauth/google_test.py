"""Regression tests for GoogleOAuthHandler.

Pins the fix for SECRT-2267 / AUTOGPT-SERVER-6HB: calling revoke_tokens
with our platform OAuth2Credentials must not crash with
``AttributeError: 'OAuth2Credentials' object has no attribute
'before_request'``. The old code handed our Pydantic model to
google-auth's AuthorizedSession, which expected a google-auth
Credentials and then called .before_request() on it.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import AsyncMock, MagicMock
from urllib.parse import parse_qs, urlparse

import pytest
from pydantic import SecretStr
from pytest_mock import MockerFixture

from backend.data.model import OAuth2Credentials
from backend.integrations.oauth.google import GoogleOAuthHandler
from backend.integrations.providers import ProviderName


def _handler() -> GoogleOAuthHandler:
    return GoogleOAuthHandler(
        client_id="test-client-id",
        client_secret="test-client-secret",
        redirect_uri="https://example.com/callback",
    )


def _creds() -> OAuth2Credentials:
    return OAuth2Credentials(
        provider=ProviderName.GOOGLE,
        title=None,
        username="user@example.com",
        access_token=SecretStr("access-token-value"),
        refresh_token=SecretStr("refresh-token-value"),
        access_token_expires_at=None,
        refresh_token_expires_at=None,
        scopes=["https://www.googleapis.com/auth/userinfo.email"],
    )


def test_login_url_prompts_for_account_selection_and_consent():
    """Google skips the account chooser when prompt is only 'consent',
    preventing users from switching Google accounts during OAuth connect."""
    url = _handler().get_login_url(
        ["https://www.googleapis.com/auth/gmail.readonly"],
        "state-token",
        code_challenge=None,
    )
    query = parse_qs(urlparse(url).query)

    assert query["prompt"] == ["select_account consent"]
    assert query["access_type"] == ["offline"]


@pytest.mark.asyncio
async def test_refresh_keeps_the_event_loop_responsive(mocker: MockerFixture):
    heartbeat = Event()
    progressed = []
    google_creds = MagicMock(
        token="new-access",
        refresh_token="refresh-token-value",
        expiry=datetime(2030, 1, 1, tzinfo=timezone.utc),
        scopes=_creds().scopes,
    )

    def refresh(_request):
        progressed.append(heartbeat.wait(timeout=1))

    google_creds.refresh.side_effect = refresh
    mocker.patch(
        "backend.integrations.oauth.google.Credentials", return_value=google_creds
    )
    asyncio.get_running_loop().call_soon(heartbeat.set)
    credentials = _creds()

    result = await _handler().refresh_tokens(credentials)

    assert progressed == [True]
    assert result.id == credentials.id
    assert result.access_token.get_secret_value() == "new-access"
    assert result.refresh_token == credentials.refresh_token
    assert result.access_token_expires_at == 1_893_456_000


@pytest.mark.asyncio
async def test_revoke_tokens_does_not_call_before_request(mocker: MockerFixture):
    """revoke_tokens must not pass our Pydantic credentials into
    google-auth's AuthorizedSession path. It should POST the token via
    the platform's async Requests helper instead."""
    mock_response = MagicMock()
    mock_response.ok = True
    mock_post = AsyncMock(return_value=mock_response)
    mocker.patch(
        "backend.integrations.oauth.google.Requests",
        return_value=MagicMock(post=mock_post),
    )

    result = await _handler().revoke_tokens(_creds())

    assert result is True
    mock_post.assert_awaited_once()
    args, kwargs = mock_post.call_args
    # URL is positional or first kwarg
    url = args[0] if args else kwargs.get("url")
    assert url == "https://oauth2.googleapis.com/revoke"
    assert kwargs["data"] == {"token": "refresh-token-value"}
    assert kwargs["headers"]["Content-Type"] == "application/x-www-form-urlencoded"


@pytest.mark.asyncio
async def test_revoke_tokens_revokes_the_grant_when_the_access_token_expired(
    mocker: MockerFixture,
):
    """Google access tokens live an hour and are only refreshed on use, so
    the stored one has usually expired. Google answers 400 invalid_token
    for it and leaves the grant live; the refresh token revokes the whole
    grant."""
    mock_response = MagicMock()
    mock_response.ok = True
    mock_post = AsyncMock(return_value=mock_response)
    mocker.patch(
        "backend.integrations.oauth.google.Requests",
        return_value=MagicMock(post=mock_post),
    )
    creds = _creds()
    expired = datetime.now(timezone.utc) - timedelta(days=3)
    creds.access_token_expires_at = int(expired.timestamp())

    result = await _handler().revoke_tokens(creds)

    assert result is True
    mock_post.assert_awaited_once()
    posted = mock_post.call_args.kwargs["data"]
    assert posted == {"token": "refresh-token-value"}
    assert "access-token-value" not in str(mock_post.call_args)


@pytest.mark.asyncio
async def test_revoke_tokens_falls_back_to_the_access_token_without_a_refresh_token(
    mocker: MockerFixture,
):
    mock_response = MagicMock()
    mock_response.ok = True
    mock_post = AsyncMock(return_value=mock_response)
    mocker.patch(
        "backend.integrations.oauth.google.Requests",
        return_value=MagicMock(post=mock_post),
    )
    creds = _creds()
    creds.refresh_token = None

    result = await _handler().revoke_tokens(creds)

    assert result is True
    assert mock_post.call_args.kwargs["data"] == {"token": "access-token-value"}


@pytest.mark.asyncio
async def test_revoke_tokens_returns_false_when_there_is_no_token(
    mocker: MockerFixture,
):
    """If the stored credential somehow lacks both tokens, don't crash —
    return False so the caller can surface a clean deletion outcome."""
    mock_post = AsyncMock()
    mocker.patch(
        "backend.integrations.oauth.google.Requests",
        return_value=MagicMock(post=mock_post),
    )

    creds = _creds()
    # Simulate a credential row that lost its tokens
    object.__setattr__(creds, "access_token", None)
    creds.refresh_token = None

    result = await _handler().revoke_tokens(creds)

    assert result is False
    mock_post.assert_not_awaited()


@pytest.mark.asyncio
async def test_revoke_tokens_propagates_http_failure(mocker: MockerFixture):
    """A non-2xx response from Google's revoke endpoint should surface
    as False, not True. Deletion callers use this signal to decide
    whether revocation was actually confirmed upstream."""
    mock_response = MagicMock()
    mock_response.ok = False
    mock_post = AsyncMock(return_value=mock_response)
    mocker.patch(
        "backend.integrations.oauth.google.Requests",
        return_value=MagicMock(post=mock_post),
    )

    result = await _handler().revoke_tokens(_creds())

    assert result is False


@pytest.mark.asyncio
async def test_revoke_tokens_uses_bounded_retries(mocker: MockerFixture):
    """Cursor Medium (thread PRRT_kwDOJKSTjM58rtx1): a transient 429 or 5xx
    from Google's revoke endpoint must not hold up the credential deletion
    API call, so revoke names its own finite ``retry_max_attempts`` rather
    than relying on ``Requests``' default."""
    mock_response = MagicMock()
    mock_response.ok = True
    mock_post = AsyncMock(return_value=mock_response)
    mock_requests_cls = mocker.patch(
        "backend.integrations.oauth.google.Requests",
        return_value=MagicMock(post=mock_post),
    )

    await _handler().revoke_tokens(_creds())

    assert mock_requests_cls.call_count == 1
    _, kwargs = mock_requests_cls.call_args
    retry_max_attempts = kwargs.get("retry_max_attempts")
    assert retry_max_attempts is not None, (
        "Requests was constructed without retry_max_attempts — retries are "
        "unbounded, and a transient 429/5xx from Google would hang revoke."
    )
    assert retry_max_attempts >= 1
