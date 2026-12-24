"""Zendesk's OAuth handler against a recorded HTTP layer (no real calls)."""

import time
from typing import Any
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from backend.blocks.zendesk import _oauth
from backend.blocks.zendesk._oauth import (
    ZENDESK_SCOPES,
    ZendeskOAuthHandler,
    ZendeskTokenError,
)
from backend.integrations.oauth.refresh_failure import describe_refresh_failure
from backend.sdk import OAuth2Credentials, SecretStr
from backend.util.request import HTTPClientError

REDIRECT = "https://platform.example/auth/integrations/oauth_callback"
TOKENS = {
    "access_token": "access-2",
    "refresh_token": "refresh-2",
    "token_type": "bearer",
    "scope": "read tickets:write",
    "expires_in": 1800,
    "refresh_token_expires_in": 2592000,
}
ME = {"user": {"id": 42, "name": "Jo Agent", "email": "jo@acme.example"}}


class _Wire:
    """Stands in for ``Requests``: records each call and answers in order."""

    def __init__(self, *answers: Any) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        self._answers = list(answers)

    def __call__(self, *args: Any, **kwargs: Any) -> "_Wire":
        return self  # Requests(...) gives back the same recorder

    async def _send(self, method: str, url: str, kwargs: dict) -> Mock:
        self.calls.append((method, url, kwargs))
        answer = self._answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, Mock):  # a whole response, status and all
            return answer
        return Mock(status=200, ok=True, json=Mock(return_value=answer))

    async def post(self, url: str, **kwargs: Any) -> Mock:
        return await self._send("POST", url, kwargs)

    async def get(self, url: str, **kwargs: Any) -> Mock:
        return await self._send("GET", url, kwargs)

    async def delete(self, url: str, **kwargs: Any) -> Mock:
        return await self._send("DELETE", url, kwargs)


def _wire(monkeypatch: pytest.MonkeyPatch, *answers: Any) -> _Wire:
    wire = _Wire(*answers)
    monkeypatch.setattr(_oauth, "Requests", wire)
    return wire


def _handler() -> ZendeskOAuthHandler:
    return ZendeskOAuthHandler("client-1", "secret-1", REDIRECT)


def _connection(**changes: Any) -> OAuth2Credentials:
    return OAuth2Credentials(
        id="cred-1",
        provider="zendesk",
        title="Support",
        username="jo@acme.example (acme.zendesk.com)",
        access_token=SecretStr("access-1"),
        refresh_token=SecretStr("refresh-1"),
        access_token_expires_at=int(time.time()) + 1200,
        scopes=ZENDESK_SCOPES,
        metadata={"server": "acme.zendesk.com", "other": "kept"},
    ).model_copy(update=changes)


def test_the_login_url_is_the_accounts_own_sign_in_page():
    url = _handler().for_server("Acme").get_login_url([], "state-1", "challenge-1")

    parts = urlsplit(url)
    assert (parts.scheme, parts.netloc, parts.path) == (
        "https",
        "acme.zendesk.com",
        "/oauth/authorizations/new",
    )
    assert parse_qs(parts.query) == {
        "response_type": ["code"],
        "client_id": ["client-1"],
        "redirect_uri": [REDIRECT],
        "scope": ["read tickets:write"],
        "state": ["state-1"],
        "code_challenge": ["challenge-1"],
        "code_challenge_method": ["S256"],
    }


def test_a_handler_bound_to_no_account_builds_no_login_url():
    with pytest.raises(ValueError, match="needs the account's server"):
        _handler().get_login_url([], "state-1", None)


async def test_the_exchange_runs_on_the_bound_account_and_names_it(monkeypatch):
    wire = _wire(monkeypatch, TOKENS, ME)

    credentials = (
        await _handler()
        .for_server("acme")
        .exchange_code_for_tokens("code-1", ZENDESK_SCOPES, "verifier-1")
    )

    (post, post_url, post_kwargs), (get, get_url, get_kwargs) = wire.calls
    assert (post, post_url) == ("POST", "https://acme.zendesk.com/oauth/tokens")
    assert post_kwargs["json"] == {
        "grant_type": "authorization_code",
        "code": "code-1",
        "redirect_uri": REDIRECT,
        "scope": "read tickets:write",
        "code_verifier": "verifier-1",
        "client_id": "client-1",
        "client_secret": "secret-1",
    }
    assert (get, get_url) == ("GET", "https://acme.zendesk.com/api/v2/users/me.json")
    assert get_kwargs["headers"]["Authorization"] == "Bearer access-2"
    # Each carries a secret, which a 307 or 308 would send to another origin.
    assert post_kwargs["allow_redirects"] is False
    assert get_kwargs["allow_redirects"] is False

    assert credentials.access_token.get_secret_value() == "access-2"
    assert credentials.refresh_token
    assert credentials.refresh_token.get_secret_value() == "refresh-2"
    assert credentials.scopes == ["read", "tickets:write"]
    assert credentials.username == "jo@acme.example (acme.zendesk.com)"
    assert credentials.metadata == {"server": "acme.zendesk.com"}
    assert credentials.access_token_expires_at
    assert 0 < credentials.access_token_expires_at - time.time() <= 1800


async def test_a_refresh_rotates_both_tokens_and_keeps_the_connection(monkeypatch):
    wire = _wire(monkeypatch, TOKENS)

    fresh = await _handler().refresh_tokens(_connection())

    ((method, url, kwargs),) = wire.calls
    assert (method, url) == ("POST", "https://acme.zendesk.com/oauth/tokens")
    assert kwargs["allow_redirects"] is False
    assert kwargs["json"] == {
        "grant_type": "refresh_token",
        "refresh_token": "refresh-1",
        "client_id": "client-1",
        "client_secret": "secret-1",
    }
    assert fresh.refresh_token
    assert fresh.refresh_token.get_secret_value() == "refresh-2"
    assert fresh.access_token.get_secret_value() == "access-2"
    assert (fresh.id, fresh.title, fresh.username) == (
        "cred-1",
        "Support",
        "jo@acme.example (acme.zendesk.com)",
    )
    assert fresh.metadata == {"server": "acme.zendesk.com", "other": "kept"}
    assert ZendeskOAuthHandler.ROTATES_REFRESH_TOKEN


@pytest.mark.parametrize(
    "metadata", [{}, {"server": "evil.com"}], ids=["no-server", "another-domain"]
)
async def test_a_refresh_with_no_zendesk_account_sends_nothing(monkeypatch, metadata):
    wire = _wire(monkeypatch)

    with pytest.raises(ValueError, match="Zendesk"):
        await _handler().refresh_tokens(_connection(metadata=metadata))
    assert wire.calls == []


async def test_a_refused_refresh_token_is_final_and_quotes_nothing(monkeypatch):
    """Zendesk answers a dead refresh token with invalid_grant, which the
    platform reads as final and marks the connection for reconnecting. The
    error names the status and code only: the callback route returns an
    exchange error's message to the browser."""
    refusal = HTTPClientError(
        "400 Bad Request: refresh-1 secret-1",
        400,
        b'{"error":"invalid_grant","error_description":"refresh-1 was revoked"}',
    )
    _wire(monkeypatch, refusal)

    with pytest.raises(ZendeskTokenError) as caught:
        await _handler().refresh_tokens(_connection())
    assert str(caught.value) == "Zendesk refused the token refresh (400, invalid_grant)"
    assert caught.value.__suppress_context__
    assert describe_refresh_failure(caught.value, "zendesk").definitive


@pytest.mark.parametrize(
    "answer",
    [{"refresh_token": "refresh-9", "scope": "read"}, ["access-9"], "access-9"],
    ids=["no-access-token", "a-list", "not-json-object"],
)
async def test_a_malformed_token_answer_quotes_none_of_it(monkeypatch, answer):
    _wire(monkeypatch, answer)

    with pytest.raises(ZendeskTokenError) as caught:
        await _handler().for_server("acme").exchange_code_for_tokens(
            "code-1", ZENDESK_SCOPES, None
        )
    assert "9" not in str(caught.value)
    assert "could not be read" in str(caught.value)


async def test_a_user_without_an_email_is_named_by_id_and_account(monkeypatch):
    _wire(monkeypatch, TOKENS, {"user": {"id": 42, "name": "Jo Agent"}})

    credentials = (
        await _handler()
        .for_server("acme")
        .exchange_code_for_tokens("code-1", ZENDESK_SCOPES, None)
    )

    # Never a display name, which two people can share.
    assert credentials.username == "user 42 (acme.zendesk.com)"


async def test_the_granted_scopes_are_stored_not_the_requested(monkeypatch):
    _wire(monkeypatch, {**TOKENS, "scope": "read"}, ME)

    credentials = (
        await _handler()
        .for_server("acme")
        .exchange_code_for_tokens("code-1", ZENDESK_SCOPES, None)
    )

    assert credentials.scopes == ["read"]


async def test_revoking_a_live_token_deletes_it(monkeypatch):
    wire = _wire(monkeypatch, None)

    assert await _handler().revoke_tokens(_connection())

    ((method, url, kwargs),) = wire.calls
    assert (method, url) == (
        "DELETE",
        "https://acme.zendesk.com/api/v2/oauth/tokens/current.json",
    )
    assert kwargs["headers"]["Authorization"] == "Bearer access-1"
    assert kwargs["allow_redirects"] is False


async def test_a_refused_revoke_quotes_nothing(monkeypatch):
    _wire(monkeypatch, HTTPClientError("401: access-1", 401, b"access-1"))

    with pytest.raises(
        ZendeskTokenError, match=r"^Zendesk refused the token revocation \(401\)$"
    ):
        await _handler().revoke_tokens(_connection())


async def test_a_revoke_answered_with_a_redirect_is_not_reported_done(monkeypatch):
    """Redirects are not followed, so a 302 revoked nothing."""
    _wire(monkeypatch, Mock(status=302, ok=False))

    with pytest.raises(
        ZendeskTokenError, match=r"^Zendesk did not revoke the token \(302\)$"
    ):
        await _handler().revoke_tokens(_connection())


async def test_revoking_an_expired_token_refreshes_it_first(monkeypatch):
    """An expired access token can't revoke itself, and its refresh token
    would otherwise stay valid for 30 days."""
    wire = _wire(monkeypatch, TOKENS, None)

    assert await _handler().revoke_tokens(
        _connection(access_token_expires_at=int(time.time()) - 60)
    )

    assert [(m, u) for m, u, _ in wire.calls] == [
        ("POST", "https://acme.zendesk.com/oauth/tokens"),
        ("DELETE", "https://acme.zendesk.com/api/v2/oauth/tokens/current.json"),
    ]
    assert wire.calls[1][2]["headers"]["Authorization"] == "Bearer access-2"
