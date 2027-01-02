"""Xero OAuth handler against a mocked HTTP layer."""

import base64
import time
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import jwt
import pytest

from backend.blocks.xero._api import CONNECTIONS_URL, XeroClient, XeroError
from backend.blocks.xero._config import TEST_CREDENTIALS
from backend.blocks.xero._oauth import (
    REFRESH_TOKEN_LIFETIME_SECONDS,
    SCOPES,
    TOKEN_URL,
    XeroOAuthHandler,
)
from backend.integrations.oauth.base import SignInAdvice
from backend.integrations.oauth.refresh_failure import describe_refresh_failure
from backend.util import json
from backend.util.request import HTTPClientError, HTTPServerError

AUTH_EVENT = "d0ddcf81-f942-4f4d-b3c7-f98045204db4"
TENANT = "e0da6937-de07-4a14-adee-37abfac298ce"
CONNECTION = "32587c85-a9b3-4306-ac30-b416e8f2c841"
BASIC = "Basic " + base64.b64encode(b"client-id:client-secret").decode()


def _access_token(**claims) -> str:
    # Signed with a throwaway key: the handler reads the claims without the
    # signature, as it may for a token taken straight from the token endpoint.
    return jwt.encode(
        {"iss": "https://identity.xero.com", "sub": "u1", **claims},
        "test-signing-key-that-is-long-enough",
        algorithm="HS256",
    )


def _tokens(**overrides) -> dict:
    return {
        "token_type": "Bearer",
        "access_token": _access_token(authentication_event_id=AUTH_EVENT),
        "refresh_token": "new-refresh-token",
        "expires_in": 1800,
        "scope": " ".join(SCOPES),
        **overrides,
    }


def _connection(tenant=TENANT, connection=CONNECTION, **overrides) -> dict:
    return {
        "id": connection,
        "authEventId": AUTH_EVENT,
        "tenantId": tenant,
        "tenantType": "ORGANISATION",
        "tenantName": "Maple Florist",
        "createdDateUtc": "2026-11-09T23:40:30.1833130",
        "updatedDateUtc": "2026-11-09T23:40:30.1833130",
        **overrides,
    }


def _response(status: int, body: object = None) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status, headers={})
    response.content = b"" if body is None else json.dumps(body).encode()
    response.json.return_value = body
    return response


def _xero(posts: list[Mock], requests: list[Mock] = ()) -> Mock:
    """Xero as the handler reaches it: the token endpoint by POST, the
    connections endpoint by request."""
    http = Mock()
    http.post = AsyncMock(side_effect=posts)
    http.request = AsyncMock(side_effect=list(requests))
    return http


def _handler() -> XeroOAuthHandler:
    return XeroOAuthHandler(
        "client-id",
        "client-secret",
        "https://app.example/auth/integrations/oauth_callback",
    )


def test_login_url_asks_for_offline_access_and_the_granular_scopes():
    url = _handler().get_login_url([], "state-123", None)

    parts = urlsplit(url)
    query = parse_qs(parts.query)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == (
        "https://login.xero.com/identity/connect/authorize"
    )
    assert query["scope"] == [
        "offline_access accounting.invoices accounting.payments.read "
        "accounting.contacts.read accounting.settings.read"
    ]
    assert query["response_type"] == ["code"]
    assert query["state"] == ["state-123"]
    assert query["redirect_uri"] == [
        "https://app.example/auth/integrations/oauth_callback"
    ]


def test_a_narrower_request_still_asks_for_a_refresh_token():
    url = _handler().get_login_url(["accounting.invoices"], "s", None)

    assert parse_qs(urlsplit(url).query)["scope"] == [
        "accounting.invoices offline_access"
    ]


async def test_code_exchange_stores_the_organisation_this_sign_in_connected():
    http = _xero(
        [_response(200, _tokens())],
        [_response(200, [_connection()])],
    )
    before = int(time.time())
    with patch.object(XeroClient, "raw_requests", return_value=http):
        credentials = await _handler().exchange_code_for_tokens("code-1", [], None)
    after = int(time.time())

    assert credentials.metadata == {
        "tenant_id": TENANT,
        "connection_id": CONNECTION,
        "tenant_name": "Maple Florist",
    }
    assert (credentials.username, credentials.title) == (TENANT, "Maple Florist")
    assert credentials.refresh_token is not None
    assert credentials.refresh_token.get_secret_value() == "new-refresh-token"
    assert credentials.access_token_expires_at is not None
    assert before + 1800 <= credentials.access_token_expires_at <= after + 1800
    assert credentials.refresh_token_expires_at is not None
    assert (
        before + REFRESH_TOKEN_LIFETIME_SECONDS
        <= credentials.refresh_token_expires_at
        <= after + REFRESH_TOKEN_LIFETIME_SECONDS
    )
    token_call = http.post.await_args
    assert token_call.args == (TOKEN_URL,)
    assert token_call.kwargs["headers"]["Authorization"] == BASIC
    assert token_call.kwargs["allow_redirects"] is False
    assert token_call.kwargs["data"] == {
        "grant_type": "authorization_code",
        "code": "code-1",
        "redirect_uri": "https://app.example/auth/integrations/oauth_callback",
    }
    connections_call = http.request.await_args
    assert connections_call.args == ("GET", CONNECTIONS_URL)
    assert connections_call.kwargs["params"] == {"authEventId": AUTH_EVENT}
    assert "xero-tenant-id" not in connections_call.kwargs["headers"]


async def test_a_sign_in_that_connected_nothing_new_takes_the_users_only_organisation():
    http = _xero(
        [_response(200, _tokens())],
        [_response(200, []), _response(200, [_connection(authEventId="older")])],
    )
    with patch.object(XeroClient, "raw_requests", return_value=http):
        credentials = await _handler().exchange_code_for_tokens("code-1", [], None)

    assert credentials.metadata["tenant_id"] == TENANT
    unfiltered = http.request.await_args_list[1]
    assert unfiltered.kwargs["params"] is None


async def test_a_practice_manager_account_is_no_organisation():
    practice = _connection(
        tenant="c3d5e782-2153-4cda-bdb4-cec791ceb90d",
        connection="74305bf3-12e0-45e2-8dc8-e3ec73e3b1f9",
        tenantType="PRACTICEMANAGER",
        tenantName=None,
    )
    http = _xero(
        [_response(200, _tokens())], [_response(200, [practice, _connection()])]
    )
    with patch.object(XeroClient, "raw_requests", return_value=http):
        credentials = await _handler().exchange_code_for_tokens("code-1", [], None)

    assert credentials.metadata["tenant_id"] == TENANT


@pytest.mark.parametrize(
    "connections, wording",
    [
        (
            [
                _connection(),
                _connection(
                    tenant="70784a63-d24b-46a9-a4db-0e70a274b056",
                    connection="e1eede29-f875-4a5d-8470-17f6a29a88b1",
                ),
            ],
            "several organisations",
        ),
        ([], "which organisation"),
    ],
    ids=["several", "none"],
)
async def test_an_exchange_that_names_no_one_organisation_refuses_to_guess(
    connections: list, wording: str
):
    # Both lookups (this sign-in's, then all) answer the same.
    http = _xero(
        [_response(200, _tokens())],
        [_response(200, connections), _response(200, connections)],
    )
    with (
        patch.object(XeroClient, "raw_requests", return_value=http),
        pytest.raises(SignInAdvice, match=wording),
    ):
        await _handler().exchange_code_for_tokens("code-1", [], None)


async def test_a_reconnect_xero_did_not_tie_to_one_of_several_organisations_says_how_to_fix_it():
    """A sign-in that only confirmed existing connections carries none of its
    own; with several organisations connected, nothing says which it was for."""
    connected = [
        _connection(authEventId="older"),
        _connection(
            tenant="70784a63-d24b-46a9-a4db-0e70a274b056",
            connection="e1eede29-f875-4a5d-8470-17f6a29a88b1",
            authEventId="older",
        ),
    ]
    http = _xero(
        [_response(200, _tokens())],
        [_response(200, []), _response(200, connected)],
    )
    with (
        patch.object(XeroClient, "raw_requests", return_value=http),
        pytest.raises(SignInAdvice, match="disconnect this app from that organisation"),
    ):
        await _handler().exchange_code_for_tokens("code-1", [], None)


async def test_an_access_token_that_is_no_jwt_lists_every_connection():
    http = _xero(
        [_response(200, _tokens(access_token="opaque-token"))],
        [_response(200, [_connection()])],
    )
    with patch.object(XeroClient, "raw_requests", return_value=http):
        credentials = await _handler().exchange_code_for_tokens("code-1", [], None)

    assert credentials.metadata["tenant_id"] == TENANT
    assert http.request.await_args.kwargs["params"] is None


async def test_a_connections_lookup_that_fails_says_so_without_the_token():
    http = _xero(
        [_response(200, _tokens(access_token="leaked-access-token"))],
        [ConnectionError("leaked-access-token unreachable")],
    )
    with (
        patch.object(XeroClient, "raw_requests", return_value=http),
        pytest.raises(HTTPServerError, match="which organisation") as caught,
    ):
        await _handler().exchange_code_for_tokens("code-1", [], None)

    assert "leaked" not in str(caught.value)
    assert caught.value.__cause__ is None


async def test_refresh_keeps_the_credential_identity_and_organisation():
    http = _xero([_response(200, _tokens())])
    with patch.object(XeroClient, "raw_requests", return_value=http):
        refreshed = await _handler().refresh_tokens(TEST_CREDENTIALS)

    assert (refreshed.id, refreshed.title, refreshed.username) == (
        TEST_CREDENTIALS.id,
        TEST_CREDENTIALS.title,
        TEST_CREDENTIALS.username,
    )
    assert refreshed.metadata == TEST_CREDENTIALS.metadata
    assert refreshed.refresh_token is not None
    assert refreshed.refresh_token.get_secret_value() == "new-refresh-token"
    assert http.post.await_args.kwargs["data"] == {
        "grant_type": "refresh_token",
        "refresh_token": "mock-xero-refresh-token",
    }
    # A refresh rotates the token, so it never lists connections again.
    http.request.assert_not_awaited()


def test_a_refresh_runs_under_the_credential_lock():
    assert XeroOAuthHandler.ROTATES_REFRESH_TOKEN is True


@pytest.mark.parametrize(
    "status, code, final, wording",
    [
        (400, "invalid_grant", True, "Connect Xero again"),
        (400, "invalid_client", False, "XERO_CLIENT_ID"),
    ],
    ids=["dead-grant", "bad-app-keys"],
)
async def test_a_refused_refresh_says_why_and_is_final_only_for_a_dead_grant(
    status: int, code: str, final: bool, wording: str
):
    http = _xero([_response(status, {"error": code})])
    with (
        patch.object(XeroClient, "raw_requests", return_value=http),
        pytest.raises(HTTPClientError, match=wording) as caught,
    ):
        await _handler().refresh_tokens(TEST_CREDENTIALS)

    failure = describe_refresh_failure(caught.value, "xero")
    assert (caught.value.status_code, failure.error_code, failure.definitive) == (
        status,
        code,
        final,
    )


async def test_deleting_a_connection_disconnects_only_its_organisation():
    """Xero's token revocation would disconnect every organisation the Xero
    user connected, which other connections here may still use."""
    http = _xero([], [_response(204)])
    with patch.object(XeroClient, "raw_requests", return_value=http):
        assert await _handler().revoke_tokens(TEST_CREDENTIALS) is True

    http.post.assert_not_awaited()
    call = http.request.await_args
    assert call.args == ("DELETE", f"{CONNECTIONS_URL}/{CONNECTION}")
    assert call.kwargs["headers"] == {"Authorization": "Bearer mock-xero-access-token"}


async def test_an_expired_connection_is_refreshed_before_it_is_disconnected():
    expired = TEST_CREDENTIALS.model_copy(
        update={"access_token_expires_at": int(time.time()) - 60}
    )
    http = _xero(
        [_response(200, _tokens(access_token="fresh-access-token"))],
        [_response(204)],
    )
    with patch.object(XeroClient, "raw_requests", return_value=http):
        assert await _handler().revoke_tokens(expired) is True

    assert http.request.await_args.kwargs["headers"] == {
        "Authorization": "Bearer fresh-access-token"
    }


@pytest.mark.parametrize(
    "failure",
    [ConnectionError("offline"), _response(500, {"error": "boom"})],
    ids=["unreachable", "refused"],
)
async def test_a_disconnection_that_fails_does_not_fail_the_delete(failure):
    http = _xero([], [failure])
    with patch.object(XeroClient, "raw_requests", return_value=http):
        assert await _handler().revoke_tokens(TEST_CREDENTIALS) is False


async def test_a_connection_without_its_id_has_nothing_to_disconnect():
    no_connection = TEST_CREDENTIALS.model_copy(
        update={"metadata": {"tenant_id": TENANT}}
    )
    http = _xero([], [])
    with patch.object(XeroClient, "raw_requests", return_value=http):
        assert await _handler().revoke_tokens(no_connection) is False

    http.request.assert_not_awaited()


@pytest.mark.parametrize(
    "scope, stored",
    [
        (None, SCOPES),
        (
            "offline_access accounting.invoices",
            ["offline_access", "accounting.invoices"],
        ),
    ],
    ids=["reply-says-nothing", "reply-names-a-narrower-grant"],
)
async def test_the_stored_scopes_are_the_ones_xero_granted(
    scope: str | None, stored: list[str]
):
    tokens = _tokens(scope=scope)
    http = _xero([_response(200, tokens)], [_response(200, [_connection()])])
    with patch.object(XeroClient, "raw_requests", return_value=http):
        credentials = await _handler().exchange_code_for_tokens("code-1", [], None)
    refresh_http = _xero([_response(200, tokens)])
    with patch.object(XeroClient, "raw_requests", return_value=refresh_http):
        refreshed = await _handler().refresh_tokens(TEST_CREDENTIALS)

    assert credentials.scopes == stored
    assert refreshed.scopes == stored


@pytest.mark.parametrize(
    "status, body, error",
    [
        (
            200,
            {"access_token": "leaked-access-token", "token_type": "Bearer"},
            HTTPServerError,
        ),
        (503, {"detail": "leaked-access-token"}, HTTPServerError),
        (400, {"error": "leaked-access-token is not a code"}, XeroError),
    ],
    ids=["malformed-success", "outage", "odd-error-field"],
)
async def test_a_token_reply_never_reaches_the_error_text(
    status: int, body: dict, error: type[HTTPServerError | XeroError]
):
    """The sign-in route logs the exchange's error text and shows it to the
    user. A failure on Xero's side is a server error, not the user's."""
    http = _xero([_response(status, body)])
    with (
        patch.object(XeroClient, "raw_requests", return_value=http),
        pytest.raises(error) as caught,
    ):
        await _handler().refresh_tokens(TEST_CREDENTIALS)

    chain = [caught.value, caught.value.__cause__, caught.value.__context__]
    assert not any("leaked" in str(e) for e in chain if e)
    assert caught.value.body == (None if status < 300 else json.dumps(body).encode())
