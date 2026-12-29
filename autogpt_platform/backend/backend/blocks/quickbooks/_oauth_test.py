"""Intuit OAuth handler against a mocked HTTP layer."""

import base64
import time
from typing import Any
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import jwt
import pytest

from backend.blocks.quickbooks._api import QuickBooksClient, QuickBooksError
from backend.blocks.quickbooks._config import TEST_CREDENTIALS
from backend.blocks.quickbooks._oauth import (
    REVOKE_URL,
    TOKEN_URL,
    QuickBooksOAuthHandler,
)
from backend.integrations.oauth.refresh_failure import describe_refresh_failure
from backend.util import json
from backend.util.request import HTTPClientError, HTTPServerError

REALM = "9341453050298464"
BASIC = "Basic " + base64.b64encode(b"client-id:client-secret").decode()


def _id_token(**claims) -> str:
    # Signed with a throwaway key: the handler reads the claims without the
    # signature, as it may for a token taken straight from the token endpoint.
    return jwt.encode(
        {"iss": "https://oauth.platform.intuit.com/op/v1", "sub": "u1", **claims},
        "test-signing-key-that-is-long-enough",
        algorithm="HS256",
    )


def _tokens(**overrides) -> dict:
    return {
        "token_type": "bearer",
        "access_token": "new-access-token",
        "refresh_token": "new-refresh-token",
        "expires_in": 3600,
        "x_refresh_token_expires_in": 8726400,
        "id_token": _id_token(realmid=REALM),
        **overrides,
    }


def _response(status: int, body: object) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status)
    response.content = json.dumps(body).encode()
    response.json.return_value = body
    return response


def _http(*responses: Mock) -> Mock:
    http = Mock()
    http.post = AsyncMock(side_effect=list(responses))
    http.request = AsyncMock(side_effect=list(responses))
    return http


def _signing_in(tokens: list[Mock], books: list[Mock]) -> tuple[Mock, Any]:
    """Intuit as a sign-in reaches it, on single-attempt transports only: the
    token endpoint by POST and the company's books by request. A retrying
    transport refuses to be used, and the company-name lookup swallows that."""
    http = Mock()
    http.post = AsyncMock(side_effect=tokens)
    http.request = AsyncMock(side_effect=books)
    retrying = Mock()
    retrying.request = AsyncMock(side_effect=AssertionError("the sign-in retried"))
    patcher = patch.object(
        QuickBooksClient,
        "raw_requests",
        side_effect=lambda attempts=3: http if attempts == 1 else retrying,
    )
    return http, patcher


def _handler() -> QuickBooksOAuthHandler:
    return QuickBooksOAuthHandler(
        "client-id",
        "client-secret",
        "https://app.example/auth/integrations/oauth_callback",
    )


def test_login_url_asks_for_accounting_and_the_id_token():
    url = _handler().get_login_url([], "state-123", None)

    parts = urlsplit(url)
    query = parse_qs(parts.query)
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == (
        "https://appcenter.intuit.com/connect/oauth2"
    )
    assert query["scope"] == ["com.intuit.quickbooks.accounting openid"]
    assert query["response_type"] == ["code"]
    assert query["state"] == ["state-123"]
    assert query["redirect_uri"] == [
        "https://app.example/auth/integrations/oauth_callback"
    ]


@pytest.mark.parametrize(
    "use_sandbox, environment, claim",
    [("true", "sandbox", "realmid"), ("false", "production", "realmId")],
)
async def test_code_exchange_stores_the_company_from_the_id_token(
    monkeypatch: pytest.MonkeyPatch, use_sandbox: str, environment: str, claim: str
):
    monkeypatch.setenv("QUICKBOOKS_USE_SANDBOX", use_sandbox)
    http, signing_in = _signing_in(
        [_response(200, _tokens(id_token=_id_token(**{claim: REALM})))],
        [_response(200, {"CompanyInfo": {"Id": "1", "CompanyName": "Craig's Design"}})],
    )
    with signing_in:
        credentials = await _handler().exchange_code_for_tokens("code-1", [], None)

    assert credentials.metadata == {"realm_id": REALM, "environment": environment}
    assert (credentials.username, credentials.title) == (
        f"{environment}:{REALM}",
        "Craig's Design",
    )
    assert credentials.access_token.get_secret_value() == "new-access-token"
    assert credentials.refresh_token_expires_at is not None
    assert credentials.refresh_token_expires_at - int(time.time()) > 8_000_000
    token_call = http.post.await_args
    assert token_call.args == (TOKEN_URL,)
    assert token_call.kwargs["headers"]["Authorization"] == BASIC
    assert token_call.kwargs["allow_redirects"] is False
    assert token_call.kwargs["data"] == {
        "grant_type": "authorization_code",
        "code": "code-1",
        "redirect_uri": "https://app.example/auth/integrations/oauth_callback",
    }
    host = "sandbox-quickbooks" if environment == "sandbox" else "quickbooks"
    assert http.request.await_args.args == (
        "GET",
        f"https://{host}.api.intuit.com/v3/company/{REALM}/companyinfo/{REALM}",
    )


@pytest.mark.parametrize(
    "id_token",
    [None, "not-a-jwt", _id_token(sub="intuit-user")],
    ids=["missing", "malformed", "no-realmid"],
)
async def test_an_exchange_whose_id_token_names_no_company_refuses_to_guess(id_token):
    http = _http(_response(200, _tokens(id_token=id_token)))
    with (
        patch.object(QuickBooksClient, "raw_requests", return_value=http),
        pytest.raises(QuickBooksError, match="which company"),
    ):
        await _handler().exchange_code_for_tokens("code-1", [], None)


async def test_a_company_name_that_cannot_be_read_never_fails_the_sign_in():
    _, signing_in = _signing_in(
        [_response(200, _tokens())], [_response(500, {"error": "boom"})]
    )
    with signing_in:
        credentials = await _handler().exchange_code_for_tokens("code-1", [], None)

    assert credentials.metadata["realm_id"] == REALM
    assert credentials.title is None


async def test_refresh_keeps_the_credential_identity_and_company():
    http = _http(_response(200, _tokens(id_token=None)))
    with patch.object(QuickBooksClient, "raw_requests", return_value=http):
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
        "refresh_token": "mock-quickbooks-refresh-token",
    }


@pytest.mark.parametrize(
    "status, code, final, wording",
    [
        (400, "invalid_grant", True, "Connect QuickBooks again"),
        (401, "invalid_client", False, "QUICKBOOKS_CLIENT_ID"),
    ],
    ids=["dead-grant", "bad-app-keys"],
)
async def test_a_refused_refresh_says_why_and_is_final_only_for_a_dead_grant(
    status: int, code: str, final: bool, wording: str
):
    """creds_manager hands an HTTPClientError from a refresh to the reconnect
    card, and marks the connection for a reconnect only when the refusal is
    final. Intuit's reasons are as its token endpoint answered on 2026-12-19."""
    http = _http(_response(status, {"error": code}))
    with (
        patch.object(QuickBooksClient, "raw_requests", return_value=http),
        pytest.raises(HTTPClientError, match=wording) as caught,
    ):
        await _handler().refresh_tokens(TEST_CREDENTIALS)

    failure = describe_refresh_failure(caught.value, "quickbooks")
    assert (caught.value.status_code, failure.error_code, failure.definitive) == (
        status,
        code,
        final,
    )


@pytest.mark.parametrize("status", [401, 403])
async def test_books_that_refuse_a_new_token_fail_the_sign_in_and_revoke_it(
    status: int,
):
    """A sandbox company called on the production host answers 403 (seen on
    2026-12-19). Every block would fail the same way, so the sign-in says why
    instead of saving a connection that can't work."""
    http, signing_in = _signing_in(
        [_response(200, _tokens()), _response(200, {})],
        [_response(status, {"Fault": {"Error": [{"Message": "Refused"}]}})],
    )
    with (
        signing_in,
        pytest.raises(QuickBooksError, match="QUICKBOOKS_USE_SANDBOX") as caught,
    ):
        await _handler().exchange_code_for_tokens("code-1", [], None)

    assert caught.value.status_code == status
    revoke = http.post.await_args_list[1]
    assert revoke.args == (REVOKE_URL,)
    assert revoke.kwargs["json"] == {"token": "new-refresh-token"}


async def test_revoking_sends_the_refresh_token_with_the_app_credentials():
    http = _http(_response(200, {}))
    with patch.object(QuickBooksClient, "raw_requests", return_value=http):
        assert await _handler().revoke_tokens(TEST_CREDENTIALS) is True

    call = http.post.await_args
    assert call.args == (REVOKE_URL,)
    assert call.kwargs["json"] == {"token": "mock-quickbooks-refresh-token"}
    assert call.kwargs["headers"]["Authorization"] == BASIC
    assert call.kwargs["allow_redirects"] is False


async def test_a_revocation_that_cannot_reach_intuit_does_not_fail_the_delete():
    http = Mock()
    http.post = AsyncMock(side_effect=ConnectionError("offline"))
    with patch.object(QuickBooksClient, "raw_requests", return_value=http):
        assert await _handler().revoke_tokens(TEST_CREDENTIALS) is False


@pytest.mark.parametrize(
    "scope, stored",
    [
        (None, ["com.intuit.quickbooks.accounting", "openid"]),
        ("com.intuit.quickbooks.accounting", ["com.intuit.quickbooks.accounting"]),
    ],
    ids=["reply-says-nothing", "reply-names-a-narrower-grant"],
)
async def test_the_stored_scopes_are_the_ones_intuit_granted(
    scope: str | None, stored: list[str]
):
    tokens = _tokens() if scope is None else _tokens(scope=scope)
    _, signing_in = _signing_in(
        [_response(200, tokens)],
        [_response(200, {"CompanyInfo": {"CompanyName": "Craig's"}})],
    )
    with signing_in:
        credentials = await _handler().exchange_code_for_tokens("code-1", [], None)
    # From the full grant, so the refresh's own reading of the reply shows.
    refresh_http = _http(_response(200, tokens))
    with patch.object(QuickBooksClient, "raw_requests", return_value=refresh_http):
        refreshed = await _handler().refresh_tokens(TEST_CREDENTIALS)

    assert credentials.scopes == stored
    assert refreshed.scopes == stored


@pytest.mark.parametrize(
    "status, body, error",
    [
        (
            200,
            {"access_token": "leaked-access-token", "token_type": "bearer"},
            HTTPServerError,
        ),
        (503, {"detail": "leaked-access-token"}, HTTPServerError),
        (400, {"error": "leaked-access-token is not a code"}, QuickBooksError),
    ],
    ids=["malformed-success", "outage", "odd-error-field"],
)
async def test_a_token_reply_never_reaches_the_error_text(
    status: int, body: dict, error: type[HTTPServerError | QuickBooksError]
):
    """The sign-in route logs the exchange's error text and shows it to the
    user. A failure on Intuit's side is a server error, not the user's."""
    http = _http(_response(status, body))
    with (
        patch.object(QuickBooksClient, "raw_requests", return_value=http),
        pytest.raises(error) as caught,
    ):
        await _handler().refresh_tokens(TEST_CREDENTIALS)

    # Not even the start: pydantic shows a cut-short input ('leaked-...).
    chain = [caught.value, caught.value.__cause__, caught.value.__context__]
    assert not any("leaked" in str(e) for e in chain if e)
    # An error reply rides on `body` for its code; a reply with tokens never does.
    assert caught.value.body == (None if status < 300 else json.dumps(body).encode())


async def test_a_refusal_hands_the_platform_its_oauth_code_on_the_body():
    """The message names only a code; the platform finds the codes it knows by
    name there, and any other, like this one, on `body`."""
    reply = _response(400, {"error": "temporarily_unavailable"})
    with (
        patch.object(QuickBooksClient, "raw_requests", return_value=_http(reply)),
        pytest.raises(QuickBooksError) as caught,
    ):
        await _handler().refresh_tokens(TEST_CREDENTIALS)

    failure = describe_refresh_failure(caught.value, "quickbooks")
    assert (caught.value.body, failure.error_code, failure.definitive) == (
        reply.content,
        "temporarily_unavailable",
        False,
    )
