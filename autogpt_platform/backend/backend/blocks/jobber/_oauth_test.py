"""Jobber OAuth handler against a mocked HTTP layer."""

import logging
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest

from backend.blocks.jobber._api import GRAPHQL_URL
from backend.blocks.jobber._oauth import TOKEN_URL, JobberOAuthHandler
from backend.integrations.oauth.refresh_failure import (
    OAuthTokenRequestError,
    describe_refresh_failure,
)
from backend.sdk import OAuth2Credentials, SecretStr
from backend.util import json
from backend.util.request import HTTPServerError

CALLBACK = "https://platform.example/auth/integrations/oauth_callback"
TOKENS = {
    "access_token": "new-access",
    "refresh_token": "new-refresh",
    "token_type": "Bearer",
    "expires_in": 3600,
}
ACCOUNT = {"data": {"account": {"id": "acct-1", "name": "Green Gardens"}}}


def reply(body: object, status: int = 200) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status)
    response.content = json.dumps(body).encode()
    return response


@pytest.fixture
def post():
    """One POST mock behind both modules' `Requests`: the token endpoint and
    the GraphQL API, in the order the handler calls them."""
    post = AsyncMock()
    requests = Mock(return_value=Mock(post=post))
    with (
        patch("backend.blocks.jobber._oauth.Requests", requests),
        patch("backend.blocks.jobber._api.Requests", requests),
        patch("backend.blocks.jobber._oauth.time", return_value=1000),
    ):
        yield post


def handler() -> JobberOAuthHandler:
    return JobberOAuthHandler("client-id", "client-secret", CALLBACK)


def connected(**overrides) -> OAuth2Credentials:
    return OAuth2Credentials(
        **{
            "provider": "jobber",
            "title": "Green Gardens",
            "username": "acct-1",
            "metadata": {"account_id": "acct-1"},
            "access_token": SecretStr("old-access"),
            "refresh_token": SecretStr("old-refresh"),
            "access_token_expires_at": None,
            "scopes": [],
            **overrides,
        }
    )


def test_login_sends_state_and_a_pkce_challenge_but_no_scopes():
    url = urlsplit(handler().get_login_url(["ignored"], "state +&", "challenge"))

    assert f"{url.scheme}://{url.netloc}{url.path}" == (
        "https://api.getjobber.com/api/oauth/authorize"
    )
    assert parse_qs(url.query) == {
        "response_type": ["code"],
        "client_id": ["client-id"],
        "redirect_uri": [CALLBACK],
        "state": ["state +&"],
        "code_challenge": ["challenge"],
        "code_challenge_method": ["S256"],
    }


def test_login_without_pkce_is_refused():
    with pytest.raises(ValueError, match="PKCE"):
        handler().get_login_url([], "state", None)


async def test_sign_in_ties_the_tokens_to_the_jobber_account(post):
    post.side_effect = [reply(TOKENS), reply(ACCOUNT)]

    credentials = await handler().exchange_code_for_tokens("code-1", [], "verifier")

    token, lookup = post.await_args_list
    assert token.args == (TOKEN_URL,)
    assert token.kwargs["allow_redirects"] is False
    assert token.kwargs["data"] == {
        "client_id": "client-id",
        "client_secret": "client-secret",
        "grant_type": "authorization_code",
        "code": "code-1",
        "redirect_uri": CALLBACK,
        "code_verifier": "verifier",
    }
    assert lookup.args == (GRAPHQL_URL,)
    assert lookup.kwargs["headers"]["Authorization"] == "Bearer new-access"
    assert "account { id name }" in lookup.kwargs["json"]["query"]
    assert (credentials.username, credentials.title) == ("acct-1", "Green Gardens")
    assert credentials.metadata == {"account_id": "acct-1"}
    assert credentials.access_token.get_secret_value() == "new-access"
    assert credentials.refresh_token is not None
    assert credentials.refresh_token.get_secret_value() == "new-refresh"
    assert credentials.access_token_expires_at == 4600


async def test_sign_in_without_a_refresh_token_fails(post):
    post.return_value = reply({"access_token": "new-access", "expires_in": 3600})

    with pytest.raises(HTTPServerError, match="refresh token"):
        await handler().exchange_code_for_tokens("code-1", [], "verifier")

    post.assert_awaited_once()


async def test_a_failed_sign_in_leaves_the_accounts_other_connections_alone(post):
    """appDisconnect would sign out everyone connected to that Jobber account."""
    post.side_effect = [reply(TOKENS), reply({"data": {"account": None}})]

    with pytest.raises(HTTPServerError, match="incomplete"):
        await handler().exchange_code_for_tokens("code-1", [], "verifier")

    assert all(
        "appDisconnect" not in str(call.kwargs.get("json"))
        for call in post.await_args_list
    )


@pytest.mark.parametrize("rotated", [True, False])
async def test_refresh_stores_the_rotated_token_and_keeps_the_connection(post, rotated):
    renewal = {"access_token": "latest", "expires_in": 3600}
    if rotated:
        renewal["refresh_token"] = "rotated"
    post.return_value = reply(renewal)
    original = connected()

    fresh = await handler().refresh_tokens(original)

    assert JobberOAuthHandler.ROTATES_REFRESH_TOKEN
    assert (fresh.id, fresh.title, fresh.username, fresh.metadata) == (
        original.id,
        original.title,
        original.username,
        original.metadata,
    )
    assert fresh.access_token.get_secret_value() == "latest"
    assert fresh.access_token_expires_at == 4600
    assert fresh.refresh_token is not None
    assert fresh.refresh_token.get_secret_value() == (
        "rotated" if rotated else "old-refresh"
    )
    assert post.await_args.kwargs["data"] == {
        "client_id": "client-id",
        "client_secret": "client-secret",
        "grant_type": "refresh_token",
        "refresh_token": "old-refresh",
    }


@pytest.mark.parametrize(
    "body",
    [
        {"error": "invalid_grant", "error_description": "secret-detail"},
        {"error": "unknown", "message": "The provided refresh token is not valid."},
    ],
    ids=["invalid_grant", "rotated token replayed"],
)
async def test_a_dead_refresh_token_asks_for_a_reconnect(post, body):
    post.return_value = reply(body, 400)

    with pytest.raises(OAuthTokenRequestError) as caught:
        await handler().refresh_tokens(connected())

    assert describe_refresh_failure(caught.value, "jobber").definitive
    assert "secret-detail" not in str(caught.value)


async def test_wrong_app_keys_are_not_mistaken_for_a_dead_grant(post, caplog):
    post.return_value = reply(
        {
            "message": "The provided client id and secret do not match an "
            "existing application"
        },
        401,
    )

    with caplog.at_level(logging.ERROR, logger="backend.blocks.jobber._oauth"):
        with pytest.raises(OAuthTokenRequestError) as caught:
            await handler().refresh_tokens(connected())

    failure = describe_refresh_failure(caught.value, "jobber")
    assert (failure.error_code, failure.definitive) == ("invalid_client", False)
    assert "JOBBER_CLIENT_ID" in caplog.text


async def test_a_token_endpoint_outage_is_retryable(post):
    post.return_value = reply({}, 503)

    with pytest.raises(HTTPServerError) as caught:
        await handler().refresh_tokens(connected())

    assert not describe_refresh_failure(caught.value, "jobber").definitive


async def test_a_token_warning_is_logged_without_the_tokens(post, caplog):
    post.return_value = reply(
        {
            **TOKENS,
            "warning": "Refresh token rotation is off.",
        }
    )

    with caplog.at_level(logging.WARNING, logger="backend.blocks.jobber._oauth"):
        await handler().refresh_tokens(connected())

    assert "rotation is off" in caplog.text
    assert "new-refresh" not in caplog.text


@pytest.mark.parametrize(
    "text, code",
    [
        ("The provided refresh token is not valid.", "invalid_grant"),
        (
            "The provided client id and secret do not match an existing application",
            "invalid_client",
        ),
        ("Something else", None),
    ],
)
async def test_jobbers_plain_text_refusals_are_understood(post, text, code):
    """Jobber's token endpoint answers a refusal in plain text, not JSON."""
    post.return_value = Mock(ok=False, status=401, content=text.encode())

    with pytest.raises(OAuthTokenRequestError) as caught:
        await handler().refresh_tokens(connected())

    assert caught.value.error_code == code
    assert text not in str(caught.value)


@pytest.mark.parametrize("expires_at", [None, 1], ids=["current", "expired"])
async def test_removing_a_connection_leaves_the_jobber_account_connected(
    post, expires_at
):
    """Jobber's only disconnect ends every connection to the account, including
    other people's."""
    connection = connected(access_token_expires_at=expires_at)

    assert await handler().revoke_tokens(connection) is False

    post.assert_not_awaited()
