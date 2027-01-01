"""Clover OAuth handler against a mocked HTTP layer."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest

from backend.blocks.clover._api import CloverError
from backend.blocks.clover._fake_clover_test import reply
from backend.blocks.clover._oauth import CloverOAuthHandler
from backend.blocks.clover._regions import SANDBOX
from backend.integrations.oauth.refresh_failure import (
    OAuthTokenRequestError,
    describe_refresh_failure,
)
from backend.sdk import OAuth2Credentials, SecretStr
from backend.util.request import HTTPServerError, UnresolvableHostError

CALLBACK = "https://platform.example/auth/integrations/oauth_callback"
TOKENS = {
    "access_token": "new-access",
    "access_token_expiration": 1_800_001_800,
    "refresh_token": "new-refresh",
    "refresh_token_expiration": 1_831_536_000,
}
MERCHANT = {"id": "7R56PZ0Z0EAB1", "name": "Corner Coffee"}
REFUSED = b'{"message":"Failed to validate authentication code."}'


@pytest.fixture(autouse=True)
def production(monkeypatch):
    monkeypatch.setenv("CLOVER_USE_SANDBOX", "false")


@pytest.fixture
def post():
    """The sign-in host; the API that names the business is mocked beside it."""
    post = AsyncMock(return_value=reply(TOKENS))
    lookup = AsyncMock(return_value=reply(MERCHANT))
    with (
        patch("backend.blocks.clover._oauth.Requests", return_value=Mock(post=post)),
        patch("backend.blocks.clover._api.Requests", return_value=Mock(request=lookup)),
        patch("backend.blocks.clover._api.sleep", AsyncMock()),
    ):
        post.lookup = lookup
        yield post


def handler(server: str = "") -> CloverOAuthHandler:
    return CloverOAuthHandler("app-id", "app-secret", CALLBACK).for_server(server)


def connected(server: str = "www.clover.com") -> OAuth2Credentials:
    return OAuth2Credentials(
        provider="clover",
        title="Corner Coffee",
        username="7R56PZ0Z0EAB1",
        metadata={"server": server, "merchant_id": "7R56PZ0Z0EAB1"},
        access_token=SecretStr("old-access"),
        refresh_token=SecretStr("old-refresh"),
        access_token_expires_at=1_800_000_000,
        scopes=[],
    )


def test_sign_in_returns_to_the_platform_with_its_state():
    url = urlsplit(handler().get_login_url([], "state +&", "ignored-challenge"))

    assert f"{url.scheme}://{url.netloc}{url.path}" == (
        "https://www.clover.com/oauth/v2/authorize"
    )
    # A code_challenge belongs to the flow for apps that can't keep a secret.
    assert parse_qs(url.query) == {
        "client_id": ["app-id"],
        "response_type": ["code"],
        "redirect_uri": [CALLBACK],
        "state": ["state +&"],
    }


@pytest.mark.parametrize(
    "sandbox, typed, login, api",
    [
        ("false", "eu.clover.com", "www.eu.clover.com", "api.eu.clover.com"),
        ("false", "la.clover.com", "www.la.clover.com", "api.la.clover.com"),
        ("true", "", SANDBOX, "apisandbox.dev.clover.com"),
    ],
)
async def test_a_sign_in_stays_on_the_servers_of_its_region(
    post, monkeypatch, sandbox, typed, login, api
):
    monkeypatch.setenv("CLOVER_USE_SANDBOX", sandbox)

    url = handler(typed).get_login_url([], "state", None)
    credentials = await handler(typed).exchange_code_for_tokens("code-1", [], None)

    assert url.startswith(f"https://{login}/oauth/v2/authorize?")
    assert post.await_args.args == (f"https://{api}/oauth/v2/token",)
    assert post.lookup.await_args.args[1].startswith(f"https://{api}/")
    assert credentials.metadata["server"] == login


async def test_sign_in_ties_the_tokens_to_the_business(post):
    credentials = await handler().exchange_code_for_tokens("code-1", [], "unused")

    assert post.await_args.args == ("https://api.clover.com/oauth/v2/token",)
    assert post.await_args.kwargs["allow_redirects"] is False
    assert post.await_args.kwargs["json"] == {
        "client_id": "app-id",
        "client_secret": "app-secret",
        "code": "code-1",
    }
    lookup = post.lookup.await_args
    assert lookup.args[1] == "https://api.clover.com/v3/merchants/current"
    assert lookup.kwargs["headers"]["Authorization"] == "Bearer new-access"
    assert (credentials.username, credentials.title) == (
        "7R56PZ0Z0EAB1",
        "Corner Coffee",
    )
    assert credentials.metadata == {
        "server": "www.clover.com",
        "merchant_id": "7R56PZ0Z0EAB1",
    }
    assert credentials.access_token.get_secret_value() == "new-access"
    assert credentials.refresh_token
    assert credentials.refresh_token.get_secret_value() == "new-refresh"
    assert credentials.access_token_expires_at == 1_800_001_800
    assert credentials.refresh_token_expires_at == 1_831_536_000


async def test_a_business_that_will_not_open_fails_the_sign_in(post):
    """Without its ID no block could reach it."""
    post.lookup.return_value = reply({}, 401)

    with pytest.raises(CloverError, match="Read merchant permission"):
        await handler().exchange_code_for_tokens("code-1", [], None)


async def test_a_business_lookup_that_hangs_does_not_hang_the_sign_in(post):
    async def never_answers(*args, **kwargs):
        await asyncio.Event().wait()

    post.lookup.side_effect = never_answers

    with patch("backend.blocks.clover._oauth.BUSINESS_LOOKUP_SECONDS", 0.01):
        with pytest.raises(HTTPServerError, match="which business"):
            await handler().exchange_code_for_tokens("code-1", [], None)


@pytest.mark.parametrize(
    "body", [{**TOKENS, "refresh_token": None}, {"access_token": "new-access"}, b"ok"]
)
async def test_a_reply_without_usable_tokens_never_quotes_them(post, body):
    post.return_value = reply(body)

    with pytest.raises(HTTPServerError, match="without usable tokens") as raised:
        await handler().exchange_code_for_tokens("code-1", [], None)

    assert "new-access" not in str(raised.value)


async def test_a_refused_code_is_reported_without_quoting_clover(post):
    post.return_value = reply(REFUSED, 401)

    with pytest.raises(OAuthTokenRequestError) as raised:
        await handler().exchange_code_for_tokens("code-1", [], None)

    assert raised.value.status_code == 401
    assert "validate" not in str(raised.value)


async def test_a_renewal_replaces_both_tokens_and_keeps_the_connection(post):
    before = connected("www.eu.clover.com")

    after = await handler().refresh_tokens(before)

    assert post.await_args.args == ("https://api.eu.clover.com/oauth/v2/refresh",)
    assert post.await_args.kwargs["json"] == {
        "client_id": "app-id",
        "refresh_token": "old-refresh",
    }
    assert after.access_token.get_secret_value() == "new-access"
    assert after.refresh_token
    assert after.refresh_token.get_secret_value() == "new-refresh"
    assert after.access_token_expires_at == 1_800_001_800
    assert (after.id, after.title, after.username, after.metadata) == (
        before.id,
        before.title,
        before.username,
        before.metadata,
    )


def test_renewals_take_turns():
    # A second one with the same refresh token would be refused.
    assert CloverOAuthHandler.ROTATES_REFRESH_TOKEN


async def test_a_renewal_whose_reply_was_lost_is_recovered(post):
    lost = reply({}, 401, {"X-Clover-Recovery-Available": "true"})
    post.side_effect = [lost, reply(TOKENS)]

    after = await handler().refresh_tokens(connected())

    assert post.await_args.args == ("https://api.clover.com/oauth/v2/recovery",)
    assert post.await_args.kwargs["json"] == {
        "client_id": "app-id",
        "client_secret": "app-secret",
        "recovery_token": "old-refresh",
    }
    assert after.access_token.get_secret_value() == "new-access"


async def test_a_token_that_cannot_be_recovered_either_asks_for_a_reconnect(post):
    spent = reply({}, 401, {"X-Clover-Recovery-Available": "true"})
    post.side_effect = [spent, reply(REFUSED, 401)]

    with pytest.raises(OAuthTokenRequestError) as raised:
        await handler().refresh_tokens(connected())

    assert describe_refresh_failure(raised.value, "clover").definitive
    assert [call.args[0].rsplit("/", 1)[1] for call in post.await_args_list] == [
        "refresh",
        "recovery",
    ]


@pytest.mark.parametrize("body", [REFUSED, b"401 Unauthorized", b""])
async def test_a_dead_connection_asks_for_a_reconnect(post, body):
    post.return_value = reply(body, 401)

    with pytest.raises(OAuthTokenRequestError) as raised:
        await handler().refresh_tokens(connected())

    assert describe_refresh_failure(raised.value, "clover").definitive
    assert post.await_count == 1


@pytest.mark.parametrize(
    "answer",
    [
        reply({}, 503),
        reply({}, 429),
        reply({}, 400),
        TimeoutError(),
        UnresolvableHostError(),
    ],
)
async def test_a_passing_failure_spares_the_connection(post, answer):
    post.side_effect = [answer]

    with pytest.raises((HTTPServerError, OAuthTokenRequestError)) as raised:
        await handler().refresh_tokens(connected())

    assert not describe_refresh_failure(raised.value, "clover").definitive


async def test_a_sandbox_connection_is_never_renewed_in_production(post):
    with pytest.raises(CloverError, match="different Clover environment") as raised:
        await handler().refresh_tokens(connected(SANDBOX))

    post.assert_not_awaited()
    # The setting may be put right, so the connection is not written off.
    assert not describe_refresh_failure(raised.value, "clover").definitive


async def test_removing_a_connection_says_clover_did_not_revoke_it(post):
    assert await handler().revoke_tokens(connected()) is False

    post.assert_not_awaited()
