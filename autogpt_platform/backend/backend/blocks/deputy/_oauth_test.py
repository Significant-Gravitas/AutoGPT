"""Deputy OAuth handler against a mocked HTTP layer."""

import logging
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest

from backend.blocks.deputy._api import DeputyError
from backend.blocks.deputy._fake_deputy_test import reply
from backend.blocks.deputy._oauth import SCOPES, DeputyOAuthHandler
from backend.integrations.oauth.refresh_failure import (
    OAuthTokenRequestError,
    describe_refresh_failure,
)
from backend.sdk import OAuth2Credentials, SecretStr
from backend.util.request import HTTPServerError, UnresolvableHostError

CALLBACK = "https://platform.example/auth/integrations/oauth_callback"
NOW = 1_800_000_000
TOKENS = {
    "access_token": "new-access",
    "expires_in": 86400,
    "scope": "longlife_refresh_token",
    "endpoint": "simonssambos.au.deputy.com",
    "refresh_token": "next-refresh",
}
ME = {"UserId": 7, "EmployeeId": 3, "Name": "Sam Lee", "Company": 1}


@pytest.fixture(autouse=True)
def clock():
    with patch("backend.blocks.deputy._oauth.time", return_value=NOW):
        yield


@pytest.fixture
def post():
    """The token endpoints; the API that says who signed in is beside them."""
    post = AsyncMock(return_value=reply(TOKENS))
    lookup = AsyncMock(return_value=reply(ME))
    with (
        patch("backend.blocks.deputy._oauth.Requests", return_value=Mock(post=post)),
        patch("backend.blocks.deputy._api.Requests", return_value=Mock(request=lookup)),
        patch("backend.blocks.deputy._api.sleep", AsyncMock()),
    ):
        post.lookup = lookup
        yield post


def handler() -> DeputyOAuthHandler:
    return DeputyOAuthHandler("app-id", "app-secret", CALLBACK)


def connected(**overrides) -> OAuth2Credentials:
    return OAuth2Credentials(
        **{
            "provider": "deputy",
            "title": "Sam Lee (simonssambos.au)",
            "username": "simonssambos.au.deputy.com/7",
            "metadata": {"endpoint": "simonssambos.au.deputy.com"},
            "access_token": SecretStr("old-access"),
            "refresh_token": SecretStr("old-refresh"),
            "access_token_expires_at": NOW,
            "scopes": SCOPES,
            **overrides,
        }
    )


async def sign_in() -> OAuth2Credentials:
    return await handler().exchange_code_for_tokens("code-1", [], None)


def test_sign_in_goes_to_the_shared_site_with_the_one_scope():
    url = urlsplit(handler().get_login_url([], "state +&", None))

    assert f"{url.scheme}://{url.netloc}{url.path}" == (
        "https://once.deputy.com/my/oauth/login"
    )
    assert parse_qs(url.query) == {
        "client_id": ["app-id"],
        "redirect_uri": [CALLBACK],
        "response_type": ["code"],
        "scope": ["longlife_refresh_token"],
        "state": ["state +&"],
    }


async def test_sign_in_keeps_the_account_address_and_names_the_person(post):
    credentials = await sign_in()

    assert post.await_args.args == ("https://once.deputy.com/my/oauth/access_token",)
    assert post.await_args.kwargs["allow_redirects"] is False
    assert post.await_args.kwargs["data"] == {
        "client_id": "app-id",
        "client_secret": "app-secret",
        "redirect_uri": CALLBACK,
        "scope": "longlife_refresh_token",
        "grant_type": "authorization_code",
        "code": "code-1",
    }
    assert post.lookup.await_args.args == (
        "GET",
        "https://simonssambos.au.deputy.com/api/v1/me",
    )
    assert credentials.metadata == {"endpoint": "simonssambos.au.deputy.com"}
    assert credentials.title == "Sam Lee (simonssambos.au)"
    assert credentials.access_token_expires_at == NOW + 86400


async def test_the_same_user_number_in_two_accounts_is_two_connections(post):
    first = await sign_in()
    post.return_value = reply({**TOKENS, "endpoint": "harbour.na.deputy.com"})
    second = await sign_in()

    assert first.username == "simonssambos.au.deputy.com/7"
    assert second.username == "harbour.na.deputy.com/7"


@pytest.mark.parametrize("endpoint", ["cafe.deputy.com.evil.com", "", None])
async def test_no_token_goes_to_an_address_that_is_not_deputys(post, endpoint):
    post.return_value = reply({**TOKENS, "endpoint": endpoint})

    with pytest.raises(HTTPServerError):
        await sign_in()

    post.lookup.assert_not_awaited()


@pytest.mark.parametrize("answer", [reply({}, 500), reply({"Name": "Sam"})])
async def test_a_sign_in_that_cannot_be_told_apart_is_refused(post, answer):
    post.lookup.return_value = answer

    with pytest.raises(HTTPServerError, match="did not say who you are"):
        await sign_in()


async def test_a_reply_without_usable_tokens_never_quotes_them(post):
    post.return_value = reply({**TOKENS, "refresh_token": None})

    with pytest.raises(HTTPServerError, match="without usable tokens") as raised:
        await sign_in()

    assert "new-access" not in str(raised.value)


async def test_a_renewal_goes_to_the_account_and_keeps_the_new_refresh_token(post):
    before = connected()

    after = await handler().refresh_tokens(before)

    assert post.await_args.args == (
        "https://simonssambos.au.deputy.com/oauth/access_token",
    )
    assert post.await_args.kwargs["allow_redirects"] is False
    assert post.await_args.kwargs["data"] == {
        "client_id": "app-id",
        "client_secret": "app-secret",
        "redirect_uri": CALLBACK,
        "scope": "longlife_refresh_token",
        "grant_type": "refresh_token",
        "refresh_token": "old-refresh",
    }
    assert after.access_token.get_secret_value() == "new-access"
    assert after.refresh_token
    assert after.refresh_token.get_secret_value() == "next-refresh"
    assert after.access_token_expires_at == NOW + 86400
    assert (after.id, after.title, after.username, after.metadata) == (
        before.id,
        before.title,
        before.username,
        before.metadata,
    )


def test_renewals_run_one_at_a_time_because_each_cancels_the_last_token():
    assert DeputyOAuthHandler.ROTATES_REFRESH_TOKEN


async def test_a_refresh_token_never_goes_to_another_host(post):
    with pytest.raises(DeputyError, match="Connect Deputy again"):
        await handler().refresh_tokens(connected(metadata={"endpoint": "evil.com"}))

    post.assert_not_awaited()


async def test_a_dead_connection_asks_for_a_reconnect(post):
    body = b'{"error":"invalid_grant","error_description":"x","post":[],"get":[]}'
    post.return_value = reply(body, 400)

    with pytest.raises(OAuthTokenRequestError) as raised:
        await handler().refresh_tokens(connected())

    assert describe_refresh_failure(raised.value, "deputy").definitive


async def test_a_refusal_that_repeats_the_form_leaks_none_of_it(post, caplog):
    form = {"client_secret": "app-secret", "refresh_token": "old-refresh"}
    post.return_value = reply({"error": "invalid_client", "post": form}, 400)

    with caplog.at_level(logging.DEBUG), pytest.raises(OAuthTokenRequestError) as error:
        await handler().refresh_tokens(connected())

    shown = f"{error.value} {vars(error.value)} {caplog.text}"
    assert "app-secret" not in shown and "old-refresh" not in shown
    assert not describe_refresh_failure(error.value, "deputy").definitive
    # Wrong app keys are the operator's to fix.
    assert "DEPUTY_CLIENT_SECRET" in caplog.text


@pytest.mark.parametrize(
    "answer", [reply({}, 503), TimeoutError(), UnresolvableHostError()]
)
async def test_an_outage_does_not_write_the_connection_off(post, answer):
    post.side_effect = [answer]

    with pytest.raises(HTTPServerError) as raised:
        await handler().refresh_tokens(connected())

    assert not describe_refresh_failure(raised.value, "deputy").definitive
    assert post.await_count == 1


async def test_removing_a_connection_calls_nothing_at_deputy(post):
    assert await handler().revoke_tokens(connected()) is False

    post.assert_not_awaited()
    post.lookup.assert_not_awaited()
