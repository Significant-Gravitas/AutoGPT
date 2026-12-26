"""Square OAuth handler against a mocked HTTP layer."""

import asyncio
import logging
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest

from backend.blocks.square._api import SquareError
from backend.blocks.square._fake_square_test import reply
from backend.blocks.square._oauth import SCOPES, SquareOAuthHandler
from backend.integrations.oauth.refresh_failure import (
    OAuthTokenRequestError,
    describe_refresh_failure,
    mark_reconnect_required,
)
from backend.sdk import OAuth2Credentials, SecretStr
from backend.util.request import HTTPServerError

CALLBACK = "https://platform.example/auth/integrations/oauth_callback"
NOW = 1_800_000_000
DAY = 24 * 3600
# 30 days after NOW.
TOKENS = {
    "access_token": "new-access",
    "token_type": "bearer",
    "expires_at": "2027-02-14T08:00:00Z",
    "merchant_id": "MERCHANT-1",
    "refresh_token": "the-refresh",
    "short_lived": False,
}
MERCHANT = {"merchant": {"id": "MERCHANT-1", "business_name": "Sam's Salon"}}
DEAD_GRANT = {"message": "Invalid refresh token", "type": "service.not_authorized"}
WRONG_KEYS = {"message": "Not Authorized", "type": "service.not_authorized"}


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("SQUARE_USE_SANDBOX", "false")
    with patch("backend.blocks.square._oauth.time", return_value=NOW):
        yield


@pytest.fixture
def post():
    """The sign-in host; the API that names the business is mocked beside it."""
    post = AsyncMock()
    lookup = AsyncMock(return_value=reply(MERCHANT))
    with (
        patch(
            "backend.blocks.square._oauth.Requests",
            return_value=Mock(post=post),
        ),
        patch(
            "backend.blocks.square._api.Requests",
            return_value=Mock(request=lookup),
        ),
        patch("backend.blocks.square._api.sleep", AsyncMock()),
    ):
        post.lookup = lookup
        yield post


def handler() -> SquareOAuthHandler:
    return SquareOAuthHandler("app-id", "app-secret", CALLBACK)


def connected(days_left: float = 1, environment: str = "production", **overrides):
    return OAuth2Credentials(
        **{
            "provider": "square",
            "title": "Sam's Salon",
            "username": "MERCHANT-1",
            "metadata": {"environment": environment, "merchant_id": "MERCHANT-1"},
            "access_token": SecretStr("old-access"),
            "refresh_token": SecretStr("the-refresh"),
            "access_token_expires_at": int(NOW + days_left * DAY),
            "scopes": SCOPES,
            **overrides,
        }
    )


def test_sign_in_never_asks_for_more_than_the_blocks_use():
    asked = [SCOPES[0], "PAYMENTS_WRITE"]
    url = handler().get_login_url(asked, "state", None)
    assert parse_qs(urlsplit(url).query)["scope"] == [SCOPES[0]]


def test_asking_only_for_permissions_square_lacks_is_refused():
    # Falling back to the full set would grant more than was asked for.
    with pytest.raises(ValueError, match="none of the permissions"):
        handler().get_login_url(["PAYROLL_WRITE"], "state", None)


def test_sign_in_asks_for_the_scopes_and_makes_the_seller_log_in():
    url = urlsplit(handler().get_login_url([], "state +&", "ignored-challenge"))

    assert f"{url.scheme}://{url.netloc}{url.path}" == (
        "https://connect.squareup.com/oauth2/authorize"
    )
    # A code_challenge would switch to the flow whose refresh tokens expire.
    assert parse_qs(url.query) == {
        "client_id": ["app-id"],
        "response_type": ["code"],
        "scope": [" ".join(SCOPES)],
        "redirect_uri": [CALLBACK],
        "state": ["state +&"],
        "session": ["false"],
    }


def test_no_permission_to_charge_or_refund_is_asked_for():
    assert "PAYMENTS_WRITE" not in SCOPES


async def test_a_sandbox_sign_in_stays_on_the_sandbox_host(post, monkeypatch):
    monkeypatch.setenv("SQUARE_USE_SANDBOX", "true")
    post.return_value = reply(TOKENS)

    url = handler().get_login_url([], "state", None)
    credentials = await handler().exchange_code_for_tokens("code-1", [], None)

    assert url.startswith("https://connect.squareupsandbox.com/oauth2/authorize?")
    # The sandbox does not support session=false.
    assert "session" not in url
    assert post.await_args.args == ("https://connect.squareupsandbox.com/oauth2/token",)
    assert post.lookup.await_args.args[1].startswith(
        "https://connect.squareupsandbox.com/"
    )
    assert credentials.metadata["environment"] == "sandbox"


async def test_sign_in_ties_the_tokens_to_the_business(post):
    post.return_value = reply(TOKENS)

    credentials = await handler().exchange_code_for_tokens("code-1", [], "unused")

    assert post.await_args.args == ("https://connect.squareup.com/oauth2/token",)
    assert post.await_args.kwargs["allow_redirects"] is False
    assert post.await_args.kwargs["json"] == {
        "client_id": "app-id",
        "client_secret": "app-secret",
        "grant_type": "authorization_code",
        "code": "code-1",
        "redirect_uri": CALLBACK,
    }
    assert (credentials.username, credentials.title) == ("MERCHANT-1", "Sam's Salon")
    assert credentials.metadata == {
        "environment": "production",
        "merchant_id": "MERCHANT-1",
    }
    assert credentials.access_token.get_secret_value() == "new-access"
    assert credentials.refresh_token
    assert credentials.refresh_token.get_secret_value() == "the-refresh"
    assert credentials.access_token_expires_at == NOW + 30 * DAY
    assert credentials.scopes == SCOPES


async def test_a_failed_name_lookup_costs_only_the_label(post):
    post.return_value = reply(TOKENS)
    post.lookup.return_value = reply({}, 500)

    credentials = await handler().exchange_code_for_tokens("code-1", [], None)

    assert (credentials.username, credentials.title) == ("MERCHANT-1", None)


async def test_a_slow_name_lookup_does_not_hold_up_the_sign_in(post):
    async def never_answers(*args, **kwargs):
        await asyncio.Event().wait()

    post.return_value = reply(TOKENS)
    post.lookup.side_effect = never_answers

    with patch("backend.blocks.square._oauth.NAME_LOOKUP_SECONDS", 0.01):
        credentials = await handler().exchange_code_for_tokens("code-1", [], None)

    assert (credentials.username, credentials.title) == ("MERCHANT-1", None)


async def test_a_reply_without_usable_tokens_never_quotes_them(post):
    post.return_value = reply({**TOKENS, "merchant_id": None})

    with pytest.raises(HTTPServerError, match="without usable tokens") as raised:
        await handler().exchange_code_for_tokens("code-1", [], None)

    assert "new-access" not in str(raised.value)


@pytest.mark.parametrize(
    "days_left, renews", [(29, False), (23.1, False), (22.9, True), (-1, True)]
)
def test_a_token_is_renewed_once_it_is_a_week_old(days_left, renews):
    assert handler().needs_refresh(connected(days_left)) is renews


async def test_a_renewal_keeps_the_connection_and_every_permission(post):
    post.return_value = reply(TOKENS)
    before = connected(days_left=20)

    after = await handler().refresh_tokens(before)

    # Naming scopes here would drop the ones left out.
    assert post.await_args.kwargs["json"] == {
        "client_id": "app-id",
        "client_secret": "app-secret",
        "grant_type": "refresh_token",
        "refresh_token": "the-refresh",
    }
    assert after.id == before.id
    assert after.access_token.get_secret_value() == "new-access"
    assert after.access_token_expires_at == NOW + 30 * DAY
    assert (after.title, after.username, after.scopes, after.metadata) == (
        before.title,
        before.username,
        before.scopes,
        before.metadata,
    )


@pytest.mark.parametrize(
    "answer", [reply({}, 503), TimeoutError(), reply(WRONG_KEYS, 401)]
)
async def test_an_early_renewal_that_fails_leaves_the_working_token(post, answer):
    post.side_effect = [answer]
    before = connected(days_left=20)

    after = await handler().refresh_tokens(before)

    assert after.access_token == before.access_token
    assert after.refresh_token == before.refresh_token
    assert after.access_token_expires_at == before.access_token_expires_at


async def test_a_renewal_that_was_put_off_is_tried_again_an_hour_later(post):
    post.side_effect = [reply({}, 503), reply(TOKENS)]
    before = connected(days_left=20)

    waiting = await handler().refresh_tokens(before)
    assert not handler().needs_refresh(waiting)

    with patch("backend.blocks.square._oauth.time", return_value=NOW + 3600):
        assert handler().needs_refresh(waiting)
        renewed = await handler().refresh_tokens(waiting)
    assert renewed.access_token.get_secret_value() == "new-access"
    assert renewed.metadata == before.metadata


async def test_a_dead_connection_is_reported_even_while_a_renewal_is_put_off(post):
    """Two runs can renew at once: one fails for now, the other for good."""
    post.return_value = reply({}, 503)
    waiting = await handler().refresh_tokens(connected(days_left=20))
    refused = OAuthTokenRequestError(
        "square", status_code=401, error_code="invalid_grant"
    )
    failure = describe_refresh_failure(refused)
    assert failure and not handler().needs_refresh(waiting)

    dead, _ = mark_reconnect_required(waiting, failure)
    assert handler().needs_refresh(dead)


async def test_a_renewal_is_never_put_off_past_the_tokens_end(post):
    post.return_value = reply({}, 503)
    waiting = await handler().refresh_tokens(connected(days_left=1))
    waiting.access_token_expires_at = NOW + 60

    assert handler().needs_refresh(waiting)


async def test_a_needed_renewal_that_fails_is_reported(post):
    post.return_value = reply({}, 503)

    with pytest.raises(HTTPServerError, match="Try again in a few minutes"):
        await handler().refresh_tokens(connected(days_left=0))


@pytest.mark.parametrize("days_left", [20, 0])
@pytest.mark.parametrize(
    "body",
    [
        DEAD_GRANT,
        b"Invalid refresh token",
        {"errors": [{"code": "UNAUTHORIZED", "detail": "Invalid refresh token."}]},
        {"error": "invalid_grant"},
    ],
)
async def test_a_dead_connection_asks_for_a_reconnect(post, body, days_left):
    post.return_value = reply(body, 401)

    with pytest.raises(OAuthTokenRequestError) as raised:
        await handler().refresh_tokens(connected(days_left))

    assert describe_refresh_failure(raised.value, "square").definitive


async def test_wrong_app_keys_alert_the_operator_and_spare_the_connection(post, caplog):
    post.return_value = reply(WRONG_KEYS, 401)

    with caplog.at_level(logging.ERROR), pytest.raises(OAuthTokenRequestError) as error:
        await handler().refresh_tokens(connected(days_left=0))

    assert not describe_refresh_failure(error.value, "square").definitive
    assert "SQUARE_CLIENT_SECRET" in caplog.text


async def test_a_token_for_another_business_is_not_stored(post):
    post.return_value = reply({**TOKENS, "merchant_id": "MERCHANT-2"})

    with pytest.raises(ValueError, match="different business"):
        await handler().refresh_tokens(connected())


async def test_a_sandbox_connection_is_never_renewed_in_production(post):
    with pytest.raises(SquareError, match="different Square environment") as raised:
        await handler().refresh_tokens(connected(environment="sandbox"))

    post.assert_not_awaited()
    # The setting may be put right, so the connection is not written off.
    assert not describe_refresh_failure(raised.value, "square").definitive


async def test_removing_a_connection_ends_only_its_own_access_token(post):
    post.return_value = reply({"success": True})

    assert await handler().revoke_tokens(connected()) is True

    assert post.await_args.args == ("https://connect.squareup.com/oauth2/revoke",)
    assert post.await_args.kwargs["headers"]["Authorization"] == "Client app-secret"
    # Without the flag, or by merchant_id, Square disconnects everyone.
    assert post.await_args.kwargs["json"] == {
        "client_id": "app-id",
        "access_token": "old-access",
        "revoke_only_access_token": True,
    }


@pytest.mark.parametrize("answer", [reply({}, 500), TimeoutError()])
async def test_a_failed_revocation_does_not_stop_the_removal(post, answer):
    post.side_effect = [answer]

    assert await handler().revoke_tokens(connected()) is False


async def test_a_sandbox_token_is_not_sent_to_production_to_be_revoked(post):
    assert await handler().revoke_tokens(connected(environment="sandbox")) is False

    post.assert_not_awaited()
