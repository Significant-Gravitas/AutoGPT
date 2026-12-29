"""Instagram OAuth handler against a mocked HTTP layer."""

import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from aiohttp import ClientError

from backend.blocks.instagram._config import TEST_CREDENTIALS
from backend.blocks.instagram._errors import InstagramError
from backend.blocks.instagram._fake_instagram_test import (
    FakeInstagram,
    fake_instagram,
    refusal,
    reply,
)
from backend.blocks.instagram._oauth import (
    RENEW_AFTER_SECONDS,
    SCOPES,
    InstagramOAuthHandler,
)
from backend.data.model import OAuth2Credentials
from backend.integrations.creds_manager import IDLE_REFRESH_AFTER_SECONDS
from backend.integrations.oauth.refresh_failure import (
    OAuthTokenRequestError,
    describe_refresh_failure,
)
from backend.util.request import HTTPServerError

CODE_EXCHANGE = "POST https://api.instagram.com/oauth/access_token"
LONG_LIVED = "GET https://graph.instagram.com/access_token"
RENEW = "GET https://graph.instagram.com/refresh_access_token"
PROFILE = "GET /me"
CALLBACK = "https://app.example/auth/integrations/oauth_callback"
DAY = 24 * 60 * 60
SIXTY_DAYS = 60 * DAY

SHORT_LIVED = {
    "access_token": "short-lived",
    "user_id": "1020",
    "permissions": ",".join(SCOPES),
}
LONG_LIVED_REPLY = {
    "access_token": "long-lived",
    "token_type": "bearer",
    "expires_in": SIXTY_DAYS,
}
PROFILE_REPLY = {"user_id": "17841400000000001", "username": "mapleflorist", "id": "9"}


def _handler() -> InstagramOAuthHandler:
    return InstagramOAuthHandler("client-id", "client-secret", CALLBACK)


def _stored(**fields: Any) -> OAuth2Credentials:
    now = int(time.time())
    return TEST_CREDENTIALS.model_copy(
        update={
            "access_token_expires_at": now - 1,
            "refresh_token_expires_at": now + 50 * DAY,
            **fields,
        }
    )


def _signs_in(instagram: FakeInstagram, short_lived: object = SHORT_LIVED) -> None:
    instagram.on(CODE_EXCHANGE, short_lived)
    instagram.on(LONG_LIVED, LONG_LIVED_REPLY)
    instagram.on(PROFILE, PROFILE_REPLY)


def test_login_url():
    parts = urlsplit(_handler().get_login_url([], "state-123", None))
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == (
        "https://www.instagram.com/oauth/authorize"
    )
    assert parse_qs(parts.query) == {
        "client_id": ["client-id"],
        "redirect_uri": [CALLBACK],
        "response_type": ["code"],
        "scope": [
            "instagram_business_basic,instagram_business_manage_comments,"
            "instagram_business_manage_messages"
        ],
        "state": ["state-123"],
    }


def test_a_narrow_sign_in_still_asks_for_the_basic_permission():
    url = _handler().get_login_url(["instagram_business_manage_messages"], "s", None)
    assert parse_qs(urlsplit(url).query)["scope"] == [
        "instagram_business_basic,instagram_business_manage_messages"
    ]


async def test_a_code_becomes_a_long_lived_connection():
    before = int(time.time())
    with fake_instagram() as instagram:
        _signs_in(instagram)
        credentials = await _handler().exchange_code_for_tokens("code-1#_", [], None)

    assert instagram.sent(CODE_EXCHANGE)[0]["data"] == {
        "client_id": "client-id",
        "client_secret": "client-secret",
        "grant_type": "authorization_code",
        "redirect_uri": CALLBACK,
        "code": "code-1",
    }
    assert instagram.sent(LONG_LIVED)[0]["params"] == {
        "grant_type": "ig_exchange_token",
        "client_secret": "client-secret",
        "access_token": "short-lived",
    }
    assert credentials.provider == "instagram"
    assert credentials.access_token.get_secret_value() == "long-lived"
    assert credentials.refresh_token == credentials.access_token
    assert (credentials.title, credentials.username) == (
        "@mapleflorist",
        "17841400000000001",
    )
    assert credentials.metadata == {
        "account_id": "17841400000000001",
        "username": "mapleflorist",
    }
    assert credentials.access_token_expires_at is not None
    assert credentials.refresh_token_expires_at is not None
    assert credentials.access_token_expires_at >= before + RENEW_AFTER_SECONDS
    assert credentials.refresh_token_expires_at >= before + SIXTY_DAYS


@pytest.mark.parametrize(
    "short_lived",
    [
        {**SHORT_LIVED, "permissions": SCOPES[0]},
        {**SHORT_LIVED, "permissions": [SCOPES[0]]},
        {"data": [{**SHORT_LIVED, "permissions": SCOPES[0]}]},
    ],
    ids=["string", "list", "wrapped"],
)
async def test_the_connection_keeps_only_what_the_person_allowed(short_lived: object):
    with fake_instagram() as instagram:
        _signs_in(instagram, short_lived)
        credentials = await _handler().exchange_code_for_tokens("code", SCOPES, None)
    assert credentials.scopes == [SCOPES[0]]


async def test_a_wrapped_profile_with_a_number_for_an_id():
    wrapped = {"data": [{"user_id": 17841400000000001, "username": "mapleflorist"}]}
    with fake_instagram() as instagram:
        _signs_in(instagram)
        instagram.on(PROFILE, wrapped)
        credentials = await _handler().exchange_code_for_tokens("code", [], None)
    assert credentials.username == "17841400000000001"


async def test_a_used_code_is_refused_in_instagrams_words():
    error = {
        "error_type": "OAuthException",
        "code": 400,
        "error_message": "Matching code was not found or was already used",
    }
    with fake_instagram() as instagram:
        instagram.on(CODE_EXCHANGE, reply(error, 400))
        with pytest.raises(InstagramError, match="was already used"):
            await _handler().exchange_code_for_tokens("code", [], None)


@pytest.mark.parametrize(
    "answer",
    [ClientError("?client_secret=client-secret"), {"access_token": "short-lived"}],
)
async def test_a_failed_exchange_never_quotes_a_secret(answer: object):
    with fake_instagram() as instagram:
        _signs_in(instagram)
        instagram.on(LONG_LIVED, answer)
        with pytest.raises(HTTPServerError) as caught:
            await _handler().exchange_code_for_tokens("code", [], None)
    assert "client-secret" not in str(caught.value)
    assert "short-lived" not in str(caught.value)
    assert caught.value.__cause__ is None


async def test_a_renewal_extends_the_same_connection():
    credentials = _stored(scopes=SCOPES[:2])
    before = int(time.time())
    with fake_instagram() as instagram:
        instagram.on(RENEW, {**LONG_LIVED_REPLY, "access_token": "renewed"})
        renewed = await _handler().refresh_tokens(credentials)

    assert instagram.sent(RENEW)[0]["params"] == {
        "grant_type": "ig_refresh_token",
        "access_token": "mock-instagram-access-token",
    }
    assert renewed.access_token.get_secret_value() == "renewed"
    assert renewed.refresh_token == renewed.access_token
    assert renewed.refresh_token_expires_at is not None
    assert renewed.refresh_token_expires_at >= before + SIXTY_DAYS
    assert not _handler().needs_refresh(renewed)
    kept = ("id", "title", "username", "scopes", "metadata")
    assert [getattr(renewed, f) for f in kept] == [
        getattr(credentials, f) for f in kept
    ]


def test_an_unused_connection_is_renewed_before_it_dies():
    """Instagram takes no token under a day old or past 60, and the platform's
    sweep reaches an idle one IDLE_REFRESH_AFTER_SECONDS after it was due."""
    assert DAY < RENEW_AFTER_SECONDS
    assert RENEW_AFTER_SECONDS + IDLE_REFRESH_AFTER_SECONDS < SIXTY_DAYS / 2


@pytest.mark.parametrize(
    "failure", [reply(b"", 503), ClientError(), refusal(4, status=403)]
)
async def test_a_failed_early_renewal_keeps_the_working_token(failure: object):
    credentials = _stored()
    with fake_instagram() as instagram:
        instagram.on(RENEW, failure)
        kept = await _handler().refresh_tokens(credentials)
    assert kept.access_token == credentials.access_token
    assert kept.refresh_token_expires_at == credentials.refresh_token_expires_at
    assert not _handler().needs_refresh(kept)


async def test_a_failed_renewal_of_an_expired_token_is_an_error():
    credentials = _stored(refresh_token_expires_at=int(time.time()) - 1)
    with fake_instagram() as instagram:
        instagram.on(RENEW, reply(b"", 503))
        with pytest.raises(HTTPServerError):
            await _handler().refresh_tokens(credentials)


async def test_a_refused_token_asks_for_a_reconnect():
    with fake_instagram() as instagram:
        instagram.on(RENEW, refusal(190, 463))
        with pytest.raises(OAuthTokenRequestError) as caught:
            await _handler().refresh_tokens(_stored())
    assert describe_refresh_failure(caught.value, "instagram").definitive


async def test_instagram_has_no_way_to_revoke():
    assert await _handler().revoke_tokens(_stored()) is False
