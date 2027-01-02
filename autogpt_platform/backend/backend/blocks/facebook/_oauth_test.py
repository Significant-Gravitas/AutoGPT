"""Facebook OAuth handler against a mocked HTTP layer."""

import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from aiohttp import ClientError

from backend.blocks.facebook._config import TEST_CREDENTIALS
from backend.blocks.facebook._errors import FacebookUnavailableError
from backend.blocks.facebook._fake_facebook_test import (
    CAFE,
    PAGE,
    PAGES,
    FakeFacebook,
    fake_facebook,
)
from backend.blocks.facebook._oauth import SCOPES, FacebookOAuthHandler
from backend.integrations.oauth.base import SignInAdvice
from backend.integrations.oauth.refresh_failure import (
    OAuthTokenRequestError,
    describe_refresh_failure,
)

EXCHANGE = "GET /oauth/access_token"
INSPECT = "GET /debug_token"
CALLBACK = "https://app.example/auth/integrations/oauth_callback"


@pytest.fixture
def handler(monkeypatch: pytest.MonkeyPatch) -> FacebookOAuthHandler:
    monkeypatch.setenv("FACEBOOK_CONFIG_ID", "config-1")
    return FacebookOAuthHandler("app-id", "app-secret", CALLBACK)


def _signs_in(
    facebook: FakeFacebook,
    pages: Any = (PAGE,),
    scopes: Any = (*SCOPES, "ads_read", "public_profile"),
    expires_at: int = 0,
) -> None:
    facebook.on(EXCHANGE, {"access_token": "business-token", "token_type": "bearer"})
    details = {"is_valid": True, "scopes": list(scopes), "expires_at": expires_at}
    facebook.on(INSPECT, {"data": details})
    facebook.on(PAGES, {"data": list(pages)})


@pytest.mark.parametrize("scopes", [[], ["pages_messaging"]])
def test_the_configuration_decides_the_permissions(
    handler: FacebookOAuthHandler, scopes: list[str]
):
    parts = urlsplit(handler.get_login_url(scopes, "state-123", None))
    assert (parts.scheme, parts.netloc) == ("https", "www.facebook.com")
    assert parts.path.endswith("/dialog/oauth")
    assert parse_qs(parts.query) == {
        "client_id": ["app-id"],
        "config_id": ["config-1"],
        "redirect_uri": [CALLBACK],
        "response_type": ["code"],
        "override_default_response_type": ["true"],
        "state": ["state-123"],
    }


async def test_a_code_becomes_a_connection_that_does_not_expire(
    handler: FacebookOAuthHandler,
):
    with fake_facebook() as facebook:
        _signs_in(facebook)
        credentials = await handler.exchange_code_for_tokens("code-1", [], None)

    assert facebook.sent(EXCHANGE)[0]["params"] == {
        "client_id": "app-id",
        "client_secret": "app-secret",
        "redirect_uri": CALLBACK,
        "code": "code-1",
    }
    assert facebook.sent(INSPECT)[0]["params"] == {
        "input_token": "business-token",
        "access_token": "app-id|app-secret",
    }
    [pages] = facebook.sent(PAGES)
    assert pages["headers"] == {"Authorization": "Bearer business-token"}
    assert credentials.provider == "facebook"
    assert credentials.access_token.get_secret_value() == "business-token"
    assert credentials.access_token_expires_at is None
    assert not handler.needs_refresh(credentials)
    assert credentials.scopes == SCOPES
    assert (credentials.title, credentials.username) == ("Maple Florist", "101")


async def test_a_pages_own_token_is_not_kept(handler: FacebookOAuthHandler):
    with fake_facebook() as facebook:
        _signs_in(facebook)
        credentials = await handler.exchange_code_for_tokens("code", [], None)
    assert "mock-page-token" not in str(credentials.model_dump())
    assert not credentials.metadata


async def test_the_connection_keeps_only_what_the_person_allowed(
    handler: FacebookOAuthHandler,
):
    with fake_facebook() as facebook:
        _signs_in(facebook, scopes=["ads_read", SCOPES[0]])
        credentials = await handler.exchange_code_for_tokens("code", SCOPES, None)
    assert credentials.scopes == [SCOPES[0]]


async def test_the_same_pages_are_one_connection_in_any_order(
    handler: FacebookOAuthHandler,
):
    names = []
    for pages in ([PAGE, CAFE], [CAFE, PAGE], [CAFE]):
        with fake_facebook() as facebook:
            _signs_in(facebook, pages)
            credentials = await handler.exchange_code_for_tokens("code", [], None)
        names.append(credentials.username)
    assert names[0] == names[1]
    assert names[2] != names[0]


async def test_the_title_names_a_few_pages(handler: FacebookOAuthHandler):
    pages = [{"id": str(n), "name": f"Shop {n}"} for n in range(1, 6)]
    with fake_facebook() as facebook:
        _signs_in(facebook, pages)
        credentials = await handler.exchange_code_for_tokens("code", [], None)
    assert credentials.title == "Shop 1, Shop 2, Shop 3 and 2 more"


async def test_sharing_no_page_says_what_to_do(handler: FacebookOAuthHandler):
    with fake_facebook() as facebook:
        _signs_in(facebook, pages=[])
        with pytest.raises(SignInAdvice, match="No Facebook Page was shared"):
            await handler.exchange_code_for_tokens("code", [], None)


async def test_sharing_too_many_pages_says_what_to_do(handler: FacebookOAuthHandler):
    page = {"id": "1", "name": "Shop"}
    more = {"cursors": {"after": "x"}, "next": "https://x"}
    with fake_facebook() as facebook:
        _signs_in(facebook)
        facebook.serve(PAGES, lambda request: {"data": [page], "paging": more})
        with pytest.raises(SignInAdvice, match="share only the Pages you need"):
            await handler.exchange_code_for_tokens("code", [], None)


@pytest.mark.parametrize("step", [EXCHANGE, INSPECT, PAGES])
@pytest.mark.parametrize(
    "answer",
    [ClientError("?client_secret=app-secret"), {"token": "business-token"}],
    ids=["no answer", "odd answer"],
)
async def test_a_failed_exchange_never_quotes_a_secret(
    handler: FacebookOAuthHandler, step: str, answer: object
):
    with fake_facebook() as facebook:
        _signs_in(facebook)
        facebook.on(step, answer)
        with pytest.raises(FacebookUnavailableError) as caught:
            await handler.exchange_code_for_tokens("code", [], None)
    assert "app-secret" not in str(caught.value)
    assert "business-token" not in str(caught.value)
    assert caught.value.__cause__ is None


async def test_a_token_that_does_expire_asks_for_a_reconnect(
    handler: FacebookOAuthHandler,
):
    with fake_facebook() as facebook:
        _signs_in(facebook, expires_at=int(time.time()) + 60)
        credentials = await handler.exchange_code_for_tokens("code", [], None)
    assert handler.needs_refresh(credentials)
    with pytest.raises(OAuthTokenRequestError) as caught:
        await handler.refresh_tokens(credentials)
    assert describe_refresh_failure(caught.value, "facebook").definitive


async def test_there_is_no_way_to_revoke(handler: FacebookOAuthHandler):
    assert await handler.revoke_tokens(TEST_CREDENTIALS) is False
