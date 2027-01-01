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
)
from backend.blocks.instagram._oauth import SCOPES, InstagramOAuthHandler
from backend.integrations.oauth.base import SignInAdvice
from backend.integrations.oauth.refresh_failure import (
    OAuthTokenRequestError,
    describe_refresh_failure,
)
from backend.util.request import HTTPServerError

EXCHANGE = "GET /oauth/access_token"
INSPECT = "GET /debug_token"
ACCOUNTS = "GET /me/assigned_instagram_accounts"
CALLBACK = "https://app.example/auth/integrations/oauth_callback"

SHOP = {"id": "17841400000000001", "username": "mapleflorist"}
CAFE = {"id": "17841400000000002", "username": "maple.cafe"}


@pytest.fixture
def handler(monkeypatch: pytest.MonkeyPatch) -> InstagramOAuthHandler:
    monkeypatch.setenv("INSTAGRAM_CONFIG_ID", "config-1")
    return InstagramOAuthHandler("app-id", "app-secret", CALLBACK)


def _signs_in(
    instagram: FakeInstagram,
    accounts: Any = (SHOP,),
    scopes: Any = (*SCOPES, "ads_read", "public_profile"),
    expires_at: int = 0,
) -> None:
    instagram.on(EXCHANGE, {"access_token": "business-token", "token_type": "bearer"})
    details = {"is_valid": True, "scopes": list(scopes), "expires_at": expires_at}
    instagram.on(INSPECT, {"data": details})
    instagram.on(ACCOUNTS, {"data": list(accounts)})


@pytest.mark.parametrize("scopes", [[], ["instagram_manage_messages"]])
def test_the_configuration_decides_the_permissions(
    handler: InstagramOAuthHandler, scopes: list[str]
):
    parts = urlsplit(handler.get_login_url(scopes, "state-123", None))
    assert f"{parts.scheme}://{parts.netloc}{parts.path}" == (
        "https://www.facebook.com/dialog/oauth"
    )
    assert parse_qs(parts.query) == {
        "client_id": ["app-id"],
        "config_id": ["config-1"],
        "redirect_uri": [CALLBACK],
        "response_type": ["code"],
        "override_default_response_type": ["true"],
        "display": ["popup"],
        "prompt": ["login"],
        "state": ["state-123"],
    }


async def test_a_code_becomes_a_connection_that_does_not_expire(
    handler: InstagramOAuthHandler,
):
    with fake_instagram() as instagram:
        _signs_in(instagram)
        credentials = await handler.exchange_code_for_tokens("code-1", [], None)

    assert instagram.sent(EXCHANGE)[0]["params"] == {
        "client_id": "app-id",
        "client_secret": "app-secret",
        "redirect_uri": CALLBACK,
        "code": "code-1",
    }
    assert instagram.sent(INSPECT)[0]["params"] == {
        "input_token": "business-token",
        "access_token": "app-id|app-secret",
    }
    [accounts] = instagram.sent(ACCOUNTS)
    assert accounts["headers"] == {"Authorization": "Bearer business-token"}
    assert credentials.provider == "instagram"
    assert credentials.access_token.get_secret_value() == "business-token"
    assert credentials.access_token_expires_at is None
    assert not handler.needs_refresh(credentials)
    assert credentials.scopes == SCOPES
    assert (credentials.title, credentials.username) == ("@mapleflorist", SHOP["id"])
    assert credentials.metadata == {"accounts": [SHOP]}


async def test_the_connection_keeps_only_what_the_person_allowed(
    handler: InstagramOAuthHandler,
):
    with fake_instagram() as instagram:
        _signs_in(instagram, scopes=["ads_read", SCOPES[0]])
        credentials = await handler.exchange_code_for_tokens("code", SCOPES, None)
    assert credentials.scopes == [SCOPES[0]]


async def test_one_sign_in_can_share_several_accounts(handler: InstagramOAuthHandler):
    more = [{"id": str(n), "username": f"maple{n}"} for n in (3, 4)]
    with fake_instagram() as instagram:
        _signs_in(instagram)
        paging = {"cursors": {"after": "p2"}, "next": "https://x/?access_token=secret"}
        instagram.on(ACCOUNTS, {"data": [CAFE, SHOP], "paging": paging}, {"data": more})
        credentials = await handler.exchange_code_for_tokens("code", [], None)
    assert credentials.title == "@maple.cafe, @mapleflorist, @maple3 and 1 more"
    assert credentials.metadata == {"accounts": [CAFE, SHOP, *more]}
    assert instagram.sent(ACCOUNTS)[1]["params"]["after"] == "p2"


async def test_the_same_accounts_are_one_connection_in_any_order(
    handler: InstagramOAuthHandler,
):
    names = []
    for accounts in ([SHOP, CAFE], [CAFE, SHOP], [CAFE]):
        with fake_instagram() as instagram:
            _signs_in(instagram, accounts)
            credentials = await handler.exchange_code_for_tokens("code", [], None)
        names.append(credentials.username)
    assert names[0] == names[1]
    assert names[2] != names[0]


async def test_sharing_no_account_says_what_to_do(handler: InstagramOAuthHandler):
    with fake_instagram() as instagram:
        _signs_in(instagram, accounts=[])
        with pytest.raises(SignInAdvice, match="No Instagram account was shared"):
            await handler.exchange_code_for_tokens("code", [], None)


async def test_a_used_code_is_refused_in_metas_words(handler: InstagramOAuthHandler):
    message = "This authorization code has been used."
    with fake_instagram() as instagram:
        instagram.on(EXCHANGE, refusal(100, 36009, message=message))
        with pytest.raises(InstagramError, match=message):
            await handler.exchange_code_for_tokens("code", [], None)


@pytest.mark.parametrize("step", [EXCHANGE, INSPECT, ACCOUNTS])
@pytest.mark.parametrize(
    "answer",
    [ClientError("?client_secret=app-secret"), {"token": "business-token"}],
)
async def test_a_failed_exchange_never_quotes_a_secret(
    handler: InstagramOAuthHandler, step: str, answer: object
):
    with fake_instagram() as instagram:
        _signs_in(instagram)
        instagram.on(step, answer)
        with pytest.raises(HTTPServerError) as caught:
            await handler.exchange_code_for_tokens("code", [], None)
    assert "app-secret" not in str(caught.value)
    assert "business-token" not in str(caught.value)
    assert caught.value.__cause__ is None


async def test_a_token_that_does_expire_asks_for_a_reconnect(
    handler: InstagramOAuthHandler,
):
    with fake_instagram() as instagram:
        _signs_in(instagram, expires_at=int(time.time()) + 60)
        credentials = await handler.exchange_code_for_tokens("code", [], None)
    assert handler.needs_refresh(credentials)
    with pytest.raises(OAuthTokenRequestError) as caught:
        await handler.refresh_tokens(credentials)
    assert describe_refresh_failure(caught.value, "instagram").definitive


async def test_there_is_no_way_to_revoke(handler: InstagramOAuthHandler):
    assert await handler.revoke_tokens(TEST_CREDENTIALS) is False
