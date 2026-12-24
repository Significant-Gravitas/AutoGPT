"""A verified client that registers itself, such as Antigravity's Remote Agents,
does it from its own servers, for many people behind few addresses. A
registration whose redirect URIs are all one such client's callbacks
(OAUTH_VERIFIED_CALLBACK_CLIENTS) skips the 10-an-hour-per-address limit and
the shared one, and counts against its own: 100 an hour per address and 500
per client. Anything short of exact callbacks keeps the ordinary limits. The
consent page names such a registration by the client's own name, verified."""

import logging
import secrets
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from prisma.enums import APIKeyPermission
from prisma.models import OAuthApplication as PrismaOAuthApplication

from backend.api.external.v2.mcp_oauth_test_helpers import own_address
from backend.api.features import oauth_client_policy, oauth_registration
from backend.api.features.oauth_registration import _client_address
from backend.api.rest_api import app
from backend.api.utils import rate_limit
from backend.data.user import get_or_create_user_with_status

USER_ID = "4d0f3c1e-8a52-4b6e-9f7d-2c1a5e8b3f60"
ANTIGRAVITY = "Google Antigravity"
CALLBACK = "https://antigravity.google.com/oauth/callback"
OTHER_CALLBACK = "https://antigravity.google/oauth/remote-callback"
MUSE_CALLBACK = "https://muse.ai/api/hatch/oauth/callback"
LOOPBACK = "http://localhost:8765/callback"


@pytest_asyncio.fixture(loop_scope="session")
async def registered(
    server, monkeypatch: pytest.MonkeyPatch, fresh_registration_limits: None
) -> AsyncGenerator[list[str], None]:
    """The client IDs a test registers, deleted after it. Registration is on,
    and the clock stays mid-hour, so every count lands in one hour."""
    await get_or_create_user_with_status(
        {"sub": USER_ID, "email": "oauth-verified-registration-test@example.com"}
    )
    # Put back, not removed: the session's server fixture sets its own.
    monkeypatch.setitem(app.dependency_overrides, get_user_id, lambda: USER_ID)
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", True
    )
    monkeypatch.setattr(rate_limit, "datetime", _MidHour)
    client_ids: list[str] = []
    yield client_ids
    await PrismaOAuthApplication.prisma().delete_many(
        where={"clientId": {"in": client_ids}}
    )


@pytest.fixture
def two_verified_clients(monkeypatch: pytest.MonkeyPatch) -> None:
    """Antigravity with two callbacks on two hosts, and a second client."""
    monkeypatch.setattr(
        oauth_client_policy.settings.config,
        "oauth_verified_callback_clients",
        {ANTIGRAVITY: [CALLBACK, OTHER_CALLBACK], "Muse": [MUSE_CALLBACK]},
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_verified_client_registers_past_the_per_address_cap(
    registered: list[str],
):
    address = own_address()
    for _ in range(oauth_registration._per_ip_limiter.max_requests + 1):
        response = await _register(registered, address, [CALLBACK])
        assert response.status_code == 201, response.text

    # That address's ordinary registrations weren't counted either.
    ordinary = await _register(registered, address, [LOOPBACK])
    assert ordinary.status_code == 201, ordinary.text


@pytest.mark.asyncio(loop_scope="session")
async def test_one_address_gets_100_verified_registrations_an_hour(
    registered: list[str], caplog: pytest.LogCaptureFixture
):
    address = own_address()
    for _ in range(oauth_registration._verified_ip_limiter.max_requests - 2):
        await oauth_registration._verified_ip_limiter.check(
            _client_address(ANTIGRAVITY, address)
        )

    with caplog.at_level(logging.WARNING, logger=oauth_registration.logger.name):
        ninety_ninth = await _register(registered, address, [CALLBACK])
        hundredth = await _register(registered, address, [CALLBACK])
        refused = await _register(registered, address, [CALLBACK])

    assert ninety_ninth.status_code == 201, ninety_ninth.text
    assert hundredth.status_code == 201, hundredth.text
    assert refused.status_code == 429, refused.text
    assert int(refused.headers["Retry-After"]) > 0
    # Once, on the registration that used the limit up, not on each refusal.
    assert _limit_warnings(caplog) == [
        "Verified registrations redirecting to 'antigravity.google.com' reached "
        f"the per-address limit from {ascii(address)}"
    ]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.usefixtures("two_verified_clients")
async def test_a_full_verified_client_leaves_every_other_client_registering(
    registered: list[str], caplog: pytest.LogCaptureFixture
):
    for _ in range(oauth_registration._verified_client_limiter.max_requests - 1):
        await oauth_registration._verified_client_limiter.check(ANTIGRAVITY)
    address = own_address()

    with caplog.at_level(logging.WARNING, logger=oauth_registration.logger.name):
        last = await _register(registered, address, [CALLBACK])
        # Its two callbacks share the one bucket.
        full = await _register(registered, address, [OTHER_CALLBACK])
        other_verified = await _register(registered, address, [MUSE_CALLBACK])
        ordinary = await _register(registered, address, [LOOPBACK])

    assert last.status_code == 201, last.text
    assert full.status_code == 429, full.text
    assert other_verified.status_code == 201, other_verified.text
    assert ordinary.status_code == 201, ordinary.text
    assert _limit_warnings(caplog) == [
        "Verified registrations redirecting to 'antigravity.google.com' reached "
        "the per-client limit"
    ]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.usefixtures("two_verified_clients")
async def test_one_verified_clients_address_limit_leaves_another_client_registering(
    registered: list[str],
):
    """Two verified clients can share an egress address."""
    address = own_address()
    for _ in range(oauth_registration._verified_ip_limiter.max_requests):
        await oauth_registration._verified_ip_limiter.check(
            _client_address(ANTIGRAVITY, address)
        )

    full = await _register(registered, address, [CALLBACK])
    other_client = await _register(registered, address, [MUSE_CALLBACK])

    assert full.status_code == 429, full.text
    assert other_client.status_code == 201, other_client.text


@pytest.mark.asyncio(loop_scope="session")
async def test_an_address_past_its_limit_spends_nothing_of_the_clients(
    registered: list[str],
):
    """The address is counted first, so its refused retries can't drain the
    bucket every address behind the client shares."""
    address = own_address()
    for _ in range(oauth_registration._verified_ip_limiter.max_requests):
        await oauth_registration._verified_ip_limiter.check(
            _client_address(ANTIGRAVITY, address)
        )
    before = await oauth_registration._verified_client_limiter.check(ANTIGRAVITY)

    for _ in range(3):
        refused = await _register(registered, address, [CALLBACK])
        assert refused.status_code == 429, refused.text
    after = await oauth_registration._verified_client_limiter.check(ANTIGRAVITY)

    assert before is not None and after is not None
    # Only the two checks made here counted.
    assert before.remaining - after.remaining == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_a_client_taken_off_the_list_stops_being_vouched_for_at_once(
    registered: list[str], monkeypatch: pytest.MonkeyPatch
):
    response = await _register(
        registered, own_address(), [CALLBACK], client_name="Some app"
    )
    assert response.status_code == 201, response.text
    monkeypatch.setattr(
        oauth_client_policy.settings.config, "oauth_verified_callback_clients", {}
    )

    info = await _app_info(response.json()["client_id"], CALLBACK)

    assert info["name"] == "Some app"
    assert info["verified"] is False


@pytest.mark.asyncio(loop_scope="session")
async def test_a_malformed_redirect_uri_is_refused_not_a_server_error(
    registered: list[str],
):
    response = await _register(registered, own_address(), ["http://[::1/callback"])

    assert response.status_code == 400, response.text
    assert response.json()["error"] == "invalid_redirect_uri"


@pytest.mark.asyncio(loop_scope="session")
async def test_an_app_link_is_logged_by_its_scheme_alone(
    registered: list[str], caplog: pytest.LogCaptureFixture
):
    with caplog.at_level(logging.INFO, logger=oauth_registration.logger.name):
        response = await _register(
            registered, own_address(), ["com.example.app:/oauth/callback?ref=abc123"]
        )

    assert response.status_code == 201, response.text
    lines = [
        r.getMessage() for r in caplog.records if "registered itself" in r.getMessage()
    ]
    assert len(lines) == 1
    assert "'com.example.app:'" in lines[0]
    assert "abc123" not in lines[0] and "/oauth/callback" not in lines[0]


@pytest.mark.asyncio(loop_scope="session")
async def test_verified_registrations_never_touch_the_shared_limit(
    registered: list[str],
):
    for _ in range(oauth_registration._overall_limiter.max_requests):
        await oauth_registration._overall_limiter.check("all")
    address = own_address()

    verified = await _register(registered, address, [CALLBACK])
    ordinary = await _register(registered, address, [LOOPBACK])

    assert verified.status_code == 201, verified.text
    assert ordinary.status_code == 429, ordinary.text


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "redirect_uris",
    [
        [CALLBACK, LOOPBACK],
        [CALLBACK, MUSE_CALLBACK],
        ["https://antigravity.google.com/oauth/other"],
        [f"{CALLBACK}/"],
        ["https://x.antigravity.google.com/oauth/callback"],
        ["http://antigravity.google.com/oauth/callback"],
    ],
    ids=["mixed", "two clients", "another path", "slash", "subdomain", "http"],
)
@pytest.mark.usefixtures("two_verified_clients")
async def test_anything_short_of_one_clients_callbacks_keeps_the_per_address_cap(
    registered: list[str], redirect_uris: list[str]
):
    address = own_address()
    for _ in range(oauth_registration._per_ip_limiter.max_requests):
        await oauth_registration._per_ip_limiter.check(address)

    response = await _register(registered, address, redirect_uris)

    assert response.status_code == 429, response.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_refused_verified_registration_still_counts(registered: list[str]):
    """A valid one is as easy to send, so counting only those wouldn't bound a
    caller any better."""
    address = own_address()
    for _ in range(oauth_registration._verified_ip_limiter.max_requests - 1):
        await oauth_registration._verified_ip_limiter.check(
            _client_address(ANTIGRAVITY, address)
        )

    bad = await _register(
        registered, address, [CALLBACK], token_endpoint_auth_method="client_secret_post"
    )
    good = await _register(registered, address, [CALLBACK])

    assert bad.status_code == 400, bad.text
    assert good.status_code == 429, good.text


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "limiter", ["_verified_ip_limiter", "_verified_client_limiter"]
)
async def test_a_verified_registration_that_cannot_be_counted_is_refused(
    registered: list[str], monkeypatch: pytest.MonkeyPatch, limiter: str
):
    monkeypatch.setattr(getattr(oauth_registration, limiter), "_count", _fail)
    name = f"Uncounted {uuid.uuid4().hex[:8]}"

    response = await _register(registered, own_address(), [CALLBACK], client_name=name)
    stored = await PrismaOAuthApplication.prisma().count(where={"name": name})

    assert response.status_code == 503, response.text
    assert stored == 0


@pytest.mark.asyncio(loop_scope="session")
async def test_the_consent_page_names_a_verified_registration_after_the_client(
    registered: list[str],
):
    """The registrant's own name never shows over the Verified mark."""
    response = await _register(
        registered, own_address(), [CALLBACK], client_name="Muse"
    )
    assert response.status_code == 201, response.text

    info = await _app_info(response.json()["client_id"], CALLBACK)

    assert info["name"] == ANTIGRAVITY
    assert info["client_host"] == "antigravity.google.com"
    assert info["verified"] is True
    assert info["self_registered"] is True


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.usefixtures("two_verified_clients")
async def test_the_shown_host_is_the_callback_the_sign_in_returns_to(
    registered: list[str],
):
    response = await _register(registered, own_address(), [CALLBACK, OTHER_CALLBACK])
    assert response.status_code == 201, response.text
    client_id = response.json()["client_id"]

    first = await _app_info(client_id, CALLBACK)
    second = await _app_info(client_id, OTHER_CALLBACK)

    assert first["client_host"] == "antigravity.google.com"
    assert second["client_host"] == "antigravity.google"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.usefixtures("two_verified_clients")
@pytest.mark.parametrize(
    "redirect_uris",
    [["https://antigravity.google.com/oauth/other"], [CALLBACK, MUSE_CALLBACK]],
    ids=["another path", "two clients"],
)
async def test_any_other_registration_stays_unverified_under_its_own_name(
    registered: list[str], redirect_uris: list[str]
):
    response = await _register(
        registered, own_address(), redirect_uris, client_name="Some app"
    )
    assert response.status_code == 201, response.text

    info = await _app_info(response.json()["client_id"], redirect_uris[0])

    assert info["name"] == "Some app"
    assert info["client_host"] is None
    assert info["verified"] is False


@pytest.mark.asyncio(loop_scope="session")
async def test_an_app_with_an_owner_isnt_verified_by_its_callbacks(
    registered: list[str],
):
    """Its owner registered it here: nobody vouches for it but them."""
    owned = await PrismaOAuthApplication.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "name": "Owned app",
            "clientId": f"test_client_{secrets.token_urlsafe(8)}",
            "redirectUris": [CALLBACK],
            "scopes": [APIKeyPermission.READ_LIBRARY],
            "ownerId": USER_ID,
        }
    )
    registered.append(owned.clientId)

    info = await _app_info(owned.clientId, CALLBACK)

    assert info["name"] == "Owned app"
    assert info["client_host"] is None
    assert info["verified"] is False


async def _register(
    registered: list[str], address: str, redirect_uris: list[str], **metadata: Any
) -> httpx.Response:
    """Register from `address`, keeping the client ID for the cleanup."""
    transport = httpx.ASGITransport(app=app, client=(address, 1234))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://test"
    ) as http_client:
        response = await http_client.post(
            "/api/oauth/register",
            json={"redirect_uris": redirect_uris, **metadata},
        )
    if response.status_code == 201:
        registered.append(response.json()["client_id"])
    return response


async def _app_info(client_id: str, redirect_uri: str) -> dict[str, Any]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as http_client:
        response = await http_client.get(
            f"/api/oauth/app/{client_id}", params={"redirect_uri": redirect_uri}
        )
    assert response.status_code == 200, response.text
    return response.json()


def _limit_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.WARNING and "reached the" in record.getMessage()
    ]


class _MidHour(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 1, 1, 12, 30, tzinfo=UTC).astimezone(tz)


async def _fail(*_: object, **__: object) -> None:
    raise RuntimeError("database unavailable")


def test_a_client_and_address_make_one_key_whatever_their_colons():
    assert _client_address("Client", "2600:2606:4700::1") != _client_address(
        "Client:2600", "2606:4700::1"
    )
