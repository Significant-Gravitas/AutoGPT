"""Tests for the APNs sender: the off switch, the request and its answers."""

import json
import logging
from collections.abc import Callable
from unittest.mock import AsyncMock

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from backend.notifications.push import apns_sender
from backend.notifications.push.apns_sender import (
    ApnsCredentials,
    LiveActivityPush,
    PushOutcome,
    apns_credentials,
    live_activities_enabled,
    send_live_activity_pushes,
)
from backend.notifications.push.live_activity_feed import MIN_INTERVAL_SECONDS

TOKEN = "ab" * 32


@pytest.fixture(scope="module")
def p8_key() -> str:
    key = ec.generate_private_key(ec.SECP256R1())
    return key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()


@pytest.fixture(autouse=True)
def fresh_state():
    apns_sender._provider_tokens.clear()
    apns_sender._clients.clear()
    apns_sender._log_off_once.cache_clear()
    yield
    apns_sender._provider_tokens.clear()
    apns_sender._clients.clear()


def credentials(p8_key: str, sandbox: bool = False) -> ApnsCredentials:
    return ApnsCredentials(
        key_id="KEY123",
        team_id="TEAM123",
        auth_key=p8_key,
        topic="co.agpt.autogpt.app",
        sandbox=sandbox,
    )


@pytest.fixture
def apns(mocker) -> Callable[..., list[httpx.Request]]:
    def install(handler: Callable[[httpx.Request], httpx.Response]):
        requests: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return handler(request)

        mocker.patch.object(
            apns_sender,
            "_new_client",
            lambda: httpx.AsyncClient(transport=httpx.MockTransport(record)),
        )
        return requests

    return install


@pytest.mark.parametrize("blank", ["apns_auth_key", "apns_key_id", "apns_team_id"])
def test_blank_settings_turn_the_feature_off_and_log_once(mocker, caplog, blank):
    secrets = apns_sender._settings.secrets
    mocker.patch.object(secrets, "apns_auth_key", "key")
    mocker.patch.object(secrets, "apns_key_id", "KEY123")
    mocker.patch.object(secrets, "apns_team_id", "TEAM123")
    mocker.patch.object(secrets, blank, "")

    with caplog.at_level(logging.INFO, logger=apns_sender.__name__):
        assert apns_credentials() is None
        assert apns_credentials() is None
        assert live_activities_enabled() is False

    assert [r.message for r in caplog.records].count(
        "APNs settings are blank: Live Activity pushes are off"
    ) == 1


def test_full_settings_turn_the_feature_on(mocker):
    secrets = apns_sender._settings.secrets
    mocker.patch.object(secrets, "apns_auth_key", "line one\\nline two")
    mocker.patch.object(secrets, "apns_key_id", "KEY123")
    mocker.patch.object(secrets, "apns_team_id", "TEAM123")

    found = apns_credentials()

    assert found is not None
    assert found.auth_key == "line one\nline two"
    assert live_activities_enabled() is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sandbox,host",
    [(False, "api.push.apple.com"), (True, "api.sandbox.push.apple.com")],
)
async def test_sends_a_liveactivity_push(apns, p8_key, sandbox, host):
    requests = apns(lambda request: httpx.Response(200))
    payload = {"aps": {"event": "update", "timestamp": 1, "content-state": {}}}

    outcome = await send_live_activity_pushes(
        credentials(p8_key, sandbox),
        [LiveActivityPush(push_token=TOKEN, payload=payload, priority=5)],
    )

    assert outcome == PushOutcome(delivered=[TOKEN])
    [request] = requests
    assert request.url == f"https://{host}/3/device/{TOKEN}"
    assert request.headers["apns-push-type"] == "liveactivity"
    assert request.headers["apns-topic"] == "co.agpt.autogpt.app.push-type.liveactivity"
    assert request.headers["apns-priority"] == "5"
    assert json.loads(request.content) == payload
    provider_token = request.headers["authorization"].removeprefix("bearer ")
    assert jwt.get_unverified_header(provider_token) == {
        "alg": "ES256",
        "kid": "KEY123",
        "typ": "JWT",
    }
    assert jwt.decode(provider_token, options={"verify_signature": False})["iss"] == (
        "TEAM123"
    )


@pytest.mark.asyncio
async def test_reports_gone_tokens_and_keeps_the_rest(apns, p8_key):
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("aa" * 32):
            return httpx.Response(410, json={"reason": "Unregistered"})
        if request.url.path.endswith("cc" * 32):
            return httpx.Response(429, json={"reason": "TooManyRequests"})
        return httpx.Response(200)

    apns(answer)
    pushes = [
        LiveActivityPush(push_token=token * 32, payload={}, priority=10)
        for token in ("aa", "bb", "cc")
    ]

    outcome = await send_live_activity_pushes(credentials(p8_key), pushes)

    assert outcome == PushOutcome(
        delivered=["bb" * 32], gone=["aa" * 32], busy=["cc" * 32]
    )


@pytest.mark.asyncio
async def test_keeps_one_connection_for_many_pushes(mocker, p8_key):
    opened: list[httpx.AsyncClient] = []

    def new_client() -> httpx.AsyncClient:
        client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200))
        )
        opened.append(client)
        return client

    mocker.patch.object(apns_sender, "_new_client", new_client)
    push = LiveActivityPush(push_token=TOKEN, payload={}, priority=5)

    await send_live_activity_pushes(credentials(p8_key), [push, push])
    await send_live_activity_pushes(credentials(p8_key), [push])

    assert len(opened) == 1


def test_keeps_an_idle_connection_open_between_feed_pushes(mocker):
    """httpx drops an idle connection after 5 s, the gap between two feed
    pushes, so the client is built to hold one much longer."""
    client = mocker.patch.object(apns_sender.httpx, "AsyncClient")

    apns_sender._new_client()

    limits = client.call_args.kwargs["limits"]
    assert limits.keepalive_expiry > 10 * MIN_INTERVAL_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "busy",
    [
        lambda: httpx.Response(429, json={"reason": "TooManyRequests"}),
        lambda: httpx.Response(503, json={"reason": "ServiceUnavailable"}),
        lambda: httpx.ConnectError("dropped"),
    ],
)
async def test_retries_a_push_apple_could_not_take(mocker, apns, p8_key, busy):
    sleep = mocker.patch.object(apns_sender, "sleep", new_callable=AsyncMock)
    answers = iter([busy, busy, lambda: httpx.Response(200)])

    def answer(request: httpx.Request) -> httpx.Response:
        found = next(answers)()
        if isinstance(found, Exception):
            raise found
        return found

    requests = apns(answer)
    push = LiveActivityPush(push_token=TOKEN, payload={}, priority=10)

    outcome = await send_live_activity_pushes(credentials(p8_key), [push], retry=True)

    assert outcome == PushOutcome(delivered=[TOKEN])
    assert len(requests) == 3
    assert [call.args[0] for call in sleep.await_args_list] == list(
        apns_sender.RETRY_DELAYS_SECONDS
    )


@pytest.mark.asyncio
async def test_gives_up_on_a_busy_push_after_the_retries(mocker, apns, p8_key):
    mocker.patch.object(apns_sender, "sleep", new_callable=AsyncMock)
    requests = apns(lambda request: httpx.Response(500, json={"reason": "Internal"}))
    push = LiveActivityPush(push_token=TOKEN, payload={}, priority=10)

    outcome = await send_live_activity_pushes(credentials(p8_key), [push], retry=True)

    # Neither taken nor gone: the caller keeps the activity.
    assert outcome == PushOutcome(busy=[TOKEN])
    assert len(requests) == 1 + len(apns_sender.RETRY_DELAYS_SECONDS)


@pytest.mark.asyncio
async def test_sends_once_without_retry(apns, p8_key):
    requests = apns(lambda request: httpx.Response(429, json={"reason": "Busy"}))
    push = LiveActivityPush(push_token=TOKEN, payload={}, priority=5)

    outcome = await send_live_activity_pushes(credentials(p8_key), [push])

    assert outcome == PushOutcome(busy=[TOKEN])
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_signs_once_and_signs_again_after_apple_expires_it(apns, p8_key):
    answers = iter(
        [httpx.Response(403, json={"reason": "ExpiredProviderToken"})]
        + [httpx.Response(200)] * 3
    )
    requests = apns(lambda request: next(answers))
    push = LiveActivityPush(push_token=TOKEN, payload={}, priority=5)

    first = await send_live_activity_pushes(credentials(p8_key), [push])
    await send_live_activity_pushes(credentials(p8_key), [push])
    await send_live_activity_pushes(credentials(p8_key), [push])

    # The refused push went again at once, under a new signature.
    assert first == PushOutcome(delivered=[TOKEN])
    assert len(requests) == 4
    signatures = [request.headers["authorization"] for request in requests]
    assert signatures[0] != signatures[1]
    assert signatures[1] == signatures[2] == signatures[3]
