"""Tests for mobile push delivery through Expo and the receipt check."""

import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from unittest.mock import AsyncMock, MagicMock, call

import httpx
import pytest
from fakeredis.aioredis import FakeRedis

from backend.data.mobile_push_device import MobilePushDeviceDTO
from backend.notifications.push import expo_sender
from backend.notifications.push.compose import BODY_LIMIT
from backend.notifications.push.models import PushMessage

USER_ID = "user-1"
ACCESS_TOKEN = "expo-access-token"


def _device(index: int = 0, show_previews: bool = True) -> MobilePushDeviceDTO:
    return MobilePushDeviceDTO(
        id=f"device-{index}",
        user_id=USER_ID,
        expo_push_token=f"ExponentPushToken[token-{index}]",
        platform="ios",
        show_previews=show_previews,
    )


def _message(**overrides: object) -> PushMessage:
    fields: dict[str, object] = {
        "kind": "reply",
        "title": "Otto",
        "body": "Your report is ready",
        "private_body": "Otto replied",
        "href": "/copilot?sessionId=s1",
        "category": "reply",
    }
    return PushMessage.model_validate(fields | overrides)


def _ok_tickets(request: httpx.Request) -> httpx.Response:
    sent = json.loads(request.content)
    return httpx.Response(
        200,
        json={"data": [{"status": "ok", "id": f"ticket-{m['to']}"} for m in sent]},
    )


@pytest.fixture
def access_token(mocker) -> None:
    mocker.patch.object(
        expo_sender._settings.secrets, "expo_push_access_token", ACCESS_TOKEN
    )


@pytest.fixture
def db(mocker) -> MagicMock:
    client = MagicMock()
    client.get_deliverable_mobile_push_devices = AsyncMock(return_value=[_device()])
    client.delete_mobile_push_devices_by_token = AsyncMock(return_value=0)
    mocker.patch.object(
        expo_sender, "get_database_manager_async_client", return_value=client
    )
    return client


@pytest.fixture
async def redis(mocker) -> AsyncIterator[FakeRedis]:
    async with FakeRedis(decode_responses=True) as fake:
        mocker.patch.object(
            expo_sender, "get_redis_async", AsyncMock(return_value=fake)
        )
        yield fake


@pytest.fixture
def wait(mocker) -> AsyncMock:
    return mocker.patch.object(expo_sender, "sleep", AsyncMock())


@pytest.fixture
def expo(mocker) -> Callable[..., list[httpx.Request]]:
    """Answers Expo's requests with ``handler``; returns the requests made."""

    def install(
        handler: Callable[[httpx.Request], httpx.Response],
    ) -> list[httpx.Request]:
        requests: list[httpx.Request] = []

        def record(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return handler(request)

        mocker.patch.object(
            expo_sender,
            "_new_client",
            lambda: httpx.AsyncClient(transport=httpx.MockTransport(record)),
        )
        return requests

    return install


def _sent(request: httpx.Request) -> list[dict]:
    return json.loads(request.content)


async def test_nothing_is_sent_without_an_access_token(mocker, db, redis, expo):
    mocker.patch.object(expo_sender._settings.secrets, "expo_push_access_token", "")
    requests = expo(_ok_tickets)

    assert await expo_sender.send_to_user(USER_ID, _message()) == 0

    assert requests == []
    db.get_deliverable_mobile_push_devices.assert_not_called()


async def test_previews_off_sends_the_private_body(access_token, db, redis, expo):
    db.get_deliverable_mobile_push_devices.return_value = [
        _device(0, show_previews=True),
        _device(1, show_previews=False),
    ]
    requests = expo(_ok_tickets)

    assert await expo_sender.send_to_user(USER_ID, _message()) == 2

    [request] = requests
    assert request.url == expo_sender.EXPO_SEND_URL
    assert request.headers["Authorization"] == f"Bearer {ACCESS_TOKEN}"
    shown, hidden = _sent(request)
    assert shown["body"] == "Your report is ready"
    assert hidden["body"] == "Otto replied"
    assert hidden == {
        "to": "ExponentPushToken[token-1]",
        "title": "Otto",
        "body": "Otto replied",
        "data": {"kind": "reply", "href": "/copilot?sessionId=s1", "account": USER_ID},
        "categoryId": "reply",
        "channelId": "reply",
        "sound": "default",
        "priority": "high",
    }


async def test_time_sensitive_and_grouping_fields_reach_expo(
    access_token, db, redis, expo
):
    requests = expo(_ok_tickets)
    message = _message(
        kind="approval",
        category="needs_you",
        thread_id="thread-1",
        collapse_id="cause-1",
        badge=3,
        time_sensitive=True,
    )

    await expo_sender.send_to_user(USER_ID, message)

    [sent] = _sent(requests[0])
    assert sent["categoryId"] == "needs_you"
    assert sent["channelId"] == "needs_you"
    assert sent["threadId"] == "thread-1"
    assert sent["collapseId"] == "cause-1"
    assert sent["badge"] == 3
    assert sent["interruptionLevel"] == "time-sensitive"


async def test_ticket_logs_name_the_device_not_its_token(
    access_token, db, redis, expo, caplog
):
    db.get_deliverable_mobile_push_devices.return_value = [_device(0), _device(1)]
    expo(
        lambda _: httpx.Response(
            200,
            json={
                "data": [
                    {"status": "error", "details": {"error": "DeviceNotRegistered"}},
                    {"status": "error", "details": {"error": "MessageRateExceeded"}},
                ]
            },
        )
    )

    with caplog.at_level(logging.INFO, logger=expo_sender.__name__):
        await expo_sender.send_to_user(USER_ID, _message())

    lines = [record.getMessage() for record in caplog.records]
    assert any("device-0" in line for line in lines)
    assert any("device-1" in line for line in lines)
    assert not any("ExponentPushToken" in line for line in lines)


async def test_a_dead_token_in_the_ticket_is_removed(access_token, db, redis, expo):
    db.get_deliverable_mobile_push_devices.return_value = [_device(0), _device(1)]
    expo(
        lambda _: httpx.Response(
            200,
            json={
                "data": [
                    {"status": "ok", "id": "ticket-a"},
                    {
                        "status": "error",
                        "message": "not a valid token",
                        "details": {"error": "DeviceNotRegistered"},
                    },
                ]
            },
        )
    )

    assert await expo_sender.send_to_user(USER_ID, _message()) == 1

    [dead] = db.delete_mobile_push_devices_by_token.await_args.args[0]
    assert dead.expo_push_token == "ExponentPushToken[token-1]"
    assert abs(dead.sent_at.timestamp() - time.time()) < 60
    assert await redis.zrange(expo_sender.TICKETS_KEY, 0, -1) == [
        "ticket-a|ExponentPushToken[token-0]"
    ]


async def test_a_429_is_retried_then_given_up_without_raising(
    access_token, db, redis, expo, wait
):
    requests = expo(lambda _: httpx.Response(429, json={"errors": []}))

    assert await expo_sender.send_to_user(USER_ID, _message()) == 0

    assert len(requests) == 3
    assert wait.await_args_list == [call(1), call(4)]
    assert await redis.zcard(expo_sender.TICKETS_KEY) == 0


async def test_a_timeout_does_not_raise(access_token, db, redis, expo, wait):
    def time_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    expo(time_out)

    assert await expo_sender.send_to_user(USER_ID, _message()) == 0


async def test_105_devices_go_out_as_two_requests(access_token, db, redis, expo):
    db.get_deliverable_mobile_push_devices.return_value = [
        _device(i) for i in range(105)
    ]
    requests = expo(_ok_tickets)

    assert await expo_sender.send_to_user(USER_ID, _message()) == 105

    assert [len(_sent(r)) for r in requests] == [100, 5]


async def test_a_payload_over_4096_bytes_is_not_possible():
    message = _message(
        title="😀" * 300,
        body="😀" * BODY_LIMIT,
        private_body="😀" * BODY_LIMIT,
        href="/copilot?sessionId=" + "a" * 36,
        thread_id="a" * 36,
        collapse_id="a" * 64,
        badge=999,
        time_sensitive=True,
    )

    expo_message = expo_sender.to_expo_message(message, _device(), USER_ID)

    assert len(expo_message["title"]) == 120
    assert len(json.dumps(expo_message, ensure_ascii=False).encode()) < 4096
    assert len(json.dumps(expo_message).encode()) < 4096


async def test_receipts_remove_dead_tokens_and_keep_unanswered_tickets(
    access_token, db, redis, expo
):
    now = time.time()
    await redis.zadd(
        expo_sender.TICKETS_KEY,
        {
            "ok-ticket|ExponentPushToken[alive]": now - 20 * 60,
            "dead-ticket|ExponentPushToken[dead]": now - 30 * 60,
            "pending-ticket|ExponentPushToken[pending]": now - 16 * 60,
            "fresh-ticket|ExponentPushToken[fresh]": now - 5 * 60,
            "stale-ticket|ExponentPushToken[stale]": now - 25 * 3600,
        },
    )
    db.delete_mobile_push_devices_by_token.return_value = 1
    requests = expo(
        lambda _: httpx.Response(
            200,
            json={
                "data": {
                    "ok-ticket": {"status": "ok"},
                    "dead-ticket": {
                        "status": "error",
                        "message": "not registered",
                        "details": {"error": "DeviceNotRegistered"},
                    },
                }
            },
        )
    )

    assert await expo_sender.check_receipts() == 1

    [request] = requests
    assert request.url == expo_sender.EXPO_RECEIPTS_URL
    assert request.headers["Authorization"] == f"Bearer {ACCESS_TOKEN}"
    assert sorted(json.loads(request.content)["ids"]) == [
        "dead-ticket",
        "ok-ticket",
        "pending-ticket",
    ]
    db.delete_mobile_push_devices_by_token.assert_awaited_once()
    [dead] = db.delete_mobile_push_devices_by_token.await_args.args[0]
    assert dead.expo_push_token == "ExponentPushToken[dead]"
    # The time the push went, so a phone registered since keeps its row.
    assert abs(dead.sent_at.timestamp() - (now - 30 * 60)) < 1
    assert await redis.zrange(expo_sender.TICKETS_KEY, 0, -1) == [
        "pending-ticket|ExponentPushToken[pending]",
        "fresh-ticket|ExponentPushToken[fresh]",
    ]


async def test_a_failed_delete_keeps_the_dead_ticket_for_the_next_run(
    access_token, db, redis, expo
):
    member = "dead-ticket|ExponentPushToken[dead]"
    await redis.zadd(expo_sender.TICKETS_KEY, {member: time.time() - 30 * 60})
    db.delete_mobile_push_devices_by_token.side_effect = RuntimeError("db down")
    expo(
        lambda _: httpx.Response(
            200,
            json={
                "data": {
                    "dead-ticket": {
                        "status": "error",
                        "details": {"error": "DeviceNotRegistered"},
                    }
                }
            },
        )
    )

    with pytest.raises(RuntimeError):
        await expo_sender.check_receipts()

    assert await redis.zrange(expo_sender.TICKETS_KEY, 0, -1) == [member]
