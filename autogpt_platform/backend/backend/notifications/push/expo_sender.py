"""Mobile push delivery through Expo's push service, and the later check of
its delivery receipts that removes phones Apple or Google no longer know."""

import logging
import time
from asyncio import sleep
from datetime import timedelta
from typing import Any

import httpx

from backend.data.mobile_push_device import MobilePushDeviceDTO
from backend.data.redis_client import get_redis_async
from backend.notifications.push.models import PushMessage
from backend.util.clients import get_database_manager_async_client
from backend.util.settings import Settings

logger = logging.getLogger(__name__)

_settings = Settings()

EXPO_SEND_URL = "https://exp.host/--/api/v2/push/send"
EXPO_RECEIPTS_URL = "https://exp.host/--/api/v2/push/getReceipts"
# Sorted set: score = sent time, member = f"{ticket_id}|{token}".
TICKETS_KEY = "push:expo:tickets"
RECEIPT_DELAY = timedelta(minutes=15)
# Expo keeps a receipt for a day; past that there is nothing to ask for.
RECEIPT_MAX_AGE = timedelta(hours=24)

SEND_CHUNK = 100
RECEIPT_CHUNK = 1000
TITLE_LIMIT = 120
HTTP_TIMEOUT_SECONDS = 10.0
# Waits before the second and third attempt after a 429 or 5xx.
RETRY_WAITS = (1, 4)
DEVICE_NOT_REGISTERED = "DeviceNotRegistered"
# Enough of a push token to tell phones apart in logs.
_TOKEN_LOG_CHARS = 24


async def send_to_user(user_id: str, message: PushMessage) -> int:
    """Push `message` to every phone the user can receive on.

    Returns how many phones Expo accepted. Never raises: callers fire it and
    forget it.
    """
    access_token = _settings.secrets.expo_push_access_token
    if not access_token:
        logger.debug("EXPO_PUSH_ACCESS_TOKEN not set, skipping mobile push")
        return 0
    try:
        return await _send(user_id, message, access_token)
    except Exception:
        logger.exception("Mobile push failed")
        return 0


def to_expo_message(
    message: PushMessage, device: MobilePushDeviceDTO, user_id: str
) -> dict[str, Any]:
    """The Expo message for one phone, keeping private text off the lock
    screen when the phone has previews off."""
    expo_message: dict[str, Any] = {
        "to": device.expo_push_token,
        "title": message.title[:TITLE_LIMIT],
        "body": message.body if device.show_previews else message.private_body,
        "data": {"kind": message.kind, "href": message.href, "account": user_id},
        "categoryId": message.category,
        "channelId": message.category,
        "sound": "default",
        "priority": "high",
    }
    if message.thread_id is not None:
        expo_message["threadId"] = message.thread_id
    if message.collapse_id is not None:
        expo_message["collapseId"] = message.collapse_id
    if message.badge is not None:
        expo_message["badge"] = message.badge
    if message.time_sensitive:
        expo_message["interruptionLevel"] = "time-sensitive"
    return expo_message


async def check_receipts() -> int:
    """Ask Expo for the receipts of tickets older than RECEIPT_DELAY and
    remove the phones they report gone. Returns how many phones were removed."""
    access_token = _settings.secrets.expo_push_access_token
    if not access_token:
        return 0
    redis = await get_redis_async()
    now = time.time()
    await redis.zremrangebyscore(
        TICKETS_KEY, "-inf", now - RECEIPT_MAX_AGE.total_seconds()
    )
    # The client decodes responses, so every member is already a str.
    members = [
        str(member)
        for member in await redis.zrangebyscore(
            TICKETS_KEY, "-inf", now - RECEIPT_DELAY.total_seconds()
        )
    ]
    dead_tokens: set[str] = set()
    async with _new_client() as client:
        for start in range(0, len(members), RECEIPT_CHUNK):
            chunk = members[start : start + RECEIPT_CHUNK]
            dead = await _check_chunk(client, chunk, access_token)
            if dead is None:
                # Kept for the next run, until RECEIPT_MAX_AGE drops them.
                continue
            dead_tokens.update(dead)
            await redis.zrem(TICKETS_KEY, *chunk)
    if not dead_tokens:
        return 0
    db = get_database_manager_async_client()
    removed = await db.delete_mobile_push_devices_by_token(sorted(dead_tokens))
    logger.info(f"Expo receipts: removed {removed} unregistered phones")
    return removed


def _new_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=HTTP_TIMEOUT_SECONDS)


async def _send(user_id: str, message: PushMessage, access_token: str) -> int:
    db = get_database_manager_async_client()
    devices = await db.get_deliverable_mobile_push_devices(user_id)
    if not devices:
        return 0
    accepted: dict[str, str] = {}
    dead_tokens: list[str] = []
    async with _new_client() as client:
        for start in range(0, len(devices), SEND_CHUNK):
            chunk = devices[start : start + SEND_CHUNK]
            payload = [to_expo_message(message, device, user_id) for device in chunk]
            answer = await _post(client, EXPO_SEND_URL, payload, access_token)
            if answer is None:
                continue
            _read_tickets(answer, chunk, accepted, dead_tokens)
    if dead_tokens:
        await db.delete_mobile_push_devices_by_token(dead_tokens)
    if accepted:
        await _remember_tickets(accepted)
    return len(accepted)


def _read_tickets(
    answer: dict[str, Any],
    devices: list[MobilePushDeviceDTO],
    accepted: dict[str, str],
    dead_tokens: list[str],
) -> None:
    """Sort Expo's tickets, which come in the order the messages went, into
    accepted ticket ids (to their token) and tokens Expo says are gone."""
    tickets = answer.get("data")
    if not isinstance(tickets, list) or len(tickets) != len(devices):
        logger.warning("Expo push answered without one ticket per message")
        return
    for ticket, device in zip(tickets, devices):
        token = device.expo_push_token
        if ticket.get("status") == "ok" and ticket.get("id"):
            accepted[ticket["id"]] = token
        elif _error_of(ticket) == DEVICE_NOT_REGISTERED:
            logger.info(f"Expo push token gone, removing: {token[:_TOKEN_LOG_CHARS]}")
            dead_tokens.append(token)
        else:
            logger.warning(
                f"Expo refused push to {token[:_TOKEN_LOG_CHARS]}: {_error_of(ticket)}"
            )


async def _remember_tickets(accepted: dict[str, str]) -> None:
    """Keep each accepted ticket so `check_receipts` can ask about it later.
    Losing them only delays removing a dead phone, so a failure is logged."""
    now = time.time()
    try:
        redis = await get_redis_async()
        await redis.zadd(
            TICKETS_KEY,
            {f"{ticket_id}|{token}": now for ticket_id, token in accepted.items()},
        )
    except Exception:
        logger.exception("Could not record Expo push tickets")


async def _check_chunk(
    client: httpx.AsyncClient, members: list[str], access_token: str
) -> list[str] | None:
    """The tokens whose receipt says the phone is gone, or None when Expo
    did not answer."""
    tokens_by_ticket = {
        ticket_id: token
        for ticket_id, _, token in (member.partition("|") for member in members)
    }
    answer = await _post(
        client, EXPO_RECEIPTS_URL, {"ids": list(tokens_by_ticket)}, access_token
    )
    if answer is None:
        return None
    return _dead_tokens_in_receipts(answer, tokens_by_ticket)


def _dead_tokens_in_receipts(
    answer: dict[str, Any], tokens_by_ticket: dict[str, str]
) -> list[str]:
    receipts = answer.get("data")
    if not isinstance(receipts, dict):
        logger.warning("Expo receipts answered without a data object")
        return []
    return [
        tokens_by_ticket[ticket_id]
        for ticket_id, receipt in receipts.items()
        if ticket_id in tokens_by_ticket and _error_of(receipt) == DEVICE_NOT_REGISTERED
    ]


def _error_of(ticket_or_receipt: dict[str, Any]) -> str | None:
    if ticket_or_receipt.get("status") != "error":
        return None
    details = ticket_or_receipt.get("details") or {}
    return details.get("error") or "unknown"


async def _post(
    client: httpx.AsyncClient, url: str, payload: object, access_token: str
) -> dict[str, Any] | None:
    """POST to Expo, retrying a 429 or 5xx after each wait in RETRY_WAITS.

    Returns the decoded answer, or None when Expo never accepted the request.
    Logs only statuses and error types: the token and the text stay out.
    """
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Accept": "application/json",
    }
    for wait in (*RETRY_WAITS, None):
        try:
            response = await client.post(url, json=payload, headers=headers)
        except httpx.HTTPError as e:
            logger.warning(f"Expo request failed: {type(e).__name__}")
            return None
        retryable = response.status_code == 429 or response.status_code >= 500
        if retryable and wait is not None:
            await sleep(wait)
            continue
        if not response.is_success:
            logger.warning(f"Expo request refused with status {response.status_code}")
            return None
        try:
            answer = response.json()
        except ValueError:
            logger.warning("Expo answered with a body that is not JSON")
            return None
        return answer if isinstance(answer, dict) else None
    return None
