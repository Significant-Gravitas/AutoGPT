"""Mobile push delivery through Expo's push service, and the later check of
its delivery receipts that removes phones Apple or Google no longer know."""

import logging
import time
from asyncio import sleep
from datetime import datetime, timedelta, timezone
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from backend.data.mobile_push_device import DeadPushToken, MobilePushDeviceDTO
from backend.data.redis_client import get_redis_async
from backend.notifications.push.models import ExpoReceipts, ExpoTickets, PushMessage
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

Answer = TypeVar("Answer", bound=BaseModel)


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
    sent_at = {
        str(member): datetime.fromtimestamp(float(score), timezone.utc)
        for member, score in await redis.zrangebyscore(
            TICKETS_KEY, "-inf", now - RECEIPT_DELAY.total_seconds(), withscores=True
        )
    }
    members = list(sent_at)
    removed = 0
    db = get_database_manager_async_client()
    async with _new_client() as client:
        for start in range(0, len(members), RECEIPT_CHUNK):
            chunk = members[start : start + RECEIPT_CHUNK]
            checked = await _check_chunk(client, chunk, access_token)
            if checked is None:
                # Kept for the next run, until RECEIPT_MAX_AGE drops them.
                continue
            answered, dead = checked
            if dead:
                removed += await db.delete_mobile_push_devices_by_token(
                    [
                        DeadPushToken(
                            expo_push_token=member.partition("|")[2],
                            sent_at=sent_at[member],
                        )
                        for member in dead
                    ]
                )
            # Only after the phones are gone: a failed delete leaves the
            # tickets for the next run. Receipts Expo has not written yet stay
            # too, until RECEIPT_MAX_AGE drops them.
            if answered:
                await redis.zrem(TICKETS_KEY, *answered)
    if removed:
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
    sent_at = datetime.now(timezone.utc)
    async with _new_client() as client:
        for start in range(0, len(devices), SEND_CHUNK):
            chunk = devices[start : start + SEND_CHUNK]
            payload = [to_expo_message(message, device, user_id) for device in chunk]
            answer = await _post(
                client, EXPO_SEND_URL, payload, access_token, ExpoTickets
            )
            if answer is None:
                continue
            _read_tickets(answer, chunk, accepted, dead_tokens)
    if dead_tokens:
        await db.delete_mobile_push_devices_by_token(
            [DeadPushToken(expo_push_token=t, sent_at=sent_at) for t in dead_tokens]
        )
    if accepted:
        await _remember_tickets(accepted)
    return len(accepted)


def _read_tickets(
    answer: ExpoTickets,
    devices: list[MobilePushDeviceDTO],
    accepted: dict[str, str],
    dead_tokens: list[str],
) -> None:
    """Sort Expo's tickets, which come in the order the messages went, into
    accepted ticket ids (to their token) and tokens Expo says are gone."""
    if len(answer.data) != len(devices):
        logger.warning("Expo push answered without one ticket per message")
        return
    for ticket, device in zip(answer.data, devices):
        token = device.expo_push_token
        if ticket.status == "ok" and ticket.id:
            accepted[ticket.id] = token
        elif ticket.error == DEVICE_NOT_REGISTERED:
            logger.info(f"Expo push token gone, removing device {device.id}")
            dead_tokens.append(token)
        else:
            logger.warning(f"Expo refused push to device {device.id}: {ticket.error}")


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
) -> tuple[list[str], list[str]] | None:
    """The members Expo answered for and those whose receipt says the phone
    is gone, or None when Expo did not answer."""
    members_by_ticket = {member.partition("|")[0]: member for member in members}
    answer = await _post(
        client,
        EXPO_RECEIPTS_URL,
        {"ids": list(members_by_ticket)},
        access_token,
        ExpoReceipts,
    )
    if answer is None:
        return None
    answered: list[str] = []
    dead: list[str] = []
    for ticket_id, receipt in answer.data.items():
        member = members_by_ticket.get(ticket_id)
        if member is None:
            continue
        answered.append(member)
        if receipt.error == DEVICE_NOT_REGISTERED:
            dead.append(member)
    return answered, dead


async def _post(
    client: httpx.AsyncClient,
    url: str,
    payload: object,
    access_token: str,
    answer_type: type[Answer],
) -> Answer | None:
    """POST to Expo, retrying a 429 or 5xx after each wait in RETRY_WAITS.

    Returns the answer read as `answer_type`, or None when Expo never accepted
    the request or answered in another shape.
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
            return answer_type.model_validate_json(response.content)
        except ValidationError:
            logger.warning(f"Expo answered {url} in a shape we don't read")
            return None
    return None
