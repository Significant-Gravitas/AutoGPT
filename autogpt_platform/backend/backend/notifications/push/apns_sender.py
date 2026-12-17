"""Live Activity pushes straight to APNs, over HTTP/2 with token (.p8) auth.

Expo's push service carries notifications but not ActivityKit updates, so
these go to Apple directly. With any APNs setting blank the feature is off:
nothing is sent, and the first attempt says so once in the log.
"""

import logging
import time
from functools import cache
from typing import Any, Literal

import httpx
import jwt
from pydantic import BaseModel

from backend.util.settings import Settings

logger = logging.getLogger(__name__)

_settings = Settings()

APNS_HOST = "https://api.push.apple.com"
APNS_SANDBOX_HOST = "https://api.sandbox.push.apple.com"
HTTP_TIMEOUT_SECONDS = 10.0
# Apple takes a provider token for an hour and refuses a new one more often
# than every 20 minutes, so one is kept for 50.
TOKEN_LIFETIME_SECONDS = 50 * 60
# Answers that mean the token will never reach a phone again.
_GONE_REASONS = frozenset({"BadDeviceToken", "Unregistered", "DeviceTokenNotForTopic"})


class ApnsCredentials(BaseModel):
    key_id: str
    team_id: str
    auth_key: str
    topic: str
    sandbox: bool


class LiveActivityPush(BaseModel):
    push_token: str
    payload: dict[str, Any]
    # 10 shows at once and spends Apple's budget; 5 may wait for a good moment.
    priority: Literal[5, 10]


class _ProviderToken(BaseModel):
    value: str
    issued_at: float


_provider_tokens: dict[str, _ProviderToken] = {}


def live_activities_enabled() -> bool:
    """Whether the server can push to Live Activities; the app starts none otherwise."""
    return apns_credentials() is not None


def apns_credentials() -> ApnsCredentials | None:
    """The APNs settings, or None when any is blank and the feature is off."""
    secrets = _settings.secrets
    config = _settings.config
    if not (
        secrets.apns_auth_key
        and secrets.apns_key_id
        and secrets.apns_team_id
        and config.apns_topic
    ):
        _log_off_once()
        return None
    return ApnsCredentials(
        key_id=secrets.apns_key_id,
        team_id=secrets.apns_team_id,
        # An env file holds the .p8 on one line, with "\n" for its breaks.
        auth_key=secrets.apns_auth_key.replace("\\n", "\n"),
        topic=config.apns_topic,
        sandbox=config.apns_use_sandbox,
    )


@cache
def _log_off_once() -> None:
    logger.info("APNs settings are blank: Live Activity pushes are off")


async def send_live_activity_pushes(
    credentials: ApnsCredentials, pushes: list[LiveActivityPush]
) -> list[str]:
    """Send each push; returns the push tokens APNs says are gone. Logs only
    statuses and Apple's reasons: tokens and text stay out of the log."""
    if not pushes:
        return []
    host = APNS_SANDBOX_HOST if credentials.sandbox else APNS_HOST
    headers = {
        "authorization": f"bearer {_provider_token(credentials)}",
        "apns-topic": f"{credentials.topic}.push-type.liveactivity",
        "apns-push-type": "liveactivity",
    }
    gone: list[str] = []
    async with _new_client() as client:
        for push in pushes:
            reason = await _send_one(client, host, headers, push)
            if reason in _GONE_REASONS:
                gone.append(push.push_token)
            elif reason == "ExpiredProviderToken":
                _provider_tokens.pop(credentials.key_id, None)
    return gone


def _new_client() -> httpx.AsyncClient:
    # APNs speaks HTTP/2 only.
    return httpx.AsyncClient(http2=True, timeout=HTTP_TIMEOUT_SECONDS)


async def _send_one(
    client: httpx.AsyncClient,
    host: str,
    headers: dict[str, str],
    push: LiveActivityPush,
) -> str | None:
    """Apple's reason for refusing the push, or None when it took it."""
    try:
        response = await client.post(
            f"{host}/3/device/{push.push_token}",
            json=push.payload,
            headers={**headers, "apns-priority": str(push.priority)},
        )
    except httpx.HTTPError as e:
        logger.warning(f"APNs request failed: {type(e).__name__}")
        return None
    if response.is_success:
        return None
    reason = _reason(response)
    logger.warning(
        f"APNs refused a Live Activity push: {response.status_code} {reason}"
    )
    return reason


def _reason(response: httpx.Response) -> str:
    try:
        return str(_ApnsError.model_validate_json(response.content).reason)
    except ValueError:
        return "unknown"


class _ApnsError(BaseModel):
    reason: str = "unknown"


def _provider_token(credentials: ApnsCredentials) -> str:
    """The signed JWT Apple asks for, made again once it is 50 minutes old."""
    now = time.time()
    cached = _provider_tokens.get(credentials.key_id)
    if cached and now - cached.issued_at < TOKEN_LIFETIME_SECONDS:
        return cached.value
    value = jwt.encode(
        {"iss": credentials.team_id, "iat": int(now)},
        credentials.auth_key,
        algorithm="ES256",
        headers={"kid": credentials.key_id},
    )
    _provider_tokens[credentials.key_id] = _ProviderToken(value=value, issued_at=now)
    return value
