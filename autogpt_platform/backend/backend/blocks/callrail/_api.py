"""Client for CallRail's REST API v3.

Reference: https://apidocs.callrail.com/
"""

import random
import re
from asyncio import sleep
from typing import Any, TypeVar

from aiohttp import ClientError, ClientTimeout
from pydantic import BaseModel, ValidationError

from backend.sdk import APIKeyCredentials, Requests
from backend.util.request import (
    HTTPClientError,
    HTTPServerError,
    Response,
    ResponseTooLargeError,
    UnresolvableHostError,
)

API_URL = "https://api.callrail.com/v3"
# https://apidocs.callrail.com/#identifying-your-integration
INTEGRATION_NAME = "autogpt"
TIMEOUT = ClientTimeout(total=60)
MAX_ATTEMPTS = 3
# CallRail counts requests by the hour and the day, so a 429 is not repeated:
# waiting a few seconds would only spend more of the same allowance.
RETRIED_STATUS_CODES = {408, 500, 502, 503, 504}
TRY_LATER = "Try again in a few minutes."
_DETAIL_LIMIT = 200

Reply = TypeVar("Reply", bound=BaseModel)
Params = list[tuple[str, str]]


class CallRailError(HTTPClientError, ValueError):
    """A refusal from CallRail, worded for the user. Keeps the shared HTTP error
    contract, so a 401 still offers a reconnect, and is a ValueError so a block
    run reports it as the user's to fix, not as a platform fault."""


class CallRailUnavailableError(ValueError):
    """CallRail did not answer at all."""


class CallRailAPI:
    def __init__(self, credentials: APIKeyCredentials):
        key = credentials.api_key.get_secret_value().strip()
        # The key travels inside quotation marks in the header.
        if not re.fullmatch(r"[\x21\x23-\x7e]+", key):
            raise CallRailError(_BAD_KEY, 401)
        self._headers = {
            "Authorization": f'Token token="{key}"',
            "Accept": "application/json",
            "Request-From": INTEGRATION_NAME,
        }

    async def get(
        self, model: type[Reply], path: str, params: Params | None = None
    ) -> Reply:
        response = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            response = await self._send("GET", path, params=params)
            if response is not None and response.status not in RETRIED_STATUS_CODES:
                break
            if attempt < MAX_ATTEMPTS:
                await sleep(2 ** (attempt - 1) + random.random())
        content = await self._content(response, _NOT_ALLOWED, TRY_LATER)
        try:
            return model.model_validate_json(content)
        except ValidationError:
            # Validation errors quote the reply, which holds callers' details.
            raise HTTPServerError(
                f"CallRail sent a reply that could not be read. {TRY_LATER}", 502
            ) from None

    async def update(self, path: str, body: dict[str, Any], *, if_unknown: str) -> None:
        """A change, sent once: CallRail has no idempotency keys. `if_unknown`
        tells the user what to check when the outcome is unknown."""
        response = await self._send("PUT", path, json=body)
        await self._content(response, _NOT_ALLOWED_TO_WRITE, if_unknown)

    async def _send(self, method: str, path: str, **request: Any) -> Response | None:
        try:
            return await Requests(raise_for_status=False, retry_max_attempts=1).request(
                method,
                f"{API_URL}{path}",
                headers=self._headers,
                timeout=TIMEOUT,
                # The request carries the key; a redirect would resend it.
                allow_redirects=False,
                **request,
            )
        except (ClientError, OSError, ResponseTooLargeError, UnresolvableHostError):
            return None

    async def _content(
        self, response: Response | None, not_allowed: str, if_unknown: str
    ) -> bytes:
        if response is None:
            raise CallRailUnavailableError(f"CallRail did not answer. {if_unknown}")
        status = response.status
        if 200 <= status < 300:
            return response.content
        if not 400 <= status < 500 or status == 408:
            raise HTTPServerError(
                f"CallRail's API failed (HTTP {status}). {if_unknown}",
                status if status >= 500 else 502,
            )
        # A 401 is about the key "for the target resource", so a key that still
        # works elsewhere must not be reported as a dead connection.
        if status == 401 and await self._key_works():
            status = 403
        raise CallRailError(_refusal(status, not_allowed, response.content), status)

    async def _key_works(self) -> bool:
        """No clear answer is an error of its own: a working key must not be
        reported as dead."""
        response = await self._send("GET", "/a.json", params=[("per_page", "1")])
        if response is not None and response.status in (200, 401, 403):
            # A 403 is about what the key may see, so CallRail did accept it.
            return response.status != 401
        raise HTTPServerError(
            "CallRail refused the request, then did not answer when asked why. "
            f"Nothing was changed. {TRY_LATER}",
            502,
        )


def record_id(value: str, prefix: str, what: str) -> str:
    """An ID that is safe as one path segment. `what` names it for the user."""
    cleaned = value.strip()
    if not re.fullmatch(rf"{prefix}[A-Za-z0-9]+|[0-9]+", cleaned):
        raise ValueError(
            f"{cleaned!r} is not a CallRail {what} ID, which starts with {prefix}."
        )
    return cleaned


_BAD_KEY = (
    "CallRail does not accept this API key. It may be mistyped or deleted. Make "
    "a new one in CallRail under Integrations > Data Access > API Keys, then "
    "connect CallRail again with it."
)
_NOT_ALLOWED = (
    "CallRail does not let this API key do that. The person who made the key may "
    "not have access to this account or company, the plan may not include this "
    "feature, or an administrator may have limited API access."
)
_NOT_ALLOWED_TO_WRITE = (
    "CallRail does not let this API key make changes here. New keys can only "
    "read: in CallRail, open Integrations > Data Access > API Keys and turn on "
    "Allow Writes for it. The person who made the key also needs access to this "
    "account and company."
)
_BY_STATUS = {
    401: _BAD_KEY,
    404: (
        "CallRail has no such record in this account, or this API key can't see "
        "it. Check the ID and the account."
    ),
    429: (
        "This CallRail account has used up its API requests for now. CallRail "
        "allows 1,000 an hour and 10,000 a day by default. Try again later."
    ),
}


class _ErrorReply(BaseModel):
    error: str


def _refusal(status: int, not_allowed: str, body: bytes) -> str:
    if status == 403:
        return not_allowed
    if known := _BY_STATUS.get(status):
        return known
    return f"CallRail refused the request: {_reason(body) or f'HTTP {status}'}"


def _reason(body: bytes) -> str:
    """CallRail's one-line explanation; any other body is left out, since it is
    text nobody vetted for what it could echo."""
    try:
        text = _ErrorReply.model_validate_json(body).error
    except ValidationError:
        return ""
    return " ".join(text.split())[:_DETAIL_LIMIT]
