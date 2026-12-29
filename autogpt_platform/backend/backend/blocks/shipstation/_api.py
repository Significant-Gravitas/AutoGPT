"""Client for ShipStation's V2 API.

Reference: https://docs.shipstation.com/apis/openapi
Live and sandbox keys work on the same address, and no reply says which kind
was used, so the key's own TEST_ prefix is what tells a test from the real thing.
"""

import random
import re
from asyncio import sleep
from typing import Any, Literal, TypeVar

from aiohttp import ClientError, ClientTimeout
from pydantic import Field, TypeAdapter, ValidationError

from backend.sdk import APIKeyCredentials, Requests
from backend.util.request import (
    THROTTLE_RETRY_STATUS_CODES,
    HTTPClientError,
    HTTPServerError,
    Response,
    ResponseTooLargeError,
    UnresolvableHostError,
)

from ._records import Record, one_line

API_URL = "https://api.shipstation.com"
TEST_KEY_PREFIX = "TEST_"
READ_TIMEOUT = ClientTimeout(total=60)
# Longer, since giving up on a purchase leaves it unknown whether it went through.
WRITE_TIMEOUT = ClientTimeout(total=120)
MAX_ATTEMPTS = 3
# ShipStation counts requests by the minute.
MAX_WAIT_SECONDS = 60

Reply = TypeVar("Reply")
Params = dict[str, str]


class ShipStationError(HTTPClientError, ValueError):
    """A refusal from ShipStation, worded for the user. Keeps the shared HTTP
    error contract, so a 401 still offers a reconnect, and is a ValueError so a
    block run reports it as the user's to fix, not as a platform fault."""

    def __init__(self, message: str, status_code: int, code: str = ""):
        super().__init__(message, status_code)
        self.code = code


class ShipStationUnavailableError(ValueError):
    """ShipStation did not answer at all."""


class ShipStationAPI:
    def __init__(self, credentials: APIKeyCredentials):
        key = credentials.api_key.get_secret_value().strip()
        if not re.fullmatch(r"[\x21-\x7e]+", key):
            raise ShipStationError(_BAD_KEY, 401)
        self.is_test = key.startswith(TEST_KEY_PREFIX)
        self._headers = {"API-Key": key, "Accept": "application/json"}

    async def get(
        self, model: type[Reply], path: str, params: Params | None = None
    ) -> Reply:
        return await self._read(model, "GET", path, params=params)

    async def query(self, model: type[Reply], path: str, body: dict[str, Any]) -> Reply:
        """A read whose question travels in a POST body."""
        return await self._read(model, "POST", path, json=body)

    async def write(
        self,
        model: type[Reply],
        method: Literal["POST", "PUT"],
        path: str,
        body: dict[str, Any] | None = None,
        *,
        if_unknown: str,
    ) -> Reply:
        """A change, sent once: ShipStation has no idempotency keys, so a repeat
        could make it twice. `if_unknown` tells the user where to look when the
        outcome is unknown."""
        response = await self._send(method, path, json=body, timeout=WRITE_TIMEOUT)
        return _parse(model, response, if_unknown)

    async def _read(
        self, model: type[Reply], method: str, path: str, **request: Any
    ) -> Reply:
        response = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            response = await self._send(method, path, timeout=READ_TIMEOUT, **request)
            if (
                response is not None
                and response.status not in THROTTLE_RETRY_STATUS_CODES
            ):
                break
            wait = _wait_before_retry(response, attempt)
            if attempt == MAX_ATTEMPTS or wait > MAX_WAIT_SECONDS:
                break
            await sleep(wait)
        return _parse(model, response, "Try again in a few minutes.")

    async def _send(self, method: str, path: str, **request: Any) -> Response | None:
        try:
            return await Requests(raise_for_status=False, retry_max_attempts=1).request(
                method,
                f"{API_URL}{path}",
                headers=self._headers,
                # The request carries the key; a redirect would resend it.
                allow_redirects=False,
                **request,
            )
        except (ClientError, OSError, ResponseTooLargeError, UnresolvableHostError):
            return None


def path_id(value: str, what: str) -> str:
    """An ID as one path segment. `what` names it for the user, e.g. "label"."""
    cleaned = value.strip()
    if not re.fullmatch(r"se(-[A-Za-z0-9]+)+", cleaned):
        raise ValueError(
            f"{cleaned!r} is not a ShipStation {what} ID, which looks like "
            "se-28529731."
        )
    return cleaned


_BAD_KEY = (
    "ShipStation does not accept this API key. It may be mistyped, expired, "
    "deleted, or an older V1 key. The account owner can make a new V2 key in "
    "ShipStation under Settings > Account > API Settings; then connect "
    "ShipStation again with it."
)
_NO_PLAN = (
    "This ShipStation account can't use the API right now. It needs an active "
    "Standard or Premium plan; check the plan and billing in ShipStation."
)
_NO_FUNDS = (
    "The balance this carrier charges is too low. Add funds in ShipStation, then "
    "try again."
)
_BY_CODE = {
    "unauthorized": _BAD_KEY,
    "invalid_billing_plan": _NO_PLAN,
    "subscription_inactive": _NO_PLAN,
    "trial_expired": _NO_PLAN,
    "insufficient_funds": _NO_FUNDS,
}
_BY_STATUS = {
    401: _BAD_KEY,
    402: _NO_PLAN,
    403: (
        "ShipStation does not allow this for the connected account. The plan may "
        "not include it."
    ),
    404: "ShipStation has no such record in this account. Check the ID.",
    429: "ShipStation is limiting requests for now. Wait a minute, then try again.",
}


class _ErrorItem(Record):
    error_code: str = ""
    message: str = ""


class _ErrorReply(Record):
    errors: list[_ErrorItem] = Field(min_length=1)


def _wait_before_retry(response: Response | None, attempt: int) -> float:
    """What ShipStation asks for with a 429, or a growing pause."""
    asked = response.headers.get("Retry-After", "") if response is not None else ""
    pause = int(asked) if re.fullmatch(r"[0-9]{1,6}", asked) else 2 ** (attempt - 1)
    return pause + random.random() if pause < MAX_WAIT_SECONDS else pause


def _parse(model: type[Reply], response: Response | None, if_unknown: str) -> Reply:
    if response is None:
        raise ShipStationUnavailableError(f"ShipStation did not answer. {if_unknown}")
    _raise_for_status(response, if_unknown)
    try:
        return TypeAdapter(model).validate_json(response.content)
    except ValidationError:
        # Validation errors quote the reply, which can hold customer details.
        raise HTTPServerError(
            f"ShipStation sent a reply that could not be read. {if_unknown}", 502
        ) from None


def _raise_for_status(response: Response, if_unknown: str) -> None:
    if response.ok:
        return
    status = response.status
    if status >= 500 or status == 408:
        raise HTTPServerError(
            f"ShipStation's API failed (HTTP {status}). {if_unknown}",
            status if status >= 500 else 504,
        )
    code, detail = _reason(response.content)
    message = _BY_CODE.get(code) or _BY_STATUS.get(status)
    if not message:
        message = (
            f"ShipStation refused the request: {detail or code or f'HTTP {status}'}"
        )
    # What it says about a key it refused could quote the key.
    elif detail and message != _BAD_KEY:
        message = f"{message} ShipStation says: {detail}"
    raise ShipStationError(message, status, code)


def _reason(body: bytes) -> tuple[str, str]:
    """The first error's code and explanation; any other body is left out, since
    it is text nobody vetted for what it could echo."""
    try:
        error = _ErrorReply.model_validate_json(body).errors[0]
    except ValidationError:
        return "", ""
    code = error.error_code
    return code if re.fullmatch(r"[a-z_]{1,64}", code) else "", one_line(error.message)
