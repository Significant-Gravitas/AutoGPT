"""Client for the Housecall Pro public API.

https://docs.housecallpro.com/docs/housecall-public-api/a4ca20a18010c-housecall-v1-api
Array filters go out as repeated `name[]` parameters: without the brackets the
API refuses some and silently ignores others.
"""

import random
import re
from asyncio import sleep
from time import time
from typing import Any, Literal, TypeVar
from urllib.parse import quote

from aiohttp import ClientError, ClientTimeout
from pydantic import BaseModel, ValidationError

from backend.sdk import APIKeyCredentials, Requests
from backend.util.request import (
    THROTTLE_RETRY_STATUS_CODES,
    HTTPClientError,
    HTTPServerError,
    Response,
    UnresolvableHostError,
)

API_URL = "https://api.housecallpro.com"
TIMEOUT = ClientTimeout(total=30)
MAX_ATTEMPTS = 3
# The longest a throttled read waits for the limit to reset before giving up.
MAX_RESET_WAIT_SECONDS = 30
_DETAIL_LIMIT = 200
_KEY = re.compile(r"\b[0-9a-f]{32}\b")
_KEY_NAME = "the API key"
_UNANSWERED = (ClientError, TimeoutError, UnresolvableHostError)

Model = TypeVar("Model", bound=BaseModel)
Params = dict[str, str | list[str]]


class HousecallProError(HTTPClientError, ValueError):
    """A refusal from Housecall Pro, worded for the user. Keeps the shared HTTP
    error contract, so a 401 still offers a reconnect, and is a ValueError so a
    block run reports it as the user's to fix, not as a platform fault."""


class HousecallProUnavailableError(ValueError):
    """Housecall Pro did not answer at all."""


class HousecallProAPI:
    def __init__(self, credentials: APIKeyCredentials):
        # The docs show the header as "Token <key>", so a key can arrive pasted
        # with that word in front.
        key = credentials.api_key.get_secret_value().strip()
        self._key = key.removeprefix("Token ").strip()
        self._headers = {
            "Authorization": f"Token {self._key}",
            "Accept": "application/json",
        }

    async def get(
        self, model: type[Model], path: str, params: Params | None = None
    ) -> Model:
        response: Response | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = await self._send("GET", path, params=params)
            except _UNANSWERED:
                response = None
            else:
                if response.status not in THROTTLE_RETRY_STATUS_CODES:
                    break
            if attempt == MAX_ATTEMPTS:
                break
            wait = _seconds_until_reset(response) if response else None
            if wait is None:
                wait = 2 ** (attempt - 1)
            if wait > MAX_RESET_WAIT_SECONDS:
                break
            await sleep(wait + random.random())
        if response is None:
            raise HousecallProUnavailableError(
                f"Housecall Pro did not answer. {_TRY_LATER}"
            )
        _raise_for_status(response, self._key, write=False)
        return _parsed(model, response, _TRY_LATER)

    async def write(
        self,
        model: type[Model],
        method: Literal["POST", "PUT"],
        path: str,
        body: dict[str, Any],
    ) -> Model:
        """A change that is not retried here: Housecall Pro has no idempotency keys,
        so repeating a call whose reply was lost could make the change twice. The
        HTTP client can still send a PUT again when the connection drops, which
        only sets the same values again."""
        try:
            response = await self._send(method, path, body=body)
        except _UNANSWERED:
            raise HousecallProUnavailableError(
                f"Housecall Pro did not answer. {CHECK_BEFORE_RETRY}"
            ) from None
        _raise_for_status(response, self._key, write=True)
        return _parsed(model, response, CHECK_BEFORE_RETRY)

    async def _send(
        self,
        method: str,
        path: str,
        *,
        params: Params | None = None,
        body: dict[str, Any] | None = None,
    ) -> Response:
        return await Requests(raise_for_status=False, retry_max_attempts=1).request(
            method,
            f"{API_URL}{path}",
            headers=self._headers,
            params=params,
            json=body,
            timeout=TIMEOUT,
            # The request carries the API key; a redirect would resend it.
            allow_redirects=False,
        )


def path_id(value: str) -> str:
    """An ID as one path segment."""
    segment = quote(value.strip(), safe="")
    if not segment.strip("."):
        raise ValueError(f"{value!r} is not a Housecall Pro ID.")
    return segment


_TRY_LATER = "Try again in a few minutes."
CHECK_BEFORE_RETRY = (
    "Check Housecall Pro to see whether the change was made before trying again."
)
_NEW_KEY = "in Housecall Pro under My Apps > API Key Management"


def _seconds_until_reset(response: Response) -> float | None:
    """How long a throttled call has to wait. The docs give RateLimit-Reset as
    an epoch time, while the API sends the seconds that are left."""
    if response.status != 429:
        return None
    header = response.headers.get("RateLimit-Reset", "")
    if not header.isdecimal() or len(header) > 12:
        return None
    reset = int(header)
    return max(reset - time(), 0) if reset > 1_000_000_000 else reset


def _parsed(model: type[Model], response: Response, advice: str) -> Model:
    try:
        return model.model_validate_json(response.content)
    except ValidationError:
        # Validation errors quote the reply, which holds customers' details.
        raise HTTPServerError(
            f"Housecall Pro sent a reply that could not be read. {advice}", 502
        ) from None


def _raise_for_status(response: Response, key: str, *, write: bool) -> None:
    if response.ok:
        return
    status = response.status
    if status >= 500 or status == 408:
        advice = CHECK_BEFORE_RETRY if write else _TRY_LATER
        raise HTTPServerError(
            f"Housecall Pro's API failed (HTTP {status}). {advice}",
            status if status >= 500 else 504,
        )
    raise HousecallProError(_refusal(status, response.content, key, write), status)


def _refusal(status: int, body: bytes, key: str, write: bool) -> str:
    if status in (401, 403) and write:
        return (
            "Housecall Pro did not allow this change. The API key may be "
            f"Read-only: an admin can make one with Full access {_NEW_KEY}. If "
            "lookups fail with this key too, it was deleted, or the account is "
            "no longer on the MAX plan, which API keys need."
        )
    if status in (401, 403):
        return (
            "Housecall Pro does not accept this API key. It may be mistyped or "
            "deleted, or the account may not be on the MAX plan, which API keys "
            f"need. An admin can make a new key {_NEW_KEY}."
        )
    if status in (404, 410):
        return (
            "Housecall Pro has no record with that ID in this account. Look it "
            "up again with the matching Find or List block."
        )
    if status == 429:
        return (
            "Housecall Pro is limiting requests for now. Wait a minute, then try again."
        )
    return (
        f"Housecall Pro refused the request: {_detail(body, key) or f'HTTP {status}'}"
    )


class _Message(BaseModel):
    message: str


class _Refusal(BaseModel):
    """The refusals the docs show: `error` as text or with a message inside, a
    bare `message`, and `errors` by field."""

    error: _Message | str | None = None
    message: str | None = None
    errors: dict[str, list[str]] | None = None

    def reason(self) -> str:
        if self.errors:
            return "; ".join(
                f"{field} {', '.join(reasons)}"
                for field, reasons in self.errors.items()
            )
        if isinstance(self.error, _Message):
            return self.error.message
        return self.error or self.message or ""


def _detail(body: bytes, key: str) -> str:
    """Housecall Pro's one-line reason. Any other body is left out, since it is
    text nobody vetted for what it could echo."""
    try:
        reason = _Refusal.model_validate_json(body).reason()
    except ValidationError:
        return ""
    return one_line(reason.replace(key, _KEY_NAME) if key else reason)


def one_line(text: str) -> str:
    """Text from Housecall Pro as one short line, without any API key in it."""
    return _KEY.sub(_KEY_NAME, " ".join(text.split()))[:_DETAIL_LIMIT]
