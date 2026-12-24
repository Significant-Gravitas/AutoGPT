"""Client for Square's REST API.

Reference: https://developer.squareup.com/reference/square
Sandbox and production are separate hosts, each with its own app keys and
tokens. SQUARE_USE_SANDBOX says which one the configured keys belong to, and
every connection remembers the one it was made on, so a token never reaches the
other host.
"""

import hashlib
import os
import random
import re
from asyncio import sleep
from typing import Any, Literal, TypeVar
from urllib.parse import quote
from uuid import uuid4

from aiohttp import ClientError, ClientTimeout
from pydantic import BaseModel, Field, ValidationError

from backend.sdk import OAuth2Credentials, Requests
from backend.util.request import (
    THROTTLE_RETRY_STATUS_CODES,
    HTTPClientError,
    HTTPServerError,
    Response,
)

Environment = Literal["production", "sandbox"]
HOSTS: dict[Environment, str] = {
    "production": "https://connect.squareup.com",
    "sandbox": "https://connect.squareupsandbox.com",
}
API_VERSION = "2026-12-16"
TIMEOUT = ClientTimeout(total=30)
MAX_ATTEMPTS = 3
_DETAIL_LIMIT = 200

Model = TypeVar("Model", bound=BaseModel)


class SquareError(HTTPClientError, ValueError):
    """A refusal from Square, worded for the user. Keeps the shared HTTP error
    contract, so a 401 still offers a reconnect, and is a ValueError so a block
    run reports it as the user's to fix, not as a platform fault."""

    def __init__(
        self,
        message: str,
        status_code: int,
        code: str = "",
        outcome_unknown: bool = False,
    ):
        super().__init__(message, status_code)
        self.code = code
        # Whether an earlier, unanswered attempt may have made the change.
        self.outcome_unknown = outcome_unknown


class SquareUnavailableError(ValueError):
    """Square did not answer at all."""


def configured_environment() -> Environment:
    flag = os.getenv("SQUARE_USE_SANDBOX", "").strip().lower()
    return "sandbox" if flag in {"1", "true", "yes", "on"} else "production"


def connected_environment(credentials: OAuth2Credentials) -> Environment:
    """The configured environment, once the connection is known to be from it."""
    environment = configured_environment()
    if credentials.metadata.get("environment") != environment:
        raise SquareError(
            "This Square connection was made on a different Square environment "
            f"than the {environment} one this server uses. Connect Square again.",
            401,
        )
    return environment


class SquareAPI:
    def __init__(self, credentials: OAuth2Credentials):
        self._host = HOSTS[connected_environment(credentials)]
        self._headers = {
            "Authorization": f"Bearer {credentials.access_token.get_secret_value()}",
            "Content-Type": "application/json",
            "Square-Version": API_VERSION,
        }

    async def get(
        self, model: type[Model], path: str, params: dict[str, str] | None = None
    ) -> Model:
        return await self._call(model, "GET", path, params=params)

    async def search(
        self, model: type[Model], path: str, query: dict[str, Any]
    ) -> Model:
        """A read whose query travels in a POST body."""
        return await self._call(model, "POST", path, json=query)

    async def write(
        self, model: type[Model], path: str, body: dict[str, Any], key: str
    ) -> Model:
        """A change. Every attempt carries the same idempotency key, so a retry
        after a lost reply gets the first attempt's result, not a second one."""
        return await self._call(
            model, "POST", path, json={**body, "idempotency_key": key}, write=True
        )

    async def _call(
        self,
        model: type[Model],
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json: dict[str, Any] | None = None,
        write: bool = False,
    ) -> Model:
        # Retried here rather than in Requests, which never retries a timeout.
        requests = Requests(raise_for_status=False, retry_max_attempts=1)
        outcome_unknown = False
        response: Response | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = await requests.request(
                    method,
                    f"{self._host}{path}",
                    headers=self._headers,
                    params=params,
                    json=json,
                    timeout=TIMEOUT,
                    # The request carries the access token; a redirect would resend it.
                    allow_redirects=False,
                )
            except (ClientError, TimeoutError):
                response = None
                outcome_unknown = write
            else:
                if response.status not in THROTTLE_RETRY_STATUS_CODES:
                    break
                outcome_unknown = outcome_unknown or (write and response.status != 429)
            if attempt < MAX_ATTEMPTS:
                await sleep(2 ** (attempt - 1) + random.random())
        if response is None:
            raise SquareUnavailableError(
                f"Square did not answer. {_advice(outcome_unknown)}"
            )
        _raise_for_status(response, outcome_unknown)
        try:
            return model.model_validate_json(response.content)
        except ValidationError:
            # Validation errors quote the reply, which can hold customer details.
            raise HTTPServerError(
                f"Square sent a reply that could not be read. {_advice(write)}", 502
            ) from None


def path_id(value: str) -> str:
    """An ID as one path segment."""
    segment = quote(value.strip(), safe=":")
    if not segment.strip("."):
        raise ValueError(f"{value!r} is not a Square ID.")
    return segment


def run_key(credentials: OAuth2Credentials, node_exec_id: str, step: str) -> str:
    """One idempotency key per run and step, so a repeat of the same run gets
    the first one's result. Square does not say how long it remembers a key."""
    parts = (credentials.metadata.get("merchant_id"), node_exec_id or uuid4(), step)
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()


# For a write whose outcome is unknown: a new run would do it a second time.
CHECK_BEFORE_RETRY = (
    "Check Square to see whether the change was made before trying again."
)
_REFUSALS = {
    "INSUFFICIENT_SCOPES": (
        "This Square connection does not have permission for this. Connect "
        "Square again and allow everything it asks for."
    ),
    "NOT_FOUND": (
        "Square has no record with that ID in this account. Look it up again "
        "with the matching Find block."
    ),
    "INVALID_CURSOR": (
        "Square no longer accepts that page cursor; one lasts five minutes. "
        "Start again without a cursor."
    ),
    "INVALID_EMAIL_ADDRESS": "Square does not accept that email address.",
    "INVALID_PHONE_NUMBER": (
        "Square does not accept that phone number. Give a real one, with its "
        "country code if it is not from the business's own country."
    ),
}


class _ErrorItem(BaseModel):
    code: str = ""
    detail: str = ""


class _ErrorReply(BaseModel):
    errors: list[_ErrorItem] = Field(min_length=1)


def _advice(outcome_unknown: bool) -> str:
    return CHECK_BEFORE_RETRY if outcome_unknown else "Try again in a few minutes."


def _raise_for_status(response: Response, outcome_unknown: bool) -> None:
    if response.ok:
        return
    status = response.status
    if status >= 500 or status == 408:
        raise HTTPServerError(
            f"Square's API failed (HTTP {status}). {_advice(outcome_unknown)}",
            status if status >= 500 else 504,
        )
    code, detail = _reason(response.content)
    message = _refusal(status, code, detail)
    if outcome_unknown:
        message = f"{message} An earlier attempt got no answer. {CHECK_BEFORE_RETRY}"
    raise SquareError(message, status, code, outcome_unknown)


def _refusal(status: int, code: str, detail: str) -> str:
    if status == 401:
        return (
            "Square no longer accepts this connection: it was disconnected in "
            "Square, or its sign-in expired. Connect Square again."
        )
    if status == 429:
        return "Square is limiting requests for now. Wait a minute, then try again."
    if known := _REFUSALS.get(code):
        return known
    if status == 403:
        return (
            "Square refused this request. The connected account may not be "
            "allowed to use this feature."
        )
    if status == 404:
        return _REFUSALS["NOT_FOUND"]
    return f"Square refused the request: {detail or code or f'HTTP {status}'}"


def _reason(body: bytes) -> tuple[str, str]:
    """The first error's code and one-line explanation; any other body is left
    out, since it is text nobody vetted for what it could echo."""
    try:
        error = _ErrorReply.model_validate_json(body).errors[0]
    except ValidationError:
        return "", ""
    code = error.code if re.fullmatch(r"[A-Z0-9_]{1,64}", error.code) else ""
    return code, " ".join(error.detail.split())[:_DETAIL_LIMIT]
