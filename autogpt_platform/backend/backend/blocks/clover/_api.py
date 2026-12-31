"""Client for Clover's REST API.

Reference: https://docs.clover.com/dev/reference/api-reference-overview
"""

import random
import re
from asyncio import sleep
from typing import Generic, TypeVar

from aiohttp import ClientError, ClientTimeout
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic.alias_generators import to_camel

from backend.sdk import OAuth2Credentials, Requests
from backend.util.request import (
    THROTTLE_RETRY_STATUS_CODES,
    HTTPClientError,
    HTTPServerError,
    Response,
    UnresolvableHostError,
)

from ._regions import API_HOSTS, connected_server, country_codes

TIMEOUT = ClientTimeout(total=30)
MAX_ATTEMPTS = 3
# Clover can name how long to wait; a run does not sit through more than this.
MAX_WAIT_SECONDS = 30

Params = list[tuple[str, str]]


class Record(BaseModel):
    """A record as Clover sends it, in camelCase."""

    # Validation errors would otherwise quote customers' details.
    model_config = ConfigDict(alias_generator=to_camel, hide_input_in_errors=True)


class StoredRecord(Record):
    id: str = Field(min_length=1)


Model = TypeVar("Model", bound=BaseModel)
Item = TypeVar("Item")


class Elements(Record, Generic[Item]):
    """Clover wraps every list, nested ones too, in `elements`."""

    elements: list[Item] | None = None


def unwrap(wrapped: Elements[Item] | None) -> list[Item]:
    return (wrapped and wrapped.elements) or []


class CloverError(HTTPClientError, ValueError):
    """A refusal from Clover, worded for the user. Keeps the shared HTTP error
    contract, so a 401 still offers a reconnect, and is a ValueError so a block
    run reports it as the user's to fix, not as a platform fault."""


class CloverUnavailableError(ValueError):
    """Clover did not answer at all."""


def api_host(credentials: OAuth2Credentials) -> str:
    server = connected_server(credentials)
    if server is None:
        raise CloverError(
            "This Clover connection was made on a different Clover environment "
            "than the one this server uses. Connect Clover again.",
            401,
        )
    return API_HOSTS[server]


class CloverAPI:
    """Calls about the one business a connection is for."""

    def __init__(self, credentials: OAuth2Credentials):
        merchant_id = path_id(str(credentials.metadata.get("merchant_id") or ""))
        self._base = f"https://{api_host(credentials)}/v3/merchants/{merchant_id}"
        self.country_codes = country_codes(credentials)
        self._headers = {
            "Authorization": f"Bearer {credentials.access_token.get_secret_value()}",
            "Accept": "application/json",
        }

    async def get(
        self, model: type[Model], path: str, params: Params | None = None
    ) -> Model:
        response = await self._send("GET", path, params, None, MAX_ATTEMPTS)
        return await self._read(model, response, write=False)

    async def write(
        self,
        model: type[Model],
        path: str,
        body: dict[str, object],
        params: Params | None = None,
        *,
        advice: str,
    ) -> Model:
        """A change, sent once: Clover has no idempotency keys for these, so a
        repeat after a lost reply could make it twice. `advice` says what to
        correct when Clover does not accept the details."""
        response = await self._send("POST", path, params, body, 1)
        return await self._read(model, response, write=True, advice=advice)

    async def _read(
        self,
        model: type[Model],
        response: Response | None,
        *,
        write: bool,
        advice: str = "",
    ) -> Model:
        if response is None:
            raise CloverUnavailableError(f"Clover did not answer. {_next_step(write)}")
        # Clover answers 401 for a missing permission too.
        # https://docs.clover.com/dev/docs/401-unauthorized
        if response.status == 401 and await self._still_connected():
            raise CloverError(_NOT_ALLOWED, 403)
        _raise_for_status(response, write, advice)
        try:
            return model.model_validate_json(response.content)
        except ValidationError:
            raise HTTPServerError(
                f"Clover sent a reply that could not be read. {_next_step(write)}", 502
            ) from None

    async def _still_connected(self) -> bool:
        """Whether Clover still opens the business itself. No clear answer is an
        error of its own: a working connection must not be reported as dead."""
        response = await self._send("GET", "", None, None, MAX_ATTEMPTS)
        if response is not None and (response.ok or response.status in (401, 403)):
            return response.ok
        raise HTTPServerError(
            "Clover refused the request, then did not answer when asked why. "
            "Nothing was changed. Try again in a few minutes.",
            502,
        )

    async def _send(
        self,
        method: str,
        path: str,
        params: Params | None,
        json: dict[str, object] | None,
        attempts: int,
    ) -> Response | None:
        """The last answer, or None when there was none."""
        # Retried here rather than in Requests, which never retries a timeout.
        requests = Requests(raise_for_status=False, retry_max_attempts=1)
        response: Response | None = None
        for attempt in range(1, attempts + 1):
            try:
                response = await requests.request(
                    method,
                    f"{self._base}{path}",
                    headers=self._headers,
                    params=params,
                    json=json,
                    timeout=TIMEOUT,
                    # The request carries the access token; a redirect would resend it.
                    allow_redirects=False,
                )
            except (ClientError, TimeoutError, UnresolvableHostError):
                response = None
            if response and response.status not in THROTTLE_RETRY_STATUS_CODES:
                break
            wait = _seconds_to_wait(response, attempt)
            if attempt == attempts or wait > MAX_WAIT_SECONDS:
                break
            await sleep(wait)
        return response


def path_id(value: str) -> str:
    """An ID as one path segment. Clover's are capital letters and digits."""
    value = value.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value):
        raise ValueError(f"{value!r} is not a Clover ID.")
    return value


# For a write whose outcome is unknown: a new run could do it a second time.
CHECK_BEFORE_RETRY = (
    "Check Clover to see whether the change was made before trying again."
)
_NOT_ALLOWED = (
    "Clover does not let this connection use that part of the business. The "
    "business's Clover plan may not include it (orders and items need more than "
    "a payments-only plan), or the app was installed before it asked for this "
    "permission: remove it in Clover's App Market, then connect Clover again."
)


def _seconds_to_wait(response: Response | None, attempt: int) -> float:
    """Asking again before Clover's retry-after makes the wait longer."""
    asked = response.headers.get("retry-after", "") if response else ""
    if re.fullmatch(r"[0-9]{1,6}", asked):
        return int(asked)
    return 2 ** (attempt - 1) + random.random()


def _next_step(write: bool) -> str:
    return CHECK_BEFORE_RETRY if write else "Try again in a few minutes."


def _raise_for_status(response: Response, write: bool, advice: str) -> None:
    """Never quotes Clover's reply, which nobody vetted for what it could echo."""
    if response.ok:
        return
    status = response.status
    if status >= 500 or status == 408:
        raise HTTPServerError(
            f"Clover's API failed (HTTP {status}). {_next_step(write)}",
            status if status >= 500 else 504,
        )
    raise CloverError(_refusal(status, advice), status)


def _refusal(status: int, advice: str) -> str:
    if status == 401:
        return (
            "Clover no longer accepts this connection: the app was removed in "
            "Clover, or its sign-in expired. Connect Clover again."
        )
    if status == 403:
        return _NOT_ALLOWED
    if status == 404:
        return (
            "Clover has no record with that ID in this business. Look it up "
            "again with the matching Find block."
        )
    if status == 429:
        return "Clover is limiting requests for now. Wait a minute, then try again."
    return f"Clover refused the request (HTTP {status}). {advice}".strip()
