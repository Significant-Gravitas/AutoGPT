"""Client for the REST API of one Deputy account.

https://developer.deputy.com/docs/getting-started-with-the-deputy-api
Every business has an address of its own, such as simonssambos.au.deputy.com,
which the sign-in names. Records are read through the Resource API
(/v1/resource), which pages and sorts; shifts are changed through the V2 API,
which answers with the shift where the older calls answer with nothing.
"""

import random
import re
from asyncio import sleep
from typing import Any, Literal, TypeVar

from aiohttp import ClientError, ClientTimeout
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from backend.sdk import OAuth2Credentials, Requests
from backend.util.request import (
    THROTTLE_RETRY_STATUS_CODES,
    HTTPClientError,
    HTTPServerError,
    Response,
    UnresolvableHostError,
)

TIMEOUT = ClientTimeout(total=30)
MAX_ATTEMPTS = 3
# Deputy returns at most 500 records per call, whatever is asked for.
MAX_RECORDS = 500
_DETAIL_LIMIT = 200

Model = TypeVar("Model", bound=BaseModel)
Reply = TypeVar("Reply")
Operator = Literal["eq", "ge", "le", "in", "lk"]
Clause = tuple[str, Operator, str | int | list[int]]


class DeputyError(HTTPClientError, ValueError):
    """A refusal from Deputy, worded for the user. Keeps the shared HTTP error
    contract, so a 401 still offers a reconnect, and is a ValueError so a block
    run reports it as the user's to fix, not as a platform fault."""


class DeputyUnavailableError(ValueError):
    """Deputy did not answer at all."""


# {business}.{region}.deputy.com, with or without the region. once.deputy.com
# is Deputy's shared sign-in site, never one business's own address.
_ACCOUNT_HOST = re.compile(
    r"(?!(?:once|www)\.)[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z]{2,10})?\.deputy\.com"
)


def account_host(endpoint: str) -> str:
    """The host in an address Deputy gave for an account. Tokens and the app's
    secret are sent there, so anything but a deputy.com host is refused."""
    host = endpoint.strip().lower().removeprefix("https://").removesuffix("/")
    if not _ACCOUNT_HOST.fullmatch(host):
        raise ValueError("That is not the address of a Deputy account.")
    return host


def connected_host(credentials: OAuth2Credentials) -> str:
    """The address stored with a connection, checked again before each use."""
    try:
        return account_host(str(credentials.metadata.get("endpoint", "")))
    except ValueError:
        raise DeputyError(
            "This connection does not say which Deputy account it is for. "
            "Connect Deputy again.",
            401,
        ) from None


class DeputyAPI:
    def __init__(self, credentials: OAuth2Credentials):
        self._base = f"https://{connected_host(credentials)}/api"
        self._headers = {
            "Authorization": f"Bearer {credentials.access_token.get_secret_value()}",
            "Accept": "application/json",
        }

    async def get(self, model: type[Model], path: str) -> Model:
        return await self._read(TypeAdapter(model), "GET", path)

    async def query(
        self,
        model: type[Model],
        resource: str,
        where: list[Clause],
        sort: list[str],
        *,
        start: int = 0,
        join: list[str] | None = None,
    ) -> list[Model]:
        """Up to MAX_RECORDS records from `start` on, in ascending order.

        https://developer.deputy.com/reference/searchroster-1
        """
        search = {
            f"s{number}": {"field": field, "type": operator, "data": data}
            for number, (field, operator, data) in enumerate(where, 1)
        }
        body: dict[str, Any] = {
            "sort": {field: "asc" for field in sort},
            "start": start,
            "max": MAX_RECORDS,
        }
        if search:
            body["search"] = search
        if join:
            body["join"] = join
        rows: type[list[Model]] = list[model]
        return await self._read(
            TypeAdapter(rows), "POST", f"/v1/resource/{resource}/QUERY", body
        )

    async def write(self, model: type[Model], path: str, body: dict[str, Any]) -> Model:
        """A change, sent once: Deputy has no idempotency keys, so repeating a
        call whose reply was lost could make the change twice."""
        try:
            response = await self._send("POST", path, body)
        except (ClientError, TimeoutError, UnresolvableHostError):
            raise DeputyUnavailableError(
                f"Deputy did not answer. {CHECK_BEFORE_RETRY}"
            ) from None
        _raise_for_status(response, CHECK_BEFORE_RETRY)
        return _parsed(TypeAdapter(model), response, CHECK_BEFORE_RETRY)

    async def _read(
        self,
        reply: TypeAdapter[Reply],
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> Reply:
        response: Response | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = await self._send(method, path, body)
            except (ClientError, TimeoutError, UnresolvableHostError):
                response = None
            else:
                if response.status not in THROTTLE_RETRY_STATUS_CODES:
                    break
            if attempt < MAX_ATTEMPTS:
                await sleep(2 ** (attempt - 1) + random.random())
        if response is None:
            raise DeputyUnavailableError(f"Deputy did not answer. {_TRY_LATER}")
        _raise_for_status(response, _TRY_LATER)
        return _parsed(reply, response, _TRY_LATER)

    async def _send(
        self, method: str, path: str, body: dict[str, Any] | None
    ) -> Response:
        return await Requests(raise_for_status=False, retry_max_attempts=1).request(
            method,
            f"{self._base}{path}",
            headers=self._headers,
            json=body,
            timeout=TIMEOUT,
            # The request carries the access token; a redirect would resend it.
            allow_redirects=False,
        )


_TRY_LATER = "Try again in a few minutes."
CHECK_BEFORE_RETRY = (
    "Check the schedule in Deputy to see whether the change was made before "
    "trying again."
)


def _parsed(reply: TypeAdapter[Reply], response: Response, advice: str) -> Reply:
    try:
        return reply.validate_json(response.content)
    except ValidationError:
        # Validation errors quote the reply, which holds staff details.
        raise HTTPServerError(
            f"Deputy sent a reply that could not be read. {advice}", 502
        ) from None


def _raise_for_status(response: Response, advice: str) -> None:
    if response.ok:
        return
    status = response.status
    if status >= 500 or status == 408:
        raise HTTPServerError(
            f"Deputy's API failed (HTTP {status}). {advice}",
            status if status >= 500 else 504,
        )
    raise DeputyError(_refusal(status, response.content), status)


def _refusal(status: int, body: bytes) -> str:
    if status == 401:
        return (
            "Deputy no longer accepts this connection: it was removed in Deputy, "
            "or its sign-in expired. Connect Deputy again."
        )
    if status == 403:
        return (
            "Deputy refused this because the connected person's access level "
            "does not allow it. Connect Deputy as someone who can do this there, "
            "such as a manager of that location."
        )
    if status == 429:
        return "Deputy is limiting requests for now. Wait a minute, then try again."
    return refused(_detail(body) or f"HTTP {status}")


def refused(reason: str) -> str:
    return f"Deputy refused the request: {one_line(reason)}"


def one_line(text: str) -> str:
    return " ".join(text.split())[:_DETAIL_LIMIT]


class _Violation(BaseModel):
    description: str = ""


class _BadRequest(BaseModel):
    violations: list[_Violation] = Field(default=[], alias="fieldViolations")


class _Explanation(BaseModel):
    bad_request: _BadRequest = Field(default=_BadRequest(), alias="badRequest")


class _ErrorDetail(BaseModel):
    message: str = ""
    details: list[_Explanation] | None = None

    def reasons(self) -> list[str]:
        """What is wrong with a shift comes in here, such as "on leave"."""
        return [
            violation.description
            for detail in self.details or []
            for violation in detail.bad_request.violations
            if violation.description
        ]


class _ErrorReply(BaseModel):
    error: _ErrorDetail


def _detail(body: bytes) -> str:
    """Deputy's own reasons. Any other body is left out, since it is text
    nobody vetted for what it could echo."""
    try:
        error = _ErrorReply.model_validate_json(body).error
    except ValidationError:
        return ""
    return "; ".join(error.reasons()) or error.message
