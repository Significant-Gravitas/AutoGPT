"""Client for Jobber's GraphQL API.

Requests: https://developer.getjobber.com/docs/using_jobbers_api/api_queries_and_mutations/
Versions: https://developer.getjobber.com/docs/using_jobbers_api/api_versioning/
Limits: https://developer.getjobber.com/docs/using_jobbers_api/api_rate_limits/
"""

import logging
import math
from asyncio import sleep
from typing import Any, Sequence, TypeVar

from aiohttp import ClientError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from backend.sdk import Requests, SecretStr
from backend.util.request import HTTPClientError, HTTPServerError, Response

logger = logging.getLogger(__name__)

GRAPHQL_URL = "https://api.getjobber.com/api/graphql"
# Every request must name a version. Jobber serves each one for at least 12
# months after its release, and warns in the reply's extensions before it stops.
API_VERSION = "2026-11-26"
# Reads are retried on 429 and 5xx; writes go out once, since a reply lost
# after Jobber made the record would otherwise make a second one.
MAX_ATTEMPTS = 3
# A read refused for its query cost waits once for the points it needs, if
# Jobber says they come back within this long.
MAX_THROTTLE_WAIT_SECONDS = 10.0
_DETAIL_LIMIT = 300


class JobberError(HTTPClientError, ValueError):
    """A refusal from Jobber, worded for the user. Keeps the shared HTTP error
    contract, so a 401 or 403 still offers a reconnect, and is a ValueError so
    a block run reports it as the user's to fix, not as a platform fault."""


class JobberUnavailableError(ValueError):
    """Jobber did not answer at all."""


class JobberAPI:
    def __init__(self, access_token: SecretStr):
        self._headers = {
            "Authorization": f"Bearer {access_token.get_secret_value()}",
            "Content-Type": "application/json",
            "X-JOBBER-GRAPHQL-VERSION": API_VERSION,
        }

    async def read(
        self, document: str, variables: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Runs a query and returns its `data`."""
        reply = await self._post(document, variables, write=False)
        wait = reply.throttle_wait()
        if wait is not None and wait <= MAX_THROTTLE_WAIT_SECONDS:
            await sleep(wait)
            reply = await self._post(document, variables, write=False)
        return reply.data_or_raise(write=False)

    async def write(
        self, document: str, variables: dict[str, Any], field: str
    ) -> dict[str, Any]:
        """Runs a mutation and returns its payload (`data[field]`) once Jobber
        has reported no userErrors."""
        data = (await self._post(document, variables, write=True)).data_or_raise(
            write=True
        )
        try:
            payload = _Payload.model_validate(data.get(field))
        except ValidationError:
            raise HTTPServerError(
                f"Jobber sent an incomplete reply. {CHECK_BEFORE_RETRY}", 502
            ) from None
        if payload.user_errors:
            raise JobberError(
                f"Jobber refused the change: {_join(payload.user_errors)}", 422
            )
        return payload.model_extra or {}

    async def _post(
        self, document: str, variables: dict[str, Any] | None, *, write: bool
    ) -> "_Reply":
        requests = Requests(
            raise_for_status=False, retry_max_attempts=1 if write else MAX_ATTEMPTS
        )
        try:
            response = await requests.post(
                GRAPHQL_URL,
                headers=self._headers,
                json={"query": document, "variables": variables or {}},
                # The request carries the access token; a redirect would resend it.
                allow_redirects=False,
            )
        except (ClientError, TimeoutError):
            raise JobberUnavailableError(
                _UNANSWERED_WRITE if write else _UNANSWERED_READ
            ) from None
        _raise_for_status(response, write=write)
        try:
            reply = _Reply.model_validate_json(response.content)
        except ValidationError:
            raise HTTPServerError(
                "Jobber sent a reply that could not be read. "
                f"{CHECK_BEFORE_RETRY if write else 'Try again shortly.'}",
                502,
            ) from None
        if warning := reply.version_warning():
            logger.warning("Jobber API version warning: %r", warning[:200])
        return reply


# For a write whose outcome is unknown: running it again could do it twice.
CHECK_BEFORE_RETRY = (
    "Check Jobber to see whether the change was made before trying again."
)
_UNANSWERED_READ = "Jobber did not answer. Try again in a minute."
_UNANSWERED_WRITE = (
    "Jobber did not answer, so the change may or may not have been made. "
    "Check Jobber before trying again."
)
_SIGNED_OUT = (
    "Jobber no longer accepts this connection: it was disconnected in Jobber, "
    "or its sign-in expired. Connect Jobber again."
)
_PERMISSION = (
    "The Jobber app this platform uses is not allowed to do this ({detail}). "
    "An administrator must enable that permission on the app in Jobber's "
    "Developer Center; then connect Jobber again."
)


def _raise_for_status(response: Response, *, write: bool) -> None:
    if response.ok:
        return
    status = response.status
    if status == 401:
        raise JobberError(_SIGNED_OUT, 401, body=response.content)
    if status == 403:
        raise JobberError(
            "Jobber refused this connection. The Jobber user who connected may "
            "no longer be an admin, or the account's plan may have lapsed. "
            "Connect Jobber again as an account admin.",
            403,
            body=response.content,
        )
    if status == 429:
        raise JobberError(
            "Jobber is limiting requests from this connection. Wait a few "
            "minutes, then try again.",
            429,
            body=response.content,
        )
    if status >= 500:
        advice = CHECK_BEFORE_RETRY if write else "Try again in a few minutes."
        raise HTTPServerError(
            f"Jobber's API failed (HTTP {status}). {advice}",
            status,
            body=response.content,
        )
    raise JobberError(f"Jobber refused the request (HTTP {status}).", status)


class _Message(BaseModel):
    message: str = ""


class _ErrorExtensions(BaseModel):
    code: str | None = None


class _GraphQLError(_Message):
    extensions: _ErrorExtensions | None = None

    @property
    def code(self) -> str:
        return (self.extensions and self.extensions.code) or ""


class _ThrottleStatus(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    maximum_available: float = Field(alias="maximumAvailable")
    currently_available: float = Field(alias="currentlyAvailable")
    restore_rate: float = Field(alias="restoreRate", gt=0)


class _Cost(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    requested: float = Field(alias="requestedQueryCost")
    throttle_status: _ThrottleStatus = Field(alias="throttleStatus")


class _Versioning(BaseModel):
    warning: str = ""


Metadata = TypeVar("Metadata", bound=BaseModel)


class _Reply(BaseModel):
    data: dict[str, Any] | None = None
    errors: list[_GraphQLError] = Field(default_factory=list)
    # Cost and version metadata, read leniently: a shape Jobber changes there
    # must not turn a good reply into an error.
    extensions: Any = None

    def cost(self) -> _Cost | None:
        return self._metadata(_Cost, "cost")

    def version_warning(self) -> str:
        versioning = self._metadata(_Versioning, "versioning")
        return versioning.warning if versioning else ""

    def _metadata(self, model: type[Metadata], key: str) -> Metadata | None:
        if not isinstance(self.extensions, dict):
            return None
        try:
            return model.model_validate(self.extensions.get(key))
        except ValidationError:
            return None

    def throttled(self) -> bool:
        return any(error.code == "THROTTLED" for error in self.errors)

    def throttle_wait(self) -> float | None:
        """Seconds until Jobber restores enough points for this query, or None
        when it was not refused for its cost or never can be run."""
        cost = self.cost()
        if not self.throttled() or cost is None:
            return None
        status = cost.throttle_status
        if cost.requested > status.maximum_available:
            return None
        missing = max(cost.requested - status.currently_available, 0)
        return math.ceil(missing / status.restore_rate) + 1

    def data_or_raise(self, *, write: bool) -> dict[str, Any]:
        if self.throttled():
            raise JobberError(self._throttled_message(write), 429)
        messages = [error.message for error in self.errors]
        if any("hidden due to permissions" in m for m in messages):
            raise JobberError(_PERMISSION.format(detail=_join(self.errors)), 403)
        if any("disconnected this app" in m for m in messages):
            raise JobberError(_SIGNED_OUT, 401)
        if any("temporarily unavailable" in m for m in messages):
            advice = CHECK_BEFORE_RETRY if write else "Try again in a few minutes."
            raise HTTPServerError(
                f"Jobber's API is temporarily unavailable. {advice}", 503
            )
        if self.errors:
            raise JobberError(
                f"Jobber could not run the request: {_join(self.errors)}", 400
            )
        if self.data is None:
            advice = CHECK_BEFORE_RETRY if write else "Try again shortly."
            raise HTTPServerError(f"Jobber sent a reply without data. {advice}", 502)
        return self.data

    def _throttled_message(self, write: bool) -> str:
        unchanged = " Nothing was changed." if write else ""
        cost = self.cost()
        if cost and cost.requested > cost.throttle_status.maximum_available:
            return (
                "This request asks Jobber for more than it allows at once. "
                f"Use a smaller page size.{unchanged}"
            )
        wait = self.throttle_wait()
        when = f"about {wait} seconds" if wait else "a minute"
        return (
            "Jobber is limiting requests to this account for now. "
            f"Wait {when}, then try again.{unchanged}"
        )


class _Payload(BaseModel):
    model_config = ConfigDict(extra="allow")

    user_errors: list[_Message] = Field(alias="userErrors")


def _join(errors: Sequence[_Message]) -> str:
    return "; ".join(e.message for e in errors if e.message)[:_DETAIL_LIMIT] or (
        "no reason given"
    )
