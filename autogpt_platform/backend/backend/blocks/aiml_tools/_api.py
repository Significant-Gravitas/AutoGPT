"""Client for AI/ML API's REST tools API.

https://docs.aimlapi.com/quickstart/toolbox
The key goes only to ``/v1/tools/`` on the configured host. A request that got
no answer is sent again: reads are free, and a run carries an idempotency key,
so AI/ML API returns the run it already made instead of charging for another.
"""

import random
import re
from asyncio import sleep
from typing import Any, Literal, TypeVar

from aiohttp import ClientConnectorError, ClientError, ClientTimeout
from pydantic import BaseModel, TypeAdapter, ValidationError

from backend.sdk import APIKeyCredentials, Requests
from backend.util.request import Response, ResponseTooLargeError
from backend.util.settings import Settings

settings = Settings()

# Longer than the time a run asks AI/ML API to hold the request open for.
REQUEST_TIMEOUT = ClientTimeout(total=60)
MAX_TRIES = 3
# A longer Retry-After is reported instead of waited out.
MAX_RETRY_AFTER_SECONDS = 60
SOURCE_UNAVAILABLE = "source_unavailable"
_MESSAGE_LIMIT = 500

# "web/search", "apify/axesso-data-amazon-reviews-scraper". Each part starts
# with a letter or digit, so none is "." or "..".
_PART = r"[A-Za-z0-9][A-Za-z0-9._-]*"
_TOOL_ID = re.compile(rf"{_PART}(?:/{_PART})*")
_TOOL_ID_LIMIT = 200

_HINTS = {
    "insufficient_funds": "Add funds to your AI/ML API account, then try again.",
    "max_cost_exceeded": "Raise max_cost_usd, or pick a cheaper tool.",
    "max_cost_required": "Set max_cost_usd to the most this run may cost.",
    "sandbox_key_not_allowed": "Connect a live AI/ML API key instead.",
    SOURCE_UNAVAILABLE: "Try another tool, or this one later.",
    "tool_not_found": "Search for another tool.",
    "tool_unavailable": "Search for another tool.",
}

Reply = TypeVar("Reply")


class AimlToolsError(ValueError):
    """A failed AI/ML API call. ValueError puts it on the block's error output."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "",
        status_code: int | None = None,
        may_have_run: bool = False,
        retryable: bool = False,
        retry_after: float | None = None,
    ):
        super().__init__(message)
        self.code = code
        # Otto offers to reconnect the account on a 401.
        self.status_code = status_code
        # No answer proved that AI/ML API refused the request.
        self.may_have_run = may_have_run
        self.retryable = retryable
        self.retry_after = retry_after


class ApiError(BaseModel):
    message: str = ""
    code: str | None = None


class _ErrorReply(BaseModel):
    error: ApiError


def validate_tool(tool: str) -> str:
    """Check a tool id before it is sent."""
    tool = tool.strip()
    if len(tool) > _TOOL_ID_LIMIT or not _TOOL_ID.fullmatch(tool):
        raise AimlToolsError(
            f"'{one_line(tool)}' is not an AI/ML API tool id. Use an id as a "
            "search returns it, such as 'web/search'."
        )
    return tool


async def call(
    credentials: APIKeyCredentials,
    method: Literal["GET", "POST"],
    path: str,
    reply: TypeAdapter[Reply],
    body: dict[str, Any] | None = None,
) -> Reply:
    """Send one request, up to MAX_TRIES times, and read its answer.

    An error says ``may_have_run`` if any of the tries may have been carried
    out, whatever the last one was told.
    """
    tries = refused_sources = 0
    may_have_run = False
    while True:
        tries += 1
        try:
            return _parsed(reply, await _send(credentials, method, path, body))
        except AimlToolsError as error:
            may_have_run = error.may_have_run = may_have_run or error.may_have_run
            refused_sources += error.code == SOURCE_UNAVAILABLE
            if not error.retryable or tries == MAX_TRIES or refused_sources == 2:
                raise
            wait = error.retry_after
        await sleep(2 ** (tries - 1) + random.random() if wait is None else wait)


async def _send(
    credentials: APIKeyCredentials,
    method: str,
    path: str,
    body: dict[str, Any] | None,
) -> Response:
    base_url = settings.config.aiml_tools_base_url.rstrip("/")
    try:
        response = await Requests(
            trusted_origins=[base_url], raise_for_status=False, retry_max_attempts=1
        ).request(
            method,
            f"{base_url}/v1/tools/{path}",
            headers={
                "Authorization": f"Bearer {credentials.api_key.get_secret_value()}"
            },
            json=body,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False,
        )
    except ClientConnectorError as e:
        raise AimlToolsError(
            "Could not reach AI/ML API. Try again in a few minutes.", retryable=True
        ) from e
    except ResponseTooLargeError as e:
        raise AimlToolsError(
            "AI/ML API's answer was too large to read.", may_have_run=True
        ) from e
    except (ClientError, TimeoutError) as e:
        raise AimlToolsError(
            "AI/ML API did not answer. Try again in a few minutes.",
            may_have_run=True,
            retryable=True,
        ) from e
    if not response.ok:
        raise _refusal(response)
    return response


def _parsed(reply: TypeAdapter[Reply], response: Response) -> Reply:
    try:
        return reply.validate_json(response.content)
    except ValidationError as e:
        raise AimlToolsError(
            "AI/ML API sent an answer that could not be read.", may_have_run=True
        ) from e


def _refusal(response: Response) -> AimlToolsError:
    status = response.status
    try:
        error = _ErrorReply.model_validate_json(response.content).error
    except ValidationError:
        error = ApiError()
    code = error.code or ""
    said = one_line(error.message) or "it gave no reason"
    hint = _HINTS.get(code, "Check your AI/ML API key." if status == 401 else "")
    retry_after = _retry_after(response) if status == 429 else None
    if retry_after is not None and retry_after > MAX_RETRY_AFTER_SECONDS:
        hint = f"Try again in {retry_after:.0f} seconds."
        retryable = False
    else:
        retryable = status == 429 or status >= 500
    return AimlToolsError(
        f"AI/ML API refused the request ({code or f'HTTP {status}'}): {said}"
        + (f" {hint}" if hint else ""),
        code=code,
        status_code=401 if status == 401 else None,
        may_have_run=status >= 500 and code != SOURCE_UNAVAILABLE,
        retryable=retryable,
        retry_after=retry_after,
    )


def _retry_after(response: Response) -> float | None:
    value = response.headers.get("Retry-After") or ""
    return float(value) if value.isdecimal() else None


def one_line(text: str) -> str:
    return " ".join(text.split())[:_MESSAGE_LIMIT]
