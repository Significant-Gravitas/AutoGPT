"""What Sandbox's refusals mean, worded for the person running the workflow.

Sandbox's error bodies are `{"code", "message", "timestamp", "transaction_id"}`:
https://developer.sandbox.co.in/guides/developer-resources/errors
Only the one-line message is ever shown, with anything that could be a key, a
secret or a token taken out. No raw body reaches an error.
"""

import re
from typing import Literal

from pydantic import BaseModel, ValidationError

from backend.util.request import HTTPClientError, HTTPServerError

TRY_LATER = "Try again in a few minutes."
_DETAIL_LIMIT = 200
_CREDENTIAL = re.compile(
    r"\b(?:key|secret)_(?:test|live)_[A-Za-z0-9_\-]+"
    r"|\beyJ[A-Za-z0-9_\-]*(?:\.[A-Za-z0-9_\-]*)*"
)
_TRANSACTION_ID = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_RATE_LIMITED = (
    "Sandbox is limiting requests: it allows 25 a minute with test keys and 500 "
    "with live keys. Wait a minute, then try again."
)
_TEST_KEYS = (
    " Test keys only get answers for the example requests in Sandbox's API "
    "reference: connect a live key to look up real records."
)


class SandboxError(HTTPClientError, ValueError):
    """A refusal from Sandbox, worded for the user. Keeps the shared HTTP error
    contract, so a 401 still offers a reconnect, and is a ValueError so a block
    run reports it as the user's to fix, not as a platform fault."""


def signing_in_refusal(status: int, body: bytes, secrets: tuple[str, ...]) -> Exception:
    """Why POST /authenticate refused the key and secret."""
    said, transaction = _said(body, secrets), _transaction(body)
    if status in (401, 403):
        return SandboxError(
            f"Sandbox did not accept this API key and secret{said}. Check that the "
            "secret is the one made with this key. Sandbox shows a secret only "
            "once: if it is lost, make a new key in Sandbox's console under "
            "Settings > API Keys and connect Sandbox again with it.",
            401,
        )
    if status == 429:
        return SandboxError(_RATE_LIMITED, 429)
    if 400 <= status < 500:
        return SandboxError(f"Sandbox refused to sign in{said}.{transaction}", status)
    return HTTPServerError(
        f"Sandbox could not sign in (HTTP {status}). {TRY_LATER}{transaction}",
        status if status >= 500 else 502,
    )


def call_refusal(
    status: int,
    body: bytes,
    secrets: tuple[str, ...],
    environment: Literal["test", "live"],
) -> Exception:
    """Why Sandbox refused a call made with a token it had issued."""
    said, transaction = _said(body, secrets), _transaction(body)
    hint = _TEST_KEYS if environment == "test" else ""
    if status == 401:
        return SandboxError(
            f"Sandbox did not accept the access token it had just issued{said}. "
            f"Connect Sandbox again.{transaction}",
            401,
        )
    if status == 403:
        return SandboxError(
            f"Sandbox refused this lookup{said}. The account may be out of wallet "
            "credits or over its plan's quota, or may not have this API turned on: "
            f"check Sandbox's console.{transaction}",
            403,
        )
    if status == 429:
        return SandboxError(_RATE_LIMITED, 429)
    if 400 <= status < 500:
        return SandboxError(
            f"Sandbox refused the request{said}.{hint}{transaction}", status
        )
    if status == 503:
        return HTTPServerError(
            f"The government system Sandbox reads from is not answering{said}. "
            f"Try again later.{transaction}",
            503,
        )
    return HTTPServerError(
        f"Sandbox's API failed (HTTP {status}). {TRY_LATER}{transaction}",
        status if status >= 500 else 502,
    )


def unreadable() -> HTTPServerError:
    """A reply Sandbox sent that can't be read as what it should be. It is
    never quoted: it can hold people's details."""
    return HTTPServerError(
        f"Sandbox sent a reply that could not be read. {TRY_LATER}", 502
    )


def one_line(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Text from Sandbox or a government portal, safe to show: one line, short,
    and with anything that could be a credential taken out."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[hidden]")
    text = _CREDENTIAL.sub("[hidden]", text)
    return " ".join(text.split())[:_DETAIL_LIMIT]


class _Refusal(BaseModel):
    message: str = ""
    transaction_id: str = ""


def _reply(body: bytes) -> _Refusal:
    try:
        return _Refusal.model_validate_json(body)
    except ValidationError:
        # Not Sandbox's error shape: text nobody vetted for what it could echo.
        return _Refusal()


def _said(body: bytes, secrets: tuple[str, ...]) -> str:
    message = one_line(_reply(body).message, secrets)
    return f" (Sandbox said: {message})" if message else ""


def _transaction(body: bytes) -> str:
    """Sandbox's ID for the request, which its support asks for."""
    found = _TRANSACTION_ID.fullmatch(_reply(body).transaction_id.strip())
    return f" Sandbox's transaction ID is {found.group(0)}." if found else ""
