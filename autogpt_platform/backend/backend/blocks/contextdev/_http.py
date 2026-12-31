"""What a Context.dev reply means for the person running a block."""

import re
from typing import Any

from backend.util.request import HTTPClientError, HTTPServerError, Response

_ERROR_CODE = re.compile(r"[A-Z][A-Z_]{2,60}")
_REASONS = {
    "INPUT_VALIDATION_ERROR": "it doesn't accept one of the inputs as it is written",
    "KEYLESS_LIMIT_REACHED": (
        "today's limit for use without an API key is reached. Connect a "
        "Context.dev API key, or try again after 00:00 UTC"
    ),
    "KEYLESS_UNAVAILABLE": (
        "use without an API key isn't available right now. Connect a "
        "Context.dev API key"
    ),
}


class ContextDevError(HTTPClientError, ValueError):
    """A 4xx from Context.dev. Keeps its status, so a rejected key gets the
    reconnect card, and is a ValueError, so a block reports it as the user's to
    fix and not as a platform fault."""


def reason(code: object) -> str:
    """Context.dev's error code in words. Its message is left out: a service's
    own error text can repeat the request, and with it the key."""
    if not isinstance(code, str) or not _ERROR_CODE.fullmatch(code):
        return "it gave no reason"
    return _REASONS.get(code, code.replace("_", " ").lower())


def read_answer(response: Response, operation: str) -> dict[str, Any]:
    """The JSON object of a successful reply. Raises on any other reply."""
    try:
        body = response.json()
    except ValueError:
        body = None
    code = body.get("error_code") if isinstance(body, dict) else None
    if not response.ok:
        why = reason(code)
        # It answers NOT_FOUND to a key it doesn't know.
        if response.status == 401 and "KEYLESS" not in str(code):
            why = "it doesn't accept this API key"
        message = f"Context.dev {operation} failed (HTTP {response.status}): {why}."
        if 400 <= response.status < 500:
            raise ContextDevError(message, response.status)
        raise HTTPServerError(message, response.status)
    if not isinstance(body, dict):
        raise ValueError(f"Context.dev {operation} sent an answer we can't read.")
    return body
