"""A ChatGPT plan's spent quota never becomes a Sentry issue; every other
OpenAI error still does.

Sentry's OpenAI integration captures an exception raised inside
``responses.create`` as unhandled before our code has seen it
(AUTOGPT-SERVER-9RQ), so the Codex gateway naming it comes too late: the
``before_send`` filter has to recognise it.
"""

import httpx
import pytest
from openai import APIStatusError, InternalServerError, RateLimitError
from sentry_sdk.consts import DEFAULT_OPTIONS
from sentry_sdk.utils import event_from_exception

from backend.util.metrics import _before_send


def _captured_by_the_openai_integration(exc: Exception) -> tuple[dict, dict]:
    """The event and hint the integration hands to ``before_send``."""
    try:
        raise exc
    except Exception as raised:
        return event_from_exception(
            raised,
            client_options=DEFAULT_OPTIONS,
            mechanism={"type": "openai", "handled": False},
        )


def _openai_error(cls: type[APIStatusError], status: int, error: object) -> Exception:
    """As the OpenAI client raises it: the body's ``error`` object unwrapped."""
    request = httpx.Request("POST", "https://chatgpt.com/backend-api/codex/responses")
    response = httpx.Response(status, request=request)
    return cls(f"Error code: {status} - {error}", response=response, body=error)


def test_a_spent_chatgpt_quota_is_not_filed() -> None:
    exc = _openai_error(
        RateLimitError,
        429,
        {"type": "usage_limit_reached", "resets_at": 1796587534},
    )
    event, hint = _captured_by_the_openai_integration(exc)
    assert _before_send(event, hint) is None


@pytest.mark.parametrize(
    "exc",
    [
        # The platform key's own quota is ours to top up.
        _openai_error(RateLimitError, 429, {"type": "insufficient_quota"}),
        _openai_error(RateLimitError, 429, {"type": "rate_limit_exceeded"}),
        _openai_error(RateLimitError, 429, None),
        _openai_error(InternalServerError, 500, {"type": "server_error"}),
    ],
    ids=["insufficient-quota", "too-fast", "no-body", "server-error"],
)
def test_every_other_openai_error_still_is(exc: Exception) -> None:
    event, hint = _captured_by_the_openai_integration(exc)
    assert _before_send(event, hint) is not None
