"""The refusals that are also another of the app's types, as the app's own
handlers see them.

Each is answered by the handler of its other type, so it must be everything
an instance of that type is, and be answered as one: the end-to-end sweep
holds the web's answers to them where a scenario reaches them; here the
handlers answer each directly.
"""

import inspect
import json
from typing import Any

import pytest
from fastapi import HTTPException, Request
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.api.rest_api import app
from backend.copilot.chats.refusals import (
    ChatNotFound,
    ChatNotMade,
    ChatOrganizationRefused,
    ChatPlanRequired,
    ChatRefusal,
)
from backend.util.exceptions import (
    NewChatUnavailableError,
    NotFoundError,
    OrgAccessRefusedError,
    UserPaywalledError,
)

_PAYWALLED = UserPaywalledError(
    "Ask the owner to renew the plan.", reason="plan_ended", org_id="org-1"
)
_REFUSED = OrgAccessRefusedError(
    "You can't work in this organization.", reason="not_a_member", org_id="org-1"
)
# Each refusal beside an instance of its other type, made as the app makes one.
PAIRS: list[tuple[ChatRefusal, Exception]] = [
    (ChatNotFound("Session s-1 not found."), NotFoundError("Session s-1 not found.")),
    (ChatPlanRequired(_PAYWALLED), _PAYWALLED),
    (ChatOrganizationRefused(_REFUSED), _REFUSED),
    (ChatNotMade(), NewChatUnavailableError()),
]
IDS = [type(refusal).__name__ for refusal, _ in PAIRS]


@pytest.mark.parametrize("refusal, original", PAIRS, ids=IDS)
def test_a_refusal_carries_everything_its_other_type_does(
    refusal: ChatRefusal, original: Exception
) -> None:
    assert isinstance(refusal, type(original))
    assert vars(original).items() <= vars(refusal).items()
    assert (refusal.args, str(refusal)) == (original.args, str(original))


@pytest.mark.parametrize("refusal, original", PAIRS, ids=IDS)
async def test_a_refusal_is_answered_as_its_other_type_is(
    refusal: ChatRefusal, original: Exception
) -> None:
    """The handler the app picks for the refusal is its other type's, and
    answers it word for word as it answers that type."""
    handler = _handler_for(refusal)

    assert handler is _handler_for(original)
    assert handler is not _handler_for(HTTPException(400))
    assert await _answer(handler, refusal) == await _answer(handler, original)


def _handler_for(error: Exception) -> Any:
    """The handler the app's exception middleware picks for *error*: the
    first in its class order that has one."""
    handlers = app.exception_handlers
    for cls in type(error).__mro__:
        if cls in handlers:
            return handlers[cls]
    raise AssertionError(f"no handler for {error!r}")


async def _answer(handler: Any, error: Exception) -> tuple[int, Any]:
    """What *handler* answers *error* with, as the middleware calls it: a
    plain function or a coroutine function."""
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "scheme": "http",
            "server": ("test", 80),
            "root_path": "",
            "path": "/api/chat/sessions",
            "headers": [],
            "query_string": b"",
        }
    )
    response = handler(request, error)
    if inspect.isawaitable(response):
        response = await response
    return response.status_code, json.loads(response.body)


def test_the_app_answers_every_refusal_as_an_http_error() -> None:
    """The web chat answers a refusal of no other type with the app's
    ``HTTPException`` handler, as it always has."""
    plain = ChatRefusal("chat_busy", 409, "Busy")

    assert _handler_for(plain) is app.exception_handlers[StarletteHTTPException]
