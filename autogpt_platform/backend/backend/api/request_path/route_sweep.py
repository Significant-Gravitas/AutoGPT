"""Every route of the web app, called the way its pages call it, for the sweeps
that check a rule against every route at once.

Each route is called as its pages would call it (``route_requests``): where a
parameter or a body field names something the caller's world holds (a
workflow, a run, a chat), it gets that row's id; anything else gets a plain
value of its type, so the route answers about real rows, and fails, if it
fails, on the same input for everyone.

An answer is read by what doesn't depend on which world it came from, so that
answers from two worlds built alike compare: the status, and for a JSON body
its shape (keys, list lengths, the type of each text and the value of each
flag and number), which of the world's rows it names, by their part in the
world, and its error message with those ids in it named the same way.

A route that raised, hung or answered 5xx gave no answer to compare, so a
sweep fails on it (`crashed`), whoever it gave it to, unless it needs a
service the test stack doesn't run (`NEEDS_A_SERVICE`). On the routes every
member uses (`ANCHORS`) a sweep also asks that the member got their answer,
so a change that refuses everyone can't pass as treating them alike.
"""

import asyncio
import json
import re
from collections.abc import Mapping
from typing import Any, Protocol

import httpx
from fastapi.routing import APIRoute
from pydantic import BaseModel

from backend.api.request_path.route_requests import request_for
from backend.api.rest_api import app

# Far above any route's answer here, so a route that hangs fails its row.
CALL_TIMEOUT = 30

# The routes a sweep leaves out, each with why.
NOT_CALLED: dict[str, str] = {
    "POST /api/chat/sessions/{session_id}/stream": (
        "starts a turn in the copilot executor, which no test here runs, and "
        "streams until the turn ends"
    ),
    "POST /api/chat/sessions/{session_id}/continue": (
        "starts a turn in the copilot executor, which no test here runs; the "
        "chat's deletion then waits for that turn to stop"
    ),
    "GET /api/chat/schema/tool-responses": (
        "exists only to put the tool responses' types in the OpenAPI schema, "
        "and answers 501 to every call"
    ),
    "POST /api/experts/avatars/generations": (
        "generates an image with the deployment's paid model key, which CI "
        "sets, and the request waits for it to finish"
    ),
}

# Routes whose answer needs a service the test stack doesn't run, each with
# which. They are called like every other route, and checked as every other
# is, but the error their call ends in for whoever gets that far, an
# exception or a 5xx, is that service missing rather than a crash.
NEEDS_A_SERVICE: dict[str, str] = {
    "POST /api/chat/sessions": (
        "a chat model provider: an Anthropic, OpenRouter or local model's key"
    ),
    "PUT /api/chat/sessions/{session_id}/connection": (
        "a chat model provider: an Anthropic, OpenRouter or local model's key"
    ),
    "POST /api/chat/sessions/{session_id}/desktop": "E2B, which runs the desktop",
    "POST /api/experts/{expert_id}/computer/desktop": "E2B, which runs the desktop",
    "POST /api/otto/ask": "the Otto service it forwards to (OTTO_API_URL)",
    "GET /api/integrations/ayrshare/sso_url": "Ayrshare, with the platform's key",
    "POST /api/credits/stripe_webhook": "Stripe, which signs the webhook",
    "POST /api/email/mailerlite/webhook": "MailerLite, which signs the webhook",
}

# Routes every member gets an answer from, about their own rows: the
# workflows and the library they see, their chat and their run.
ANCHORS = frozenset(
    {
        "GET /api/graphs",
        "GET /api/library/agents",
        "GET /api/chat/sessions/{session_id}",
        "GET /api/graphs/{graph_id}/executions/{graph_exec_id}",
    }
)

# Called after every other route: each ends the caller's access to the
# organization or team the other calls are made in.
ENDS_ACCESS = {
    "POST /api/orgs/{org_id}/workspaces/{ws_id}/leave",
    "POST /api/account/deletion",
}

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


class Route(BaseModel):
    method: str
    path: str

    @property
    def key(self) -> str:
        return f"{self.method} {self.path}"


class Answer(BaseModel):
    """What of a response a sweep compares."""

    status: int
    shape: Any = None
    names: list[str] = []
    detail: str = ""
    # Why there was no response at all: the route raised, or hung.
    crash: str = ""


class Caller(Protocol):
    """Someone a sweep calls the routes as, in their world."""

    def headers(self) -> dict[str, str]:
        """What the web app sends on their every call."""
        ...

    def values(self) -> dict[str, Any]:
        """A parameter or body field name, or ``METHOD path:name`` for one
        route's, to its value in their world."""
        ...

    def roles(self) -> dict[str, str]:
        """Each id in their world to its part there."""
        ...


def web_routes() -> list[Route]:
    """Every route of the web app, once per method."""
    return [
        Route(method=method, path=route.path)
        for route in app.routes
        if isinstance(route, APIRoute)
        for method in sorted(route.methods)
    ]


def sweep_order() -> list[Route]:
    """Every route a sweep calls, in the order it calls them: reads first,
    then changes, then deletions, then what ends the caller's access, so
    that nothing a call changes takes away what a later one is about."""
    keys = {route.key for route in web_routes()}
    listed = NOT_CALLED.keys() | NEEDS_A_SERVICE.keys() | ENDS_ACCESS | ANCHORS
    assert listed <= keys, f"listed routes the app doesn't have: {listed - keys}"
    assert not NOT_CALLED.keys() & (NEEDS_A_SERVICE.keys() | ANCHORS)
    return sorted(
        (route for route in web_routes() if route.key not in NOT_CALLED),
        key=_phase,
    )


async def answer(
    api: httpx.AsyncClient,
    route: Route,
    caller: Caller,
    unread: frozenset[str] = frozenset(),
) -> Answer:
    """*route* called as *caller*, its answer read with the fields named in
    *unread* left unread. A route that hangs or raises gives no response:
    its answer says which (`Answer.crash`)."""
    deadline = asyncio.timeout(CALL_TIMEOUT)
    try:
        async with deadline:
            return await _call(api, route, caller, unread)
    except Exception as error:
        if deadline.expired():
            return Answer(status=0, crash=f"no answer in {CALL_TIMEOUT}s")
        return Answer(status=0, crash=f"raised {type(error).__name__}")


def crashed(route: Route, *answers: Answer) -> str | None:
    """What says *route* crashed for one of *answers*: it raised, hung or
    answered 5xx. None when none did, or when it needs a service the test
    stack doesn't run (`NEEDS_A_SERVICE`)."""
    if route.key in NEEDS_A_SERVICE:
        return None
    broken = [
        got.crash or f"{got.status} {got.detail!r}"
        for got in answers
        if got.crash or got.status >= 500
    ]
    return f"{route.key}: crashed: {'; '.join(broken)}" if broken else None


def succeeded(got: Answer) -> bool:
    """Whether *got* is the route's success: a 2xx response."""
    return 200 <= got.status < 300


def _phase(route: Route) -> int:
    if route.key in ENDS_ACCESS:
        return 3
    if route.method == "DELETE":
        return 2
    return 0 if route.method == "GET" else 1


async def _call(
    api: httpx.AsyncClient, route: Route, caller: Caller, unread: frozenset[str]
) -> Answer:
    response = await api.request(
        **request_for(route.method, route.path, caller.values()),
        headers=caller.headers(),
    )
    return _read(response, caller.roles(), unread)


def _read(
    response: httpx.Response, roles: Mapping[str, str], unread: frozenset[str]
) -> Answer:
    try:
        body = response.json()
    except ValueError:
        return Answer(
            status=response.status_code,
            shape=response.headers.get("content-type", "").split(";")[0],
        )
    return Answer(
        status=response.status_code,
        shape=_shape(body, roles, unread),
        names=sorted(_names(body, roles)),
        detail=_detail(body, roles),
    )


def _shape(value: Any, roles: Mapping[str, str], unread: frozenset[str]) -> Any:
    if isinstance(value, dict):
        return {
            _key(key, roles): (
                "<unread>" if key in unread else _shape(item, roles, unread)
            )
            for key, item in sorted(value.items())
        }
    if isinstance(value, list):
        return sorted(
            (_shape(item, roles, unread) for item in value),
            key=lambda shape: json.dumps(shape, sort_keys=True),
        )
    # Flags and counts by value: in two worlds built alike, a flag or a count
    # that differs is something one of the two may do or see and the other
    # may not. A fraction is a measurement, how long something took.
    if isinstance(value, float):
        return "number"
    if value is None or isinstance(value, (bool, int)):
        return value
    return "str"


def _key(key: str, roles: Mapping[str, str]) -> str:
    if key in roles:
        return f"<{roles[key]}>"
    return "<id>" if _UUID.fullmatch(key) else key


def _names(value: Any, roles: Mapping[str, str]) -> set[str]:
    if isinstance(value, dict):
        return {
            name
            for key, item in value.items()
            for name in _names(key, roles) | _names(item, roles)
        }
    if isinstance(value, list):
        return {name for item in value for name in _names(item, roles)}
    if isinstance(value, str) and value in roles:
        return {roles[value]}
    return set()


def _detail(body: Any, roles: Mapping[str, str]) -> str:
    detail = body.get("detail") if isinstance(body, dict) else None
    if isinstance(detail, list):
        # A validation error: where and what, for each field.
        detail = "; ".join(
            f"{'.'.join(map(str, error.get('loc', [])))}: {error.get('msg')}"
            for error in detail
            if isinstance(error, dict)
        )
    if not isinstance(detail, str):
        return ""
    for value, role in roles.items():
        detail = detail.replace(value, f"<{role}>")
    return _UUID.sub("<id>", detail)
