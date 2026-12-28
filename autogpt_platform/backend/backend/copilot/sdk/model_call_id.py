"""The model's own id for the copilot MCP call now running.

The CLI names it in each MCP request's ``_meta`` (``claudecode/toolUseId``):
the tool_use id the chat saves the call and its result under. A call run under
it parks its approval card or held read under the id its rows carry, as on the
baseline engine, so the task keeper, Home, Otto's email and the chat's alert
find the card by the chat's call id.

Only the copilot server reads the request (``name_calls_from_requests``
puts a middleware on it that hands each call's id to its handler): the
External API's MCP server serves other clients through the same tool path,
and what their ``_meta`` says names no call of ours.
"""

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from typing import Any

from mcp.server.context import CallNext, ServerRequestContext
from mcp.server.lowlevel.server import Server
from mcp.types import RequestParamsMeta

_META_KEY = "claudecode/toolUseId"
# The id names files (``tool-outputs/<id>.json``) and keys, so an id that
# could reach outside them is not taken.
_CALL_ID = re.compile(r"[A-Za-z0-9_.:-]{1,256}")

_current: ContextVar[str | None] = ContextVar("sdk_model_call_id", default=None)
# The call id the MCP request now being served names, set by the middleware.
_named: ContextVar[str | None] = ContextVar("sdk_requested_call_id", default=None)


def name_calls_from_requests(server: Server) -> Server:
    """Hand each ``tools/call`` request's call id to the tool it runs, so
    ``model_call_from_request`` finds it. Only the copilot server gets this."""
    server.middleware.append(_hand_on_call_id)
    return server


@contextmanager
def model_call_from_request() -> Iterator[None]:
    """Run a copilot MCP handler under the call id its request names, or
    under none: never under one a call further out was running under."""
    token = _current.set(_requested())
    try:
        yield
    finally:
        _current.reset(token)


def model_call_id() -> str | None:
    """The model's id for the copilot MCP call now running; None outside one,
    or when its request named none."""
    return _current.get()


def _requested() -> str | None:
    return _named.get()


async def _hand_on_call_id(
    ctx: ServerRequestContext[Any, Any], call_next: CallNext
) -> Any:
    if ctx.method != "tools/call":
        return await call_next(ctx)
    token = _named.set(_call_id_in(ctx.meta))
    try:
        return await call_next(ctx)
    finally:
        _named.reset(token)


def _call_id_in(meta: RequestParamsMeta | None) -> str | None:
    call_id = meta.get(_META_KEY) if meta is not None else None
    if isinstance(call_id, str) and _CALL_ID.fullmatch(call_id):
        return call_id
    return None
