"""The fake MCP server a journeys stack points workflows and AutoPilot at.

It speaks both eras of the Model Context Protocol the platform's client does
(``backend/blocks/mcp/client.py``), each at an endpoint of its own under a key
the journey picks, so a journey's calls are its own:

- ``POST /mcp/modern/<key>``: the stateless ``2026-07-28`` revision. Each
  request carries its protocol version and client capabilities in
  ``params._meta`` and repeats its method, and a tool call's tool, in the
  ``MCP-Protocol-Version``, ``Mcp-Method`` and ``Mcp-Name`` headers;
  ``server/discover`` says what the server speaks. A request that breaks one
  of those rules gets the error the revision gives it.
- ``POST /mcp/legacy/<key>``: the ``2025-03-26`` revision. ``initialize``
  starts a session (``Mcp-Session-Id``) that each later request carries, and
  ``DELETE`` ends it. A request outside a session gets a plain-text 400, as
  the reference SDKs answer, and so does a modern ``server/discover``: that
  is how the platform's client tells the eras apart.

Both list the same tools:

- ``add``: the sum of ``a`` and ``b``.
- ``fail``: a tool error (``isError``), every time.
- ``unavailable``: the call gets HTTP 503, as from a server that went down.
- ``hang_up``: the fake closes the connection without answering the call.

A key starting ``catalog-`` lists 275 tools instead, about as many and as
large as Higgsfield's: those four first, then tools named in Higgsfield's
largest name families, with ``list_projects`` at position 111, where
Higgsfield lists it. ``list_projects`` answers two projects; the rest answer
``ran <name>``.

``GET /__mcp__/calls?key=<key>`` lists the requests made to a key's
endpoints, oldest first: the era, whether it came over TLS, the HTTP and
JSON-RPC methods, a tool call's tool and arguments, the session and
protocol-version headers, how the fake answered and how many bytes it sent.
"""

import base64
import binascii
import json
import logging
import re
import threading
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache, cached_property
from http import HTTPStatus
from typing import Any
from urllib.parse import parse_qs

logger = logging.getLogger("scripted_model.fake_mcp")

PREFIX = "/mcp/"
CALLS_PATH = "/__mcp__/calls"
ENDPOINT = re.compile(r"^/mcp/(modern|legacy)/([A-Za-z0-9_-]{1,64})$")

MODERN_VERSION = "2026-07-28"
LEGACY_VERSION = "2025-03-26"
SERVER_NAMES = {
    "modern": f"Journey MCP {MODERN_VERSION}",
    "legacy": f"Journey MCP {LEGACY_VERSION}",
}

META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"

# JSON-RPC error codes: the base protocol's, then those the 2026-07-28
# revision reserves.
PARSE_ERROR = -32700
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
HEADER_MISMATCH = -32020
UNSUPPORTED_PROTOCOL_VERSION = -32022

FAILURE = "The fake MCP server refused this call on purpose."
UNAVAILABLE = "The fake MCP server is down for this call."
NO_SESSION = "Bad Request: No valid session ID provided"

# Enough for a journeys run; the oldest go first.
CALL_LIMIT = 5000
SESSION_LIMIT = 5000

TOOLS: list[dict[str, Any]] = [
    {
        "name": "add",
        "description": "Add two numbers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "number", "description": "The first number"},
                "b": {"type": "number", "description": "The second number"},
            },
            "required": ["a", "b"],
        },
    },
    {
        "name": "fail",
        "description": "Answers every call with a tool error.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "unavailable",
        "description": "Answers every call with HTTP 503, as a server that went down.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "hang_up",
        "description": "Closes the connection without answering the call.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]

CATALOG_KEY_PREFIX = "catalog-"
CATALOG_SIZE = 275
# Higgsfield's largest name families, measured on 2026-12-18.
CATALOG_FAMILIES = (
    "scene",
    "get",
    "gpu",
    "ads",
    "show",
    "list",
    "editing",
    "tiktok",
    "canvas",
    "generate",
    "elements",
    "create",
    "marketing",
    "workspace",
    "ai",
    "update",
    "publish",
    "media",
    "website",
    "meta",
)
CATALOG_NOUNS = (
    "assets",
    "folders",
    "presets",
    "jobs",
    "styles",
    "templates",
    "comments",
    "campaigns",
    "voices",
    "clips",
    "frames",
    "rooms",
    "models",
    "credits",
)
PROJECTS_TOOL = "list_projects"
PROJECTS_POSITION = 111
PROJECTS = [
    {"id": "proj-summer", "name": "Summer launch"},
    {"id": "proj-brand", "name": "Brand refresh"},
]
# Higgsfield's largest schema is 42 KB and its longest description 7 KB.
LARGE_SCHEMA_TOOL = "scene_frames"
LONG_DESCRIPTION_TOOL = "get_presets"
_FILLER = (
    "Each item comes back with its id, name, owner, status and the time it "
    "last changed, newest first. "
)


@dataclass(frozen=True)
class Answer:
    status: HTTPStatus
    # How the call went, for the calls list.
    outcome: str
    # A JSON body, else ``text`` as plain text.
    body: Any = None
    text: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    # Close the connection without answering.
    hang_up: bool = False

    @cached_property
    def data(self) -> bytes:
        """The body as sent; nothing when the fake hangs up."""
        if self.hang_up:
            return b""
        if self.body is None:
            return self.text.encode()
        return json.dumps(self.body).encode()


def serves(path: str) -> bool:
    return path.startswith(PREFIX) or path == CALLS_PATH


class FakeMCP:
    def __init__(self) -> None:
        self._calls: deque[dict[str, Any]] = deque(maxlen=CALL_LIMIT)
        # (key, session id), oldest first.
        self._sessions: OrderedDict[tuple[str, str], None] = OrderedDict()
        self._lock = threading.Lock()

    def handle(
        self,
        method: str,
        path: str,
        query: str,
        body: bytes,
        headers: Mapping[str, str],
        tls: bool = False,
    ) -> Answer:
        """``headers`` with lower-cased names; ``tls`` when the request came
        over the TLS port."""
        if path == CALLS_PATH:
            return self._calls_answer(method, query)
        endpoint = ENDPOINT.match(path)
        if endpoint is None:
            return Answer(
                HTTPStatus.NOT_FOUND,
                "no endpoint",
                {
                    "error": f"the fake MCP server answers at /mcp/<era>/<key>, not {path}"
                },
            )
        era, key = endpoint.groups()
        catalog = key.startswith(CATALOG_KEY_PREFIX)
        message: Any = None
        if method == "DELETE":
            answer = self._end_session(era, key, headers)
        elif method != "POST":
            # No server-sent event stream to open with a GET.
            answer = Answer(
                HTTPStatus.METHOD_NOT_ALLOWED, "not allowed", text="Method Not Allowed"
            )
        else:
            message = _json(body)
            if not isinstance(message, dict):
                answer = _error(
                    None, PARSE_ERROR, "Parse error", HTTPStatus.BAD_REQUEST
                )
            elif era == "modern":
                answer = _modern(message, headers, catalog)
            else:
                answer = self._legacy(key, message, headers, catalog)
        self._record(era, key, tls, method, message, headers, answer)
        return answer

    def calls(self, key: str) -> list[dict[str, Any]]:
        """The requests made to the key's endpoints, oldest first."""
        with self._lock:
            return [dict(call) for call in self._calls if call["key"] == key]

    def _legacy(
        self,
        key: str,
        message: dict[str, Any],
        headers: Mapping[str, str],
        catalog: bool,
    ) -> Answer:
        request_id = message.get("id")
        if message.get("method") == "initialize":
            session = uuid.uuid4().hex
            with self._lock:
                self._sessions[(key, session)] = None
                while len(self._sessions) > SESSION_LIMIT:
                    self._sessions.popitem(last=False)
            return _result(
                request_id,
                {
                    "protocolVersion": LEGACY_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": SERVER_NAMES["legacy"], "version": "1.0.0"},
                },
                headers={"Mcp-Session-Id": session},
            )
        with self._lock:
            in_session = (key, headers.get("mcp-session-id", "")) in self._sessions
        if not in_session:
            return Answer(HTTPStatus.BAD_REQUEST, "no session", text=NO_SESSION)
        if "id" not in message:
            return Answer(HTTPStatus.ACCEPTED, "accepted")
        method = message.get("method")
        if method == "tools/list":
            return _result(request_id, {"tools": _tools(catalog)})
        if method == "tools/call":
            params = message.get("params") or {}
            return _call(request_id, params, modern=False, catalog=catalog)
        return _error(request_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    def _end_session(self, era: str, key: str, headers: Mapping[str, str]) -> Answer:
        if era == "modern":
            # Stateless: there is no session to end.
            return Answer(
                HTTPStatus.METHOD_NOT_ALLOWED, "not allowed", text="Method Not Allowed"
            )
        session = (key, headers.get("mcp-session-id", ""))
        with self._lock:
            ended = session in self._sessions
            self._sessions.pop(session, None)
        if ended:
            return Answer(HTTPStatus.OK, "session ended")
        return Answer(HTTPStatus.NOT_FOUND, "unknown session", text="Session not found")

    def _record(
        self,
        era: str,
        key: str,
        tls: bool,
        method: str,
        message: Any,
        headers: Mapping[str, str],
        answer: Answer,
    ) -> None:
        rpc = message if isinstance(message, dict) else {}
        params = rpc.get("params") if isinstance(rpc.get("params"), dict) else {}
        is_call = rpc.get("method") == "tools/call"
        call = {
            "at": time.time(),
            "key": key,
            "era": era,
            "tls": tls,
            "http": method,
            "method": rpc.get("method"),
            "tool": params.get("name") if is_call else None,
            "arguments": params.get("arguments") if is_call else None,
            "session": headers.get("mcp-session-id"),
            "protocol_version": headers.get("mcp-protocol-version"),
            "status": None if answer.hang_up else int(answer.status),
            "outcome": answer.outcome,
            "bytes": len(answer.data),
        }
        with self._lock:
            self._calls.append(call)
        logger.info(
            "fake MCP %s %s %s %s: %s",
            era,
            method,
            call["method"] or "-",
            call["tool"] or "",
            answer.outcome,
        )

    def _calls_answer(self, method: str, query: str) -> Answer:
        if method != "GET":
            return Answer(
                HTTPStatus.METHOD_NOT_ALLOWED,
                "not allowed",
                {"error": f"{method} {CALLS_PATH}"},
            )
        key = parse_qs(query).get("key", [""])[-1]
        if not key:
            return Answer(
                HTTPStatus.BAD_REQUEST,
                "no key",
                {"error": "name the endpoint's key: ?key=<key>"},
            )
        return Answer(HTTPStatus.OK, "listed", {"calls": self.calls(key)})


def _modern(
    message: dict[str, Any], headers: Mapping[str, str], catalog: bool
) -> Answer:
    request_id = message.get("id")
    if "id" not in message:
        return Answer(HTTPStatus.ACCEPTED, "accepted")
    method = message.get("method")
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
    version = meta.get(META_PROTOCOL_VERSION)
    if not version or META_CLIENT_CAPABILITIES not in meta:
        return _error(
            request_id,
            INVALID_PARAMS,
            "Missing required _meta fields",
            HTTPStatus.BAD_REQUEST,
        )
    if version != MODERN_VERSION:
        return _error(
            request_id,
            UNSUPPORTED_PROTOCOL_VERSION,
            "Unsupported protocol version",
            HTTPStatus.BAD_REQUEST,
            data={"supported": [MODERN_VERSION], "requested": version},
        )
    mismatch = _header_mismatch(method, params, version, headers)
    if mismatch:
        return _error(
            request_id,
            HEADER_MISMATCH,
            f"Header mismatch: {mismatch}",
            HTTPStatus.BAD_REQUEST,
        )
    if method == "server/discover":
        return _result(
            request_id,
            _modern_result(
                {
                    "supportedVersions": [MODERN_VERSION],
                    "capabilities": {"tools": {"listChanged": False}},
                    "instructions": "A fake MCP server for journeys.",
                }
            ),
        )
    if method == "tools/list":
        return _result(request_id, _modern_result({"tools": _tools(catalog)}))
    if method == "tools/call":
        return _call(request_id, params, modern=True, catalog=catalog)
    return _error(
        request_id,
        METHOD_NOT_FOUND,
        f"Method not found: {method}",
        HTTPStatus.NOT_FOUND,
    )


def _header_mismatch(
    method: Any, params: dict[str, Any], version: str, headers: Mapping[str, str]
) -> str | None:
    """Which mirrored header disagrees with the body, if one does."""
    if headers.get("mcp-protocol-version") != version:
        return "MCP-Protocol-Version missing or wrong"
    if headers.get("mcp-method") != method:
        return "Mcp-Method missing or wrong"
    if method == "tools/call" and _header_value(headers.get("mcp-name")) != params.get(
        "name"
    ):
        return "Mcp-Name missing or wrong"
    return None


def _call(
    request_id: Any, params: dict[str, Any], *, modern: bool, catalog: bool
) -> Answer:
    name = params.get("name")
    arguments = params.get("arguments")
    arguments = arguments if isinstance(arguments, dict) else {}
    if name == "add":
        numbers = [arguments.get("a"), arguments.get("b")]
        if not all(_is_number(n) for n in numbers):
            return _tool_result(
                request_id, "add needs two numbers, a and b.", True, modern
            )
        return _tool_result(
            request_id, json.dumps(numbers[0] + numbers[1]), False, modern
        )
    if name == "fail":
        return _tool_result(request_id, FAILURE, True, modern)
    if name == "unavailable":
        return Answer(HTTPStatus.SERVICE_UNAVAILABLE, "unavailable", text=UNAVAILABLE)
    if name == "hang_up":
        return Answer(HTTPStatus.OK, "hung up", hang_up=True)
    if catalog and name == PROJECTS_TOOL:
        projects = json.dumps({"projects": PROJECTS})
        return _tool_result(request_id, projects, False, modern)
    if catalog and any(tool["name"] == name for tool in catalog_tools()):
        return _tool_result(request_id, f"ran {name}", False, modern)
    return _tool_result(request_id, f"Unknown tool: {name}", True, modern)


def _tools(catalog: bool) -> list[dict[str, Any]]:
    return catalog_tools() if catalog else TOOLS


@cache
def catalog_tools() -> list[dict[str, Any]]:
    """The 275 tools a ``catalog-`` key lists, the same on every call."""
    names = [
        f"{family}_{noun}" for family in CATALOG_FAMILIES for noun in CATALOG_NOUNS
    ]
    names = names[: CATALOG_SIZE - len(TOOLS) - 1]
    names.insert(PROJECTS_POSITION - len(TOOLS) - 1, PROJECTS_TOOL)
    return TOOLS + [_catalog_tool(name) for name in names]


def _catalog_tool(name: str) -> dict[str, Any]:
    description = f"{name.replace('_', ' ').capitalize()} for the account. "
    description += _FILLER * (70 if name == LONG_DESCRIPTION_TOOL else 16)
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {
            argument: {"type": "string", "description": _FILLER}
            for argument in ("workspace_id", "cursor", "limit", "fields")
        },
    }
    if name == LARGE_SCHEMA_TOOL:
        schema["properties"]["operations"] = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    f"setting_{index}": {"type": "string", "description": _FILLER}
                    for index in range(270)
                },
            },
        }
    return {"name": name, "description": description, "inputSchema": schema}


def _tool_result(request_id: Any, text: str, is_error: bool, modern: bool) -> Answer:
    result: dict[str, Any] = {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }
    return _result(
        request_id,
        _modern_result(result) if modern else result,
        outcome="tool error" if is_error else "result",
    )


def _modern_result(result: dict[str, Any]) -> dict[str, Any]:
    return {
        **result,
        "resultType": "complete",
        "_meta": {
            META_SERVER_INFO: {"name": SERVER_NAMES["modern"], "version": "1.0.0"}
        },
    }


def _result(
    request_id: Any,
    result: dict[str, Any],
    headers: dict[str, str] | None = None,
    outcome: str = "result",
) -> Answer:
    return Answer(
        HTTPStatus.OK,
        outcome,
        {"jsonrpc": "2.0", "id": request_id, "result": result},
        headers=headers or {},
    )


def _error(
    request_id: Any,
    code: int,
    message: str,
    status: HTTPStatus = HTTPStatus.OK,
    data: Any = None,
) -> Answer:
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    return Answer(
        status, f"error {code}", {"jsonrpc": "2.0", "id": request_id, "error": error}
    )


def _header_value(value: str | None) -> str | None:
    """A ``Mcp-Name`` value as sent: plain, or ``=?base64?...?=``."""
    if value and value.startswith("=?base64?") and value.endswith("?="):
        try:
            return base64.b64decode(value[9:-2], validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            return value
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _json(body: bytes) -> Any:
    try:
        return json.loads(body or b"null")
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
