"""
MCP (Model Context Protocol) HTTP client.

Implements the MCP Streamable HTTP transport for listing tools and calling tools
on remote MCP servers. Uses JSON-RPC 2.0 over HTTP POST.

Handles both JSON and SSE (text/event-stream) response formats per the MCP spec.

The client is *dual-era*: it speaks the stateless ``2026-07-28`` revision and
falls back to the ``initialize``-handshake revisions (``2025-03-26``) for
servers that have not upgraded.  Era detection follows the spec's HTTP
backward-compatibility rules and is cached per server URL so legacy servers do
not pay for a failed modern probe on every connection.

References:
  https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http
  https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning
  https://modelcontextprotocol.io/specification/2025-03-26/basic/transports
"""

import asyncio
import json
import logging
import re
from collections.abc import Callable
from typing import Any, NoReturn
from urllib.parse import ParseResult

from pydantic import BaseModel, ConfigDict, Field

from backend.blocks.mcp.helpers import server_host
from backend.blocks.mcp.protocol import (
    CLIENT_INFO,
    ERROR_HEADER_MISMATCH,
    ERROR_METHOD_NOT_FOUND,
    ERROR_MISSING_CLIENT_CAPABILITY,
    ERROR_UNSUPPORTED_PROTOCOL_VERSION,
    HEADER_METHOD,
    HEADER_NAME,
    HEADER_PROTOCOL_VERSION,
    HEADER_SESSION_ID,
    LEGACY_PROTOCOL_VERSION,
    META_SERVER_INFO,
    MODERN_PROTOCOL_VERSION,
    RESULT_TYPE_COMPLETE,
    RESULT_TYPE_INPUT_REQUIRED,
    HeaderParam,
    InvalidHeaderAnnotation,
    MCPProtocolEra,
    MCPServerProtocol,
    build_request_meta,
    collect_header_params,
    era_cache,
    extract_header_params,
    is_modern_jsonrpc_error,
    jsonrpc_error_code,
    name_header_for,
    negotiate_version,
)
from backend.blocks.mcp.resource_metadata import (
    describes_server,
    is_as_secure_as,
    keeps_https,
    resource_metadata_url,
)
from backend.blocks.mcp.tool_pages import ReplyBytes, collect_tool_pages
from backend.util.request import (
    HTTPClientError,
    Requests,
    Response,
)

logger = logging.getLogger(__name__)

# HTTP statuses on which we must *not* guess the server's era: they say
# something about our credentials or rate, not about the protocol.
_NO_FALLBACK_STATUSES = frozenset({401, 403, 407, 429})
# Bound on ``input_required`` retries when the server only wants its
# ``requestState`` echoed back (no interactive input requested).
_MAX_INPUT_REQUIRED_RETRIES = 3
_DATED_VERSION_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# How many times ``Requests`` sends a throttled/5xx call. MCP calls run inside
# graph executions and chat turns, so they get the same small bound everywhere.
_HTTP_RETRY_ATTEMPTS = 3
# Bound on asking a server for its sign-in challenge and reading the metadata
# it links to, together. The well-known lookups still run when it is spent.
_LINKED_METADATA_TIMEOUT_SECONDS = 8
_PROBE_CLOSE_TIMEOUT_SECONDS = 2
_SUPPORTED_AUTH_SCHEMES = {
    "basic": "Basic",
    "bearer": "Bearer",
}


def _initialize_params() -> dict[str, Any]:
    return {
        "protocolVersion": LEGACY_PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": dict(CLIENT_INFO),
    }


def normalize_mcp_authorization(value: str) -> str:
    """Turn a user-supplied credential into a canonical Authorization value.

    Accepts a bare token (sent as Bearer for backward compatibility), an
    explicit ``Basic``/``Bearer`` prefix, or a complete ``Authorization:``
    header.  Runs once, where user input enters the system; stored values go
    through ``helpers.mcp_authorization_header`` and are never re-parsed.
    """
    candidate = value.strip()
    if any(ord(character) < 32 or ord(character) == 127 for character in candidate):
        raise ValueError("Authentication credential must be a single line.")
    if not candidate:
        raise ValueError("Authentication credential must not be blank.")

    header_name, separator, header_value = candidate.partition(":")
    included_header_name = (
        bool(separator) and header_name.strip().casefold() == "authorization"
    )
    if included_header_name:
        candidate = header_value.strip()
        if not candidate:
            raise ValueError("Authorization header must include a credential.")

    parts = candidate.split(None, 1)
    scheme_key = parts[0].casefold()
    known_scheme = scheme_key in _SUPPORTED_AUTH_SCHEMES
    remainder = parts[1].strip() if len(parts) == 2 else ""
    if known_scheme and remainder:
        scheme = _SUPPORTED_AUTH_SCHEMES[scheme_key]
        credential = remainder
    elif known_scheme:
        scheme_name = _SUPPORTED_AUTH_SCHEMES[scheme_key]
        raise ValueError(f"{scheme_name} authentication requires a credential.")
    elif included_header_name:
        raise ValueError(
            "Authorization header must use Basic or Bearer authentication."
        )
    else:
        scheme = "Bearer"
        credential = candidate

    if scheme == "Basic":
        # RFC 7617: the wire value is Base64 of user:password, so neither
        # character can appear in a valid credential.
        if ":" in credential:
            raise ValueError(
                "Basic authentication expects the Base64 of user:password, "
                "not the pair itself."
            )
        if " " in credential:
            raise ValueError("A Basic credential must not contain spaces.")

    return f"{scheme} {credential}"


class MCPTool(BaseModel):
    """Represents an MCP tool discovered from a server."""

    name: str
    description: str
    input_schema: dict[str, Any]


class MCPCallResult(BaseModel):
    """Result from calling an MCP tool."""

    content: list[dict[str, Any]] = Field(default_factory=list)
    structured_content: Any = None
    is_error: bool = False


class MCPClientError(Exception):
    """Raised when an MCP protocol error occurs. ``code`` is the JSON-RPC
    error code when the server sent one."""

    def __init__(self, message: str, code: int | None = None):
        super().__init__(message)
        self.code = code


class _Reply(BaseModel):
    """A decoded HTTP reply: status, parsed JSON-RPC body (if any), headers."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    status: int
    body: dict[str, Any] | None
    response: Response

    @property
    def result(self) -> Any:
        return self.body.get("result") if self.body else None

    @property
    def error_code(self) -> int | None:
        return jsonrpc_error_code(self.body)


class MCPClient:
    """
    Async HTTP client for the MCP Streamable HTTP transport.

    Communicates with MCP servers using JSON-RPC 2.0 over HTTP POST.
    Speaks both the stateless ``2026-07-28`` protocol and the legacy
    ``initialize``-handshake protocol; the era is detected on first contact
    (see :meth:`initialize`) and remembered per server URL.

    ``authorization`` is sent verbatim as the ``Authorization`` header; callers
    pass an already-canonical value.
    """

    def __init__(
        self,
        server_url: str,
        authorization: str | None = None,
        follow_redirects: bool = True,
        extra_url_validator: Callable[[ParseResult], ParseResult] | None = None,
    ):
        """*follow_redirects* exists for credential verification.

        A cross-host redirect correctly strips the ``Authorization`` header,
        so the target answers an unauthenticated request — which a caller
        checking "was this credential accepted?" would misread as a rejection.
        Such a caller should pass ``False`` and treat the resulting
        ``MCPClientError`` as "could not verify".

        *extra_url_validator* is applied to every URL the client requests of
        the server, redirects included, as ``Requests`` applies its own.
        """
        from backend.blocks.mcp.helpers import normalize_mcp_url

        self.server_url = normalize_mcp_url(server_url)
        self.authorization = authorization
        self.follow_redirects = follow_redirects
        self.extra_url_validator = extra_url_validator
        self._request_id = 0
        self._session_id: str | None = None
        self.era: MCPProtocolEra | None = None
        self.protocol_version: str | None = None
        self.server_info: dict[str, Any] = {}
        self.server_capabilities: dict[str, Any] = {}
        self._header_params: dict[str, list[HeaderParam]] = {}
        # Whether the last tool list stopped before the server's last page.
        self.tools_list_partial = False

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _build_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.authorization:
            headers["Authorization"] = self.authorization
        if self._session_id:
            headers[HEADER_SESSION_ID] = self._session_id
        return headers

    def _build_jsonrpc_request(
        self, method: str, params: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        req: dict[str, Any] = {
            "jsonrpc": "2.0",
            "method": method,
            "id": self._next_id(),
        }
        if params is not None:
            req["params"] = params
        return req

    @staticmethod
    def _parse_sse_response(text: str) -> dict[str, Any]:
        """Parse an SSE (text/event-stream) response body into JSON-RPC data.

        MCP servers may return responses as SSE with format:
            event: message
            data: {"jsonrpc":"2.0","result":{...},"id":1}

        We extract the last `data:` line that contains a JSON-RPC response
        (i.e. has an "id" field), which is the reply to our request.
        """
        last_data: dict[str, Any] | None = None
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("data:"):
                payload = stripped[len("data:") :].strip()
                if not payload:
                    continue
                try:
                    parsed = json.loads(payload)
                    # Only keep JSON-RPC responses (have "id"), skip notifications
                    if isinstance(parsed, dict) and "id" in parsed:
                        last_data = parsed
                except (json.JSONDecodeError, ValueError):
                    continue
        if last_data is None:
            raise MCPClientError("No JSON-RPC response found in SSE stream")
        return last_data

    # ───────────────────────── HTTP plumbing ─────────────────────────

    async def _post(
        self,
        payload: dict[str, Any],
        headers: dict[str, str],
        reply_bytes: ReplyBytes | None = None,
        max_body_bytes: int | None = None,
        retry_max_attempts: int = _HTTP_RETRY_ATTEMPTS,
    ) -> Response:
        """POST one JSON-RPC message and return the raw reply.

        Status handling is done by the caller: modern era detection needs to
        read the body of a ``400`` before deciding what it means.

        ``tools/call`` is never retried: a tool may have applied its side
        effect before the server answered with a retryable status, and the
        spec gives no idempotency guarantee for re-sending it.

        A 301 or 302 within the server's origin keeps the POST: the URL is
        sent without the trailing slash a user may have pasted, and a server
        that serves only that form, as nginx does a ``location /mcp/``,
        redirects there, where a GET is not the call that was made.

        The reply counts toward *reply_bytes*, and within its limit, as does
        each one that was answered by a retry. *max_body_bytes* cuts the body
        short, as ``Requests.request`` does.
        """
        requests = Requests(
            raise_for_status=False,
            retry_max_attempts=(
                1 if payload.get("method") == "tools/call" else retry_max_attempts
            ),
            extra_headers=headers,
            keep_post_on_same_origin_redirect=True,
            reply_bytes=reply_bytes,
            extra_url_validator=self.extra_url_validator,
        )
        return await requests.post(
            self.server_url,
            json=payload,
            allow_redirects=self.follow_redirects,
            max_body_bytes=max_body_bytes,
        )

    def _decode_reply(self, response: Response, *, strict: bool) -> _Reply:
        """Decode a reply body as JSON or SSE.

        With ``strict`` a body that isn't a JSON object raises; otherwise it
        yields ``body=None`` so era detection can treat it as "not a modern
        JSON-RPC error".
        """
        content_type = response.headers.get("content-type", "")
        body: Any = None
        try:
            if "text/event-stream" in content_type:
                body = self._parse_sse_response(response.text())
            elif response.content.strip():
                body = response.json()
        except MCPClientError:
            if strict:
                raise
        except Exception as e:
            if strict:
                raise MCPClientError(
                    f"MCP server returned non-JSON response: {e}"
                ) from e
        if strict and not isinstance(body, dict):
            raise MCPClientError(
                f"MCP server returned unexpected JSON type: {type(body).__name__}"
            )
        return _Reply(
            status=response.status,
            body=body if isinstance(body, dict) else None,
            response=response,
        )

    @staticmethod
    def _raise_jsonrpc_error(body: dict[str, Any]) -> NoReturn:
        error = body["error"]
        if isinstance(error, dict):
            code = error.get("code")
            raise MCPClientError(
                f"MCP server error [{error.get('code', '?')}]: "
                f"{error.get('message', 'Unknown error')}",
                code=code if isinstance(code, int) else None,
            )
        raise MCPClientError(f"MCP server error: {error}")

    # ───────────────────────── legacy era ─────────────────────────

    async def _send_legacy(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        reply_bytes: ReplyBytes | None = None,
    ) -> Any:
        """Legacy request: session header in, ``Mcp-Session-Id`` captured out."""
        payload = self._build_jsonrpc_request(method, params)
        try:
            response = await self._post(payload, self._build_headers(), reply_bytes)
        except asyncio.CancelledError:
            if method != "initialize":
                await self._try_send_cancelled(payload["id"], modern=False)
            raise
        response.raise_for_status()

        session_id = response.headers.get(HEADER_SESSION_ID)
        if session_id:
            self._session_id = session_id

        body = self._decode_reply(response, strict=True).body
        if body is None:
            raise MCPClientError("MCP server returned an empty response")
        if "error" in body:
            self._raise_jsonrpc_error(body)
        return body.get("result")

    async def _send_notification(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        *,
        retry_max_attempts: int = _HTTP_RETRY_ATTEMPTS,
    ) -> None:
        """Send a JSON-RPC notification (no id, no response expected), through
        a same-origin 301 or 302 as a POST, as ``_post`` sends a request."""
        headers = headers if headers is not None else self._build_headers()
        notification: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            notification["params"] = params
        requests = Requests(
            raise_for_status=False,
            retry_max_attempts=retry_max_attempts,
            extra_headers=headers,
            keep_post_on_same_origin_redirect=True,
            extra_url_validator=self.extra_url_validator,
        )
        await requests.post(
            self.server_url, json=notification, allow_redirects=self.follow_redirects
        )

    async def _try_send_cancelled(
        self,
        request_id: int,
        *,
        modern: bool,
        protocol_version: str | None = None,
        reason: str = "Client cancelled request",
    ) -> None:
        """Best-effort MCP ``notifications/cancelled`` with a short bound."""
        params: dict[str, Any] = {"requestId": request_id, "reason": reason}
        headers: dict[str, str] | None = None
        if modern:
            version = (
                protocol_version or self.protocol_version or MODERN_PROTOCOL_VERSION
            )
            params["_meta"] = build_request_meta(version)
            headers = self._modern_headers("notifications/cancelled", params, version)
        try:
            await asyncio.wait_for(
                self._send_notification(
                    "notifications/cancelled",
                    params,
                    headers=headers,
                    retry_max_attempts=1,
                ),
                timeout=2.0,
            )
        except BaseException:
            pass

    async def _legacy_initialize(self) -> dict[str, Any]:
        result = await self._send_legacy(
            "initialize",
            _initialize_params(),
        )
        # Send initialized notification (no response expected)
        await self._send_notification("notifications/initialized")
        result = result or {}
        # Only a dated version is echoed back and cached; anything else falls
        # back to the version we asked for.
        version = result.get("protocolVersion")
        self.protocol_version = (
            version
            if isinstance(version, str) and _DATED_VERSION_RE.fullmatch(version)
            else LEGACY_PROTOCOL_VERSION
        )
        result["protocolVersion"] = self.protocol_version
        self.server_info = result.get("serverInfo") or {}
        self.server_capabilities = result.get("capabilities") or {}
        return result

    # ───────────────────────── modern era ─────────────────────────

    @staticmethod
    def _server_info_from(result: Any) -> dict[str, Any] | None:
        """``io.modelcontextprotocol/serverInfo`` from a modern result's ``_meta``."""
        if not isinstance(result, dict):
            return None
        server_info = (result.get("_meta") or {}).get(META_SERVER_INFO)
        return server_info if isinstance(server_info, dict) else None

    def _modern_headers(
        self, method: str, params: dict[str, Any] | None, protocol_version: str
    ) -> dict[str, str]:
        headers = self._build_headers()
        headers.pop(HEADER_SESSION_ID, None)
        headers[HEADER_PROTOCOL_VERSION] = protocol_version
        headers[HEADER_METHOD] = method
        name = name_header_for(method, params)
        if name is not None:
            headers[HEADER_NAME] = name
        if method == "tools/call" and params:
            header_params = self._header_params.get(str(params.get("name")))
            if header_params:
                headers.update(
                    extract_header_params(header_params, params.get("arguments"))
                )
        return headers

    async def _post_modern(
        self,
        method: str,
        params: dict[str, Any] | None,
        protocol_version: str,
        reply_bytes: ReplyBytes | None = None,
    ) -> _Reply:
        body_params = dict(params or {})
        body_params["_meta"] = build_request_meta(protocol_version)
        payload = self._build_jsonrpc_request(method, body_params)
        headers = self._modern_headers(method, params, protocol_version)
        try:
            response = await self._post(payload, headers, reply_bytes)
        except asyncio.CancelledError:
            if method != "initialize":
                await self._try_send_cancelled(
                    payload["id"],
                    modern=True,
                    protocol_version=protocol_version,
                )
            raise
        return self._decode_reply(response, strict=False)

    def _adopt_negotiated_version(self, reply: _Reply) -> str:
        """Handle ``UnsupportedProtocolVersionError``: pick a shared version."""
        error = (reply.body or {}).get("error") or {}
        data = error.get("data") if isinstance(error, dict) else None
        supported = data.get("supported") if isinstance(data, dict) else None
        version = negotiate_version(supported)
        if version is None:
            raise MCPClientError(
                "MCP server does not support any protocol version this client "
                f"speaks (server offers: {supported or 'unknown'})"
            )
        self.protocol_version = version
        return version

    async def _send_modern(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        reply_bytes: ReplyBytes | None = None,
        _retried_version: bool = False,
        _retried_headers: bool = False,
    ) -> Any:
        version = self.protocol_version or MODERN_PROTOCOL_VERSION
        reply = await self._post_modern(method, params, version, reply_bytes)

        if reply.status in _NO_FALLBACK_STATUSES or reply.status >= 500:
            # Credential, rate-limit and server errors keep their HTTP meaning
            # even when they carry a JSON-RPC envelope, so the auth flows in
            # the routes and the copilot tool see the same exceptions as on
            # the legacy path.
            reply.response.raise_for_status()

        code = reply.error_code
        if code == ERROR_UNSUPPORTED_PROTOCOL_VERSION and not _retried_version:
            self._adopt_negotiated_version(reply)
            self._remember_era()
            return await self._send_modern(
                method,
                params,
                reply_bytes=reply_bytes,
                _retried_version=True,
                _retried_headers=_retried_headers,
            )

        if (
            code == ERROR_HEADER_MISMATCH
            and method == "tools/call"
            and params
            and not _retried_headers
        ):
            # The server's tool definition may have gained ``x-mcp-header``
            # annotations since we last listed tools: refresh and retry once.
            await self._refresh_header_params()
            return await self._send_modern(
                method,
                params,
                reply_bytes=reply_bytes,
                _retried_version=_retried_version,
                _retried_headers=True,
            )

        if code == ERROR_MISSING_CLIENT_CAPABILITY:
            raise MCPClientError(
                f"MCP server requires client capabilities this client does not "
                f"provide for {method}: "
                f"{(reply.body or {}).get('error', {}).get('data')}"
            )

        if reply.status == 404 and code == ERROR_METHOD_NOT_FOUND:
            raise MCPClientError(f"MCP server does not support {method}", code=code)

        if not reply.response.ok:
            if reply.body and "error" in reply.body:
                self._raise_jsonrpc_error(reply.body)
            reply.response.raise_for_status()

        if reply.body is None:
            # 2xx without a usable JSON-RPC body: surface the same errors the
            # strict decoder would have raised.
            self._decode_reply(reply.response, strict=True)
            raise MCPClientError("MCP server returned an empty response")

        if "error" in reply.body:
            self._raise_jsonrpc_error(reply.body)

        result = reply.body.get("result")
        result_type = result.get("resultType") if isinstance(result, dict) else None
        if result_type not in (None, RESULT_TYPE_COMPLETE, RESULT_TYPE_INPUT_REQUIRED):
            raise MCPClientError(
                f"MCP server returned unrecognized resultType {result_type!r}"
            )
        server_info = self._server_info_from(result)
        if server_info is not None:
            self.server_info = server_info
        return result

    async def _refresh_header_params(self) -> None:
        try:
            await self.list_tools()
        except Exception:
            logger.debug("Could not refresh MCP tool schemas", exc_info=True)

    @staticmethod
    def _discover_result_to_init(
        result: dict[str, Any], version: str
    ) -> dict[str, Any]:
        """Shape a ``server/discover`` result like an ``initialize`` result.

        Callers written against the legacy handshake read ``protocolVersion``
        and ``serverInfo`` from what :meth:`initialize` returns.
        """
        init = dict(result)
        init["protocolVersion"] = version
        init.setdefault("capabilities", {})
        init["serverInfo"] = MCPClient._server_info_from(result) or {}
        return init

    # ───────────────────────── era detection ─────────────────────────

    def _remember_era(self) -> None:
        if self.era is not None and self.protocol_version:
            era_cache.set(
                self.server_url,
                MCPServerProtocol(era=self.era, protocol_version=self.protocol_version),
            )

    def _forget_era(self) -> None:
        """Drop a cached era assumption that just failed, before re-probing."""
        era_cache.forget(self.server_url)
        self.era = None
        self.protocol_version = None
        self._session_id = None

    @staticmethod
    def _is_credential_or_rate_error(error: Exception) -> bool:
        return (
            isinstance(error, HTTPClientError)
            and error.status_code in _NO_FALLBACK_STATUSES
        )

    @classmethod
    def _is_discover_result(cls, result: Any) -> bool:
        """Does a ``server/discover`` reply look like a ``DiscoverResult``?

        The spec requires ``supportedVersions``; be as lenient as
        :meth:`_send_modern` is about ``resultType`` and accept any other
        member of the result too.  A legacy server never answers this method
        with a result, only with ``-32601``.
        """
        if not isinstance(result, dict):
            return False
        members = ("supportedVersions", "capabilities", "resultType", "instructions")
        return any(key in result for key in members) or (
            cls._server_info_from(result) is not None
        )

    async def _probe_modern(self) -> dict[str, Any] | None:
        """Send ``server/discover`` and classify the server's era.

        Returns the discover result when the server is modern, ``None`` when
        it is legacy.  Raises for auth/rate/5xx statuses because those say
        nothing about the era and callers already handle them.
        """
        version = MODERN_PROTOCOL_VERSION
        reply = await self._post_modern("server/discover", None, version)

        if reply.error_code == ERROR_UNSUPPORTED_PROTOCOL_VERSION:
            version = self._adopt_negotiated_version(reply)
            reply = await self._post_modern("server/discover", None, version)
            if reply.error_code == ERROR_UNSUPPORTED_PROTOCOL_VERSION:
                raise MCPClientError(
                    "MCP server rejected the protocol version it advertised"
                )

        if reply.status in _NO_FALLBACK_STATUSES or reply.status >= 500:
            reply.response.raise_for_status()

        if reply.response.ok:
            result = reply.result
            if self._is_discover_result(result):
                self.protocol_version = version
                return result
            if is_modern_jsonrpc_error(reply.body):
                self._raise_jsonrpc_error(reply.body or {})
            # A legacy server answering an unknown method with a JSON-RPC
            # error (``-32601``) or something else entirely.
            return None

        # 4xx: modern servers use 400 for header/version/capability errors and
        # 404 + -32601 for unknown methods.  server/discover is mandatory on
        # modern servers, so a -32601 means legacy.
        if is_modern_jsonrpc_error(reply.body):
            self._raise_jsonrpc_error(reply.body or {})
        return None

    async def initialize(self) -> dict[str, Any]:
        """
        Establish contact with the server using whichever protocol era it speaks.

        Modern servers (``2026-07-28``) are stateless: this sends
        ``server/discover`` and records the negotiated version.  Legacy servers
        get the ``initialize`` / ``notifications/initialized`` handshake.

        Returns an ``initialize``-shaped dict (``protocolVersion``,
        ``serverInfo``, ``capabilities``) in both cases.
        """
        if self.era is None:
            cached = era_cache.get(self.server_url)
            if cached is not None:
                self.era = cached.era
                self.protocol_version = cached.protocol_version

        if self.era is None:
            result = await self._probe_modern()
            if result is not None:
                self.era = MCPProtocolEra.MODERN
                self._remember_era()
                return self._finish_modern_init(result)
            self.era = MCPProtocolEra.LEGACY
            self.protocol_version = None
            result = await self._legacy_initialize()
            self._remember_era()
            return result

        # A cached era is an assumption.  If the matching handshake is rejected
        # for a protocol-shaped reason (the server rolled back or upgraded),
        # drop it and probe once from scratch.  Credential and rate-limit
        # errors say nothing about the era and propagate unchanged.
        if self.era is MCPProtocolEra.MODERN:
            try:
                result = await self._send_modern("server/discover")
            except (MCPClientError, HTTPClientError) as e:
                if self._is_credential_or_rate_error(e):
                    raise
                self._forget_era()
                return await self.initialize()
            return self._finish_modern_init(result if isinstance(result, dict) else {})

        try:
            result = await self._legacy_initialize()
        except (MCPClientError, HTTPClientError) as e:
            if self._is_credential_or_rate_error(e):
                raise
            self._forget_era()
            return await self.initialize()
        self._remember_era()
        return result

    def _finish_modern_init(self, result: dict[str, Any]) -> dict[str, Any]:
        version = self.protocol_version or MODERN_PROTOCOL_VERSION
        self.protocol_version = version
        self.server_capabilities = result.get("capabilities") or {}
        server_info = self._server_info_from(result)
        if server_info is not None:
            self.server_info = server_info
        return self._discover_result_to_init(result, version)

    # ───────────────────────── public API ─────────────────────────

    async def _send_request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        reply_bytes: ReplyBytes | None = None,
    ) -> Any:
        """Send a JSON-RPC request to the MCP server and return the result.

        Handles both ``application/json`` and ``text/event-stream`` responses
        as required by the MCP Streamable HTTP transport specification.
        Detects the server's protocol era on first use.
        """
        if self.era is None:
            await self.initialize()
        if self.era is MCPProtocolEra.MODERN:
            return await self._send_modern(method, params, reply_bytes=reply_bytes)
        return await self._send_legacy(method, params, reply_bytes=reply_bytes)

    async def discover_auth(
        self, follow_link: bool = True
    ) -> tuple[dict[str, Any] | None, bool]:
        """Probe the MCP server's OAuth metadata (RFC 9728 / MCP spec).

        Returns the metadata, and whether the server's own link led to it. With
        *follow_link* false only the well-known URLs are tried. The metadata is
        ``None`` if the server publishes none, otherwise a dict with:
          - ``authorization_servers``: list of authorization server URLs
          - ``resource``: the resource indicator URL (usually the MCP endpoint)
          - ``scopes_supported``: optional list of supported scopes

        The caller can then fetch the authorization server metadata to get
        ``authorization_endpoint``, ``token_endpoint``, etc.
        """
        from urllib.parse import urlparse

        parsed = urlparse(self.server_url)
        base = f"{parsed.scheme}://{parsed.netloc}"

        # The well-known URLs for protected-resource metadata (RFC 9728 §3.1)
        path = parsed.path.rstrip("/")
        well_known = [f"{base}/.well-known/oauth-protected-resource"]
        if path:
            well_known.insert(0, f"{base}/.well-known/oauth-protected-resource{path}")

        # The server's own link to its metadata comes first (RFC 9728 §5.1). It
        # is held to a stricter check than the well-known URLs, which are tried
        # in full when it fails, even if it names one of them.
        if follow_link:
            metadata = await self._linked_resource_metadata(well_known[0])
            if metadata:
                return metadata, True

        for url in well_known:
            metadata = await self._fetch_resource_metadata(url)
            if metadata:
                return metadata, False

        return None, False

    async def _linked_resource_metadata(
        self, first_well_known: str
    ) -> dict[str, Any] | None:
        """The metadata the server's 401 links to, if it describes the server.
        A link to *first_well_known* is left to the lookup that comes next."""
        host = server_host(self.server_url)
        # A client of its own, so the call carries no credential and leaves
        # this one's session alone.
        probe = MCPClient(
            self.server_url,
            follow_redirects=self.follow_redirects,
            extra_url_validator=keeps_https(self.server_url),
        )
        try:
            async with asyncio.timeout(_LINKED_METADATA_TIMEOUT_SECONDS):
                linked = await probe._challenged_metadata_url()
                if not linked or linked == first_well_known:
                    return None
                metadata = await self._fetch_resource_metadata(linked)
        except TimeoutError:
            logger.info("Gave up on a metadata link from %s: it took too long", host)
            return None
        finally:
            await probe._close_within(_PROBE_CLOSE_TIMEOUT_SECONDS)
        if metadata and describes_server(metadata, self.server_url):
            return metadata
        logger.info(
            "Not using the metadata %s links to: it could not be read or does "
            "not describe that server",
            host,
        )
        return None

    @staticmethod
    async def _fetch_resource_metadata(url: str) -> dict[str, Any] | None:
        requests = Requests(
            raise_for_status=False,
            retry_max_attempts=_HTTP_RETRY_ATTEMPTS,
            extra_url_validator=keeps_https(url),
        )
        try:
            resp = await requests.get(url)
            data = resp.json() if resp.status == 200 else None
        except Exception:
            return None
        if isinstance(data, dict) and "authorization_servers" in data:
            return data
        return None

    async def _challenged_metadata_url(self) -> str | None:
        """The metadata URL the server names when it refuses this client's call.

        Best-effort: a server that lets the call through or fails it has named
        nothing, so it is asked once. Any session it opens is left for the
        caller to close. The body is not waited for, since a server may hold an
        event stream open.
        """
        try:
            response = await self._post(
                self._build_jsonrpc_request("initialize", _initialize_params()),
                self._build_headers(),
                max_body_bytes=0,
                retry_max_attempts=1,
            )
        except Exception as e:
            logger.debug(
                "No sign-in challenge from %s: %s",
                server_host(self.server_url),
                type(e).__name__,
            )
            return None
        self._session_id = response.headers.get(HEADER_SESSION_ID)
        if response.status != 401:
            return None
        url = resource_metadata_url(response.headers.getall("WWW-Authenticate", []))
        return url if url and is_as_secure_as(url, self.server_url) else None

    async def _close_within(self, seconds: float) -> None:
        try:
            async with asyncio.timeout(seconds):
                await self.close()
        except TimeoutError:
            logger.debug("%s was slow to close", server_host(self.server_url))

    async def discover_auth_server_metadata(
        self, auth_server_url: str
    ) -> tuple[dict[str, Any], str] | None:
        """Fetch the OAuth Authorization Server Metadata (RFC 8414).

        Given an authorization server URL, returns the metadata dict, which
        holds ``authorization_endpoint``, ``token_endpoint``,
        ``registration_endpoint`` (for dynamic client registration),
        ``scopes_supported``, ``code_challenge_methods_supported`` and so on,
        paired with the issuer identifier that document is *required* to
        declare.

        RFC 8414 §3.3 ties the two together: the ``issuer`` in the document
        must be the URL the document was fetched for, minus the well-known
        path segment.  Which of the candidate URLs below answered therefore
        decides the expected issuer, and only the caller comparing against
        that exact value can tell a tenant apart from its own origin.
        """
        from urllib.parse import urlparse

        parsed = urlparse(auth_server_url)
        base = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"
        path = parsed.path.rstrip("/")

        # Try standard metadata endpoints (RFC 8414 and OpenID Connect) in the
        # order the MCP authorization spec lists them, each paired with the
        # issuer a document served there must declare.
        candidates = []
        if path and path != "/":
            candidates.append(
                (
                    f"{base}/.well-known/oauth-authorization-server{path}",
                    f"{base}{path}",
                )
            )
            candidates.append(
                (
                    f"{base}/.well-known/openid-configuration{path}",
                    f"{base}{path}",
                )
            )
            candidates.append(
                (
                    f"{base}{path}/.well-known/openid-configuration",
                    f"{base}{path}",
                )
            )
        candidates.append((f"{base}/.well-known/oauth-authorization-server", base))
        candidates.append((f"{base}/.well-known/openid-configuration", base))

        requests = Requests(
            raise_for_status=False,
            retry_max_attempts=_HTTP_RETRY_ATTEMPTS,
            extra_url_validator=keeps_https(auth_server_url),
        )
        for url, expected_issuer in candidates:
            try:
                resp = await requests.get(url)
                if resp.status == 200:
                    data = resp.json()
                    if isinstance(data, dict) and "authorization_endpoint" in data:
                        return data, expected_issuer
            except Exception:
                continue

        return None

    async def close(self) -> None:
        """Release server-side state, if the protocol era has any.

        Legacy servers may have minted an ``Mcp-Session-Id``; the transport
        spec asks clients to ``DELETE`` the session URL so the server can free
        it immediately instead of waiting for a timeout sweep.  Modern servers
        are stateless, so there is nothing to release.  Best-effort: failures
        are swallowed so a flaky close can't poison the caller's flow.
        """
        if not self._session_id:
            return
        cleared = False
        try:
            headers = self._build_headers()
            requests = Requests(
                raise_for_status=False,
                retry_max_attempts=_HTTP_RETRY_ATTEMPTS,
                extra_headers=headers,
                extra_url_validator=self.extra_url_validator,
            )
            response = await requests.delete(
                self.server_url, allow_redirects=self.follow_redirects
            )
            if response.status < 500 and response.status != 429:
                cleared = True
        except Exception:
            pass
        if cleared:
            self._session_id = None

    async def list_tools(self) -> list[MCPTool]:
        """
        Discover available tools from the MCP server.

        Returns a list of MCPTool objects with name, description, and input schema.
        On modern servers, tools whose ``x-mcp-header`` annotations are invalid
        are dropped (and logged), as the transport spec requires.
        Follows ``nextCursor`` across pages.
        """
        pages = await collect_tool_pages(
            self._send_request, server_host(self.server_url)
        )
        self.tools_list_partial = pages.cut_short
        tools = []
        for tool_data in pages.tools:
            name = tool_data.get("name", "")
            input_schema = tool_data.get("inputSchema", {})
            if self.era is MCPProtocolEra.MODERN:
                try:
                    self._header_params[name] = collect_header_params(input_schema)
                except InvalidHeaderAnnotation as e:
                    logger.warning(
                        "Dropping MCP tool %r from %s: invalid x-mcp-header (%s)",
                        name,
                        server_host(self.server_url),
                        e,
                    )
                    self._header_params.pop(name, None)
                    continue
            tools.append(
                MCPTool(
                    name=name,
                    # ``or ""``: a server may send an explicit ``null`` rather
                    # than omitting the key, and the model requires a string.
                    description=tool_data.get("description") or "",
                    input_schema=input_schema,
                )
            )
        return tools

    def _content_blocks(self, raw: Any) -> list[dict[str, Any]]:
        """Content blocks from a ``tools/call`` result, tolerating sloppy servers.

        Every item is an object per the spec.  A bare scalar would fail model
        validation and take the whole call down, so wrap it as a text block
        instead; ``parse_mcp_content`` then reads it the same way.
        """
        if not isinstance(raw, list):
            return []
        blocks: list[dict[str, Any]] = []
        for item in raw:
            if isinstance(item, dict):
                blocks.append(item)
            else:
                logger.warning(
                    "MCP server %s returned a %s content item, not an object; "
                    "treating it as text",
                    server_host(self.server_url),
                    type(item).__name__,
                )
                blocks.append({"type": "text", "text": str(item)})
        return blocks

    @staticmethod
    def _header_params_from_schema(
        tool_name: str, input_schema: dict[str, Any]
    ) -> list[HeaderParam]:
        try:
            return collect_header_params(input_schema)
        except InvalidHeaderAnnotation as e:
            # The same rule that drops the tool from ``list_tools``: a
            # spec-violating annotation makes the tool uncallable.
            raise MCPClientError(
                f"MCP tool '{tool_name}' has an invalid x-mcp-header "
                f"annotation and cannot be called: {e}"
            ) from e

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        input_schema: dict[str, Any] | None = None,
    ) -> MCPCallResult:
        """
        Call a tool on the MCP server.

        Args:
            tool_name: The name of the tool to call.
            arguments: The arguments to pass to the tool.
            input_schema: The tool's input schema, if the caller has it.  Lets
                the client mirror ``x-mcp-header`` parameters into headers
                without an extra ``tools/list`` round-trip.

        Returns:
            MCPCallResult with the tool's response content.
        """
        if input_schema is not None and tool_name not in self._header_params:
            if self.era is None:
                await self.initialize()
            if self.era is MCPProtocolEra.MODERN:
                self._header_params[tool_name] = self._header_params_from_schema(
                    tool_name, input_schema
                )

        params: dict[str, Any] = {"name": tool_name, "arguments": arguments}
        result = await self._send_request("tools/call", params)

        # Multi Round-Trip Requests: a modern server may hand back an interim
        # result.  We declare no elicitation/sampling/roots capability, so a
        # compliant server only ever asks us to echo ``requestState``.
        round_trips = 0
        while (
            isinstance(result, dict)
            and result.get("resultType") == RESULT_TYPE_INPUT_REQUIRED
        ):
            if result.get("inputRequests"):
                raise MCPClientError(
                    f"MCP tool '{tool_name}' requires interactive input "
                    "(elicitation/sampling) mid-execution, which is not "
                    "supported yet"
                )
            if round_trips >= _MAX_INPUT_REQUIRED_RETRIES:
                raise MCPClientError(
                    f"MCP tool '{tool_name}' kept requesting more input after "
                    f"{_MAX_INPUT_REQUIRED_RETRIES} extra round-trips; the "
                    "server may already have applied its side effects"
                )
            round_trips += 1
            retry_params = dict(params)
            if "requestState" in result:
                retry_params["requestState"] = result["requestState"]
            result = await self._send_request("tools/call", retry_params)

        if not result:
            return MCPCallResult(is_error=True)

        return MCPCallResult(
            content=self._content_blocks(result.get("content")),
            structured_content=result.get("structuredContent"),
            is_error=bool(result.get("isError", False)),
        )
