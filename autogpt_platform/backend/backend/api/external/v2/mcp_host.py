"""The MCP server at an origin of its own, such as `https://mcp.agpt.co/mcp`.

With MCP_BASE_URL set, a request for that host reaches the MCP server at
`/mcp`, with or without the slash, and the server's protected resource
document, and nothing else: the platform's API and its OAuth server stay on
the platform's host. The server's URL on the platform's host keeps working.
The host also answers Muse's ownership check, for the tokens the settings
list.

Each URL names itself, in its document and in the 401 that points a client
there, because an MCP client drops a document that names another URL than the
one it used (RFC 9728 §3.3). Both URLs come from settings, never from the
request's Host header.
"""

import re

from starlette import status
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.websockets import WebSocketClose

from backend.api.external.v2.errors import error_response
from backend.api.external.v2.mcp_server import (
    MCP_RESOURCE_PATH,
    WELL_KNOWN_PROTECTED_RESOURCE_PATH,
    mcp_resource_url,
)
from backend.util.settings import Settings, host_authority, url_authority

settings = Settings()

# Where the server answers on its own host, and where that URL's protected
# resource document is (RFC 9728 §3.1).
MCP_HOST_PATH = "/mcp"
WELL_KNOWN_PROTECTED_RESOURCE = "/.well-known/oauth-protected-resource"

# Each path the MCP host serves, and the platform app's path for it.
_PATHS = {
    MCP_HOST_PATH: f"{MCP_RESOURCE_PATH}/",
    f"{MCP_HOST_PATH}/": f"{MCP_RESOURCE_PATH}/",
    f"{WELL_KNOWN_PROTECTED_RESOURCE}{MCP_HOST_PATH}": WELL_KNOWN_PROTECTED_RESOURCE_PATH,
    # For a client that looks for the document only at the origin root.
    WELL_KNOWN_PROTECTED_RESOURCE: WELL_KNOWN_PROTECTED_RESOURCE_PATH,
}
_RESOURCE_METADATA = re.compile(rb'resource_metadata="[^"]*"')
# Where Meta's developer portal checks that whoever lists a connector in
# Muse's directory runs its MCP server: this path plus the token it issued.
MUSE_CHALLENGE_PATH = "/.well-known/muse-challenge/"
# Tokens the portal issued for AutoGPT Cloud, each answered only on the origin
# it was issued for. In the setting's default they would make every
# self-hosted MCP host answer AutoGPT's check; a self-hoster lists its own
# tokens in MUSE_CHALLENGE_TOKENS.
_ISSUED_MUSE_TOKENS: dict[str, frozenset[str]] = {"https://mcp.agpt.co": frozenset()}


def mcp_host_url() -> str | None:
    """The MCP server's URL on its own host, when it has one."""
    base = settings.config.mcp_base_url
    return f"{base}{MCP_HOST_PATH}" if base else None


def mcp_host_document_url() -> str:
    """Where the MCP host's protected resource document is. Only meaningful
    with MCP_BASE_URL set."""
    return (
        f"{settings.config.mcp_base_url}{WELL_KNOWN_PROTECTED_RESOURCE}"
        f"{MCP_HOST_PATH}"
    )


def resource_url(scope: Scope) -> str:
    """The MCP server's URL as the request reached it."""
    host_url = mcp_host_url()
    return host_url if host_url and on_mcp_host(scope) else mcp_resource_url()


def on_mcp_host(scope: Scope) -> bool:
    """Whether the request is for the MCP server's own host, compared as the
    settings compare it with the platform's and the frontend's."""
    base = settings.config.mcp_base_url
    if not base or scope["type"] not in ("http", "websocket"):
        return False
    return host_authority(Headers(scope=scope).get("host", "")) == url_authority(base)


class MCPHostMiddleware:
    """Serves the MCP host: maps its paths onto the platform app's, in place,
    answers Muse's ownership check, and answers 404 to any other path."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not on_mcp_host(scope):
            await self.app(scope, receive, send)
            return
        if scope["type"] == "websocket":
            await WebSocketClose()(scope, receive, send)
            return
        root = scope.get("root_path", "")
        path = scope["path"].removeprefix(root)
        if challenge := _muse_challenge(scope["method"], path):
            await challenge(scope, receive, send)
            return
        target = _PATHS.get(path)
        if target is None:
            response = error_response(status.HTTP_404_NOT_FOUND, "Not found")
            await response(scope, receive, send)
            return
        # In place, not on a copy: the platform app's body limit keeps this
        # scope and stands aside only if v2's own limit marks it.
        scope["path"] = root + target
        if "raw_path" in scope:
            scope["raw_path"] = scope["path"].encode()
        await self.app(scope, receive, _naming_this_host(send))


def _muse_challenge(method: str, path: str) -> PlainTextResponse | None:
    """The answer to Muse's ownership check, for a token the settings list.
    Any other token gets the host's 404: echoing it would let anyone claim the
    server in Meta's portal."""
    token = path.removeprefix(MUSE_CHALLENGE_PATH)
    issued = _ISSUED_MUSE_TOKENS.get(settings.config.mcp_base_url, frozenset())
    if (
        method not in ("GET", "HEAD")
        or token == path
        or (token not in settings.config.muse_challenge_tokens and token not in issued)
    ):
        return None
    # The platform's cache protection marks it no-store, like every answer.
    return PlainTextResponse(f"muse-challenge={token}")


def _naming_this_host(send: Send) -> Send:
    """Points a 401's or 403's `resource_metadata` at this host's document:
    FastMCP fixes the platform host's when it builds the server."""
    parameter = b'resource_metadata="' + mcp_host_document_url().encode() + b'"'

    async def send_naming_this_host(message: Message) -> None:
        if message["type"] == "http.response.start":
            message = {
                **message,
                "headers": [
                    (
                        name,
                        (
                            _RESOURCE_METADATA.sub(lambda _: parameter, value)
                            if name.lower() == b"www-authenticate"
                            else value
                        ),
                    )
                    for name, value in message.get("headers", [])
                ],
            }
        await send(message)

    return send_naming_this_host
