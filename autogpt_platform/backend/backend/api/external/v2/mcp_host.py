"""The MCP server at an origin of its own, such as `https://mcp.agpt.co/mcp`.

With MCP_BASE_URL set, a request for that host reaches the MCP server at
`/mcp`, with or without the slash, and the server's protected resource
document, and nothing else: the platform's API and its OAuth server stay on
the platform's host. The server's URL on the platform's host keeps working.

Each URL names itself, in its document and in the 401 that points a client
there, because an MCP client drops a document that names another URL than the
one it used (RFC 9728 §3.3). Both URLs come from settings, never from the
request's Host header.
"""

import re

from starlette import status
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from starlette.websockets import WebSocketClose

from backend.api.external.v2.errors import error_response
from backend.api.external.v2.mcp_server import (
    MCP_RESOURCE_PATH,
    WELL_KNOWN_PROTECTED_RESOURCE_PATH,
    mcp_resource_url,
)
from backend.util.settings import Settings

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
_DEFAULT_PORTS = {"http": ":80", "https": ":443"}


def mcp_host_url() -> str | None:
    """The MCP server's URL on its own host, when it has one."""
    base = settings.config.mcp_base_url
    return f"{base}{MCP_HOST_PATH}" if base else None


def resource_url(scope: Scope) -> str:
    """The MCP server's URL as the request reached it."""
    host_url = mcp_host_url()
    return host_url if host_url and on_mcp_host(scope) else mcp_resource_url()


def on_mcp_host(scope: Scope) -> bool:
    """Whether the request is for the MCP server's own host."""
    base = settings.config.mcp_base_url
    if not base or scope["type"] not in ("http", "websocket"):
        return False
    scheme, _, netloc = base.partition("://")
    host = Headers(scope=scope).get("host", "")
    return _authority(host, scheme) == _authority(netloc, scheme)


def _authority(netloc: str, scheme: str) -> str:
    """A host and port as compared: lowercase, without the default port."""
    return netloc.lower().removesuffix(_DEFAULT_PORTS.get(scheme, ""))


class MCPHostMiddleware:
    """Serves the MCP host: maps its paths onto the platform app's, in place,
    and answers 404 to any other."""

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
        target = _PATHS.get(scope["path"].removeprefix(root))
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


def _naming_this_host(send: Send) -> Send:
    """Points a 401's or 403's `resource_metadata` at this host's document:
    FastMCP fixes the platform host's when it builds the server."""
    document = (
        f"{settings.config.mcp_base_url}{WELL_KNOWN_PROTECTED_RESOURCE}"
        f"{MCP_HOST_PATH}"
    ).encode()
    parameter = b'resource_metadata="' + document + b'"'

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
