from starlette.datastructures import Headers
from starlette.middleware.gzip import GZipMiddleware, GZipResponder, IdentityResponder
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# Responses smaller than this are sent as they are.
GZIP_MINIMUM_SIZE = 50_000
# A level that is cheap per byte, rather than Starlette's default of 9.
GZIP_COMPRESSION_LEVEL = 6
# Responses larger than this are sent uncompressed.
GZIP_MAX_RESPONSE_BYTES = 5 * 1024 * 1024


class BoundedGZipMiddleware(GZipMiddleware):
    """Starlette's GZip middleware with a bounded cost per response.

    A response is left uncompressed when its ``Content-Length``, or its first
    body chunk, is over ``max_size``. A streamed response without a length is
    held back until it ends or passes ``max_size``, so at most ``max_size``
    bytes are buffered: one that ends within the cap is compressed chunk by
    chunk, and one that passes it is sent uncompressed.

    A file download (a ``Content-Disposition`` header) is never held back or
    compressed, so its status goes out with its first chunk.

    An event stream is never compressed either, so its headers go out as soon
    as the app starts it, whether or not the client takes gzip. Starlette 0.52
    holds any response's headers until its first chunk, and the MCP server's
    stream for server messages sends nothing until a keep-alive ping 15 s in.
    Starlette 1.10 sends an event stream's headers at once itself, so once the
    pinned version does, ``_IdentityResponder`` and the event-stream check can
    go.
    """

    def __init__(
        self,
        app: ASGIApp,
        minimum_size: int = GZIP_MINIMUM_SIZE,
        compresslevel: int = GZIP_COMPRESSION_LEVEL,
        max_size: int = GZIP_MAX_RESPONSE_BYTES,
    ) -> None:
        super().__init__(app, minimum_size=minimum_size, compresslevel=compresslevel)
        self.max_size = max_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        responder: ASGIApp
        if "gzip" in Headers(scope=scope).get("Accept-Encoding", ""):
            responder = _BoundedGZipResponder(
                self.app, self.minimum_size, self.compresslevel, self.max_size
            )
        else:
            responder = _IdentityResponder(self.app, self.minimum_size)
        await responder(scope, receive, send)


class _IdentityResponder(IdentityResponder):
    """Starlette's responder for a client that takes no gzip, which adds the
    vary header, but with an event stream's headers sent at once."""

    def __init__(self, app: ASGIApp, minimum_size: int) -> None:
        super().__init__(app, minimum_size)
        self.passthrough = False

    async def send_with_compression(self, message: Message) -> None:
        if self.passthrough or _starts_event_stream(message):
            self.passthrough = True
            await self.send(message)
            return
        await super().send_with_compression(message)


class _BoundedGZipResponder(GZipResponder):
    def __init__(
        self, app: ASGIApp, minimum_size: int, compresslevel: int, max_size: int
    ) -> None:
        super().__init__(app, minimum_size, compresslevel=compresslevel)
        self.max_size = max_size
        self.passthrough = False
        self.length_unknown = False
        self.pending: list[Message] = []
        self.pending_size = 0

    async def send_with_compression(self, message: Message) -> None:
        if self.passthrough:
            await self.send(message)
            return
        if message["type"] == "http.response.start":
            declared_length = _declared_length(message)
            is_file = "content-disposition" in Headers(raw=message["headers"])
            if (
                declared_length > self.max_size
                or is_file
                or _starts_event_stream(message)
            ):
                self.passthrough = True
                await self.send(message)
                return
            self.length_unknown = declared_length < 0
            await super().send_with_compression(message)
            return
        if (
            message["type"] != "http.response.body"
            or self.started
            or self.content_encoding_set
            or self.partial_response
            or self.content_type_is_excluded
        ):
            await super().send_with_compression(message)
            return
        if not self.length_unknown:
            if len(message.get("body", b"")) > self.max_size:
                await self._send_uncompressed([message])
                return
            await super().send_with_compression(message)
            return
        self.pending.append(message)
        self.pending_size += len(message.get("body", b""))
        if self.pending_size > self.max_size:
            await self._send_uncompressed(self.pending)
            return
        if message.get("more_body", False):
            return
        pending, self.pending = self.pending, []
        for pending_message in pending:
            await super().send_with_compression(pending_message)

    async def _send_uncompressed(self, messages: list[Message]) -> None:
        self.passthrough = True
        self.started = True
        self.pending = []
        await self.send(self.initial_message)
        for message in messages:
            await self.send(message)


def _starts_event_stream(message: Message) -> bool:
    """Whether a message starts an event stream, which is never compressed. A
    media type is read in any case, and without its parameters."""
    if message["type"] != "http.response.start":
        return False
    content_type = Headers(raw=message.get("headers", [])).get("content-type", "")
    return content_type.partition(";")[0].strip().lower() == "text/event-stream"


def _declared_length(start_message: Message) -> int:
    """The response's ``Content-Length``, or -1 when it has none."""
    value = Headers(raw=start_message["headers"]).get("content-length", "")
    return int(value) if value.isdigit() else -1
