"""Reading an E2B sandbox's output and files with a size limit applied while reading."""

import logging
from collections.abc import AsyncIterator
from typing import Any, TypeVar
from urllib.parse import urlsplit

import httpx
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from e2b import AsyncSandbox, CommandResult, ConnectionConfig
from e2b.api import proxy_to_config
from e2b.api.client_async import get_pyqwest_transport
from e2b.envd.api import ENVD_API_FILES_ROUTE
from e2b.envd.client_async import PlainHTTPErrorTransport
from e2b_code_interpreter import AsyncSandbox as AsyncCodeSandbox
from pyqwest import Client, Request, Response

# For one command or one run_code call: its streams and results together.
MAX_SANDBOX_OUTPUT_SIZE = 10 * 1024 * 1024
# For one streamed answer of the box's daemon, whatever its messages hold: output
# is base64 in JSON, a third longer, and the rest is room for the framing.
MAX_SANDBOX_RESPONSE_SIZE = 2 * MAX_SANDBOX_OUTPUT_SIZE
# For one message, and any answer that is not a stream: the SDK buffers a
# message whole and decodes it in one go. The daemon sends output in 32 KiB.
MAX_SANDBOX_MESSAGE_SIZE = 1024 * 1024
_STREAM_CONTENT_TYPE = "application/connect+"
_ENVELOPE_HEADER_SIZE = 5

S = TypeVar("S", bound=AsyncSandbox)

logger = logging.getLogger(__name__)


class SandboxOutputLimitError(ValueError):
    """A sandbox sent back more than the limit on what was being read."""


async def run_sandbox_command(
    sandbox: AsyncSandbox, command: str, **kwargs: Any
) -> CommandResult:
    """``sandbox.commands.run`` in the foreground, given up on past the limit
    with ``SandboxOutputLimitError``: a callback that raises ends the SDK's
    reading of the stream. Other keywords go to ``commands.run``."""
    # The host only names the box in a refusal's log line, and this takes any
    # object with a ``commands.run``, so it is read without requiring it.
    limit = _OutputLimit(host=_host_of(getattr(sandbox, "envd_api_url", "")))
    return await sandbox.commands.run(
        command, on_stdout=limit, on_stderr=limit, **kwargs
    )


async def read_sandbox_file(
    sandbox: AsyncSandbox, path: str, max_bytes: int, **kwargs: Any
) -> bytes:
    """At most ``max_bytes + 1`` bytes of *path*: a result longer than
    *max_bytes* means the file is over the limit. Other keywords go to
    ``files.read``."""
    data = bytearray()
    stream = await sandbox.files.read(path, format="stream", **kwargs)
    async with stream:
        async for chunk in stream:
            data += chunk[: max_bytes + 1 - len(data)]
            if len(data) > max_bytes:
                break
    return bytes(data)


def limit_sandbox_responses(sandbox: S) -> S:
    """Limit every answer of the daemon in *sandbox* while it is read: its RPCs
    (commands, PTYs, file listings) and its file API, all but a file itself,
    which ``read_sandbox_file`` limits. Returns *sandbox*.

    The daemon runs in the box, so it is trusted no more than a command's
    output, while the SDK reads its answers without a limit of its own.
    """
    http_client = Client(
        PlainHTTPErrorTransport(_LimitedTransport(sandbox.connection_config))
    )
    services = (sandbox.commands, sandbox.files, sandbox.pty)
    for service in services:
        # The SDK takes no transport from its caller.
        service._rpc._http_client = http_client
    for api in _envd_http_clients(sandbox):
        # Uncompressed, so the counter sees what the SDK will decode.
        api.headers["accept-encoding"] = "identity"
        api.event_hooks["response"].append(_count_api_body)
    return sandbox


def _envd_http_clients(sandbox: object) -> list[httpx.AsyncClient]:
    """Every file API client the SDK keeps on the box, found rather than named:
    an SDK version that adds one (2.64.0 added the filesystem's download client)
    must not leave it unlimited because nobody listed it here."""
    found: list[httpx.AsyncClient] = []
    seen: set[int] = set()
    todo: list[object] = [sandbox]
    while todo:
        for value in vars(todo.pop()).values():
            if id(value) in seen:
                continue
            seen.add(id(value))
            if isinstance(value, httpx.AsyncClient):
                found.append(value)
            elif type(value).__module__.startswith("e2b.") and hasattr(
                value, "__dict__"
            ):
                todo.append(value)
    return found


class OutputLimitedCodeSandbox(AsyncCodeSandbox):
    """The code interpreter sandbox, with ``run_code`` given up on past the limit.

    The response body is counted as it arrives, rather than the messages
    ``run_code`` hands its callbacks, which arrive only once whole. The body is
    asked for uncompressed, because httpx decodes above the stream the counter
    wraps: a compressed body would decode past the limit unmetered.
    ``run_code`` builds a fresh client from ``_client`` for each request.
    """

    @property
    def _client(self) -> httpx.AsyncClient:
        client = super()._client
        client.headers["accept-encoding"] = "identity"
        client.event_hooks["response"].append(_count_body)
        return client


class _OutputLimit:
    def __init__(
        self, limit: int = MAX_SANDBOX_OUTPUT_SIZE, what: str = "output", host: str = ""
    ) -> None:
        self._limit = limit
        self._what = what
        self._host = host
        self._size = 0

    def __call__(self, output: str | bytes) -> None:
        self._size += len(output)
        if self._size > self._limit:
            _log_limit_hit(
                self._what, limit=self._limit, measured=self._size, host=self._host
            )
            raise SandboxOutputLimitError(
                f"Sandbox output exceeds the limit of {self._limit // 2**20} MiB"
            )


class _LimitedTransport:
    """The SDK's transport for a sandbox's RPCs, with bodies cut off at the
    limits by a ``ConnectError``, which connectrpc raises as it is."""

    def __init__(self, config: ConnectionConfig) -> None:
        self._config = config

    async def execute(self, request: Request) -> Response:
        # The cached pool the SDK's own RPC clients use (`create_rpc_client`).
        pool = get_pyqwest_transport(
            proxy_to_config(self._config.proxy), http_version=self._config.http_version
        )
        response = await pool.execute(request)
        return Response(
            status=response.status,
            http_version=response.http_version,
            headers=response.headers,
            content=_LimitedBody(response, _host_of(request.url)),
            trailers=response.trailers,
        )


class _LimitedBody(AsyncIterator[bytes | bytearray | memoryview]):
    """*response*'s body, cut off at the limits as it is read. Closing it resets
    *response* even before a first read, which the SDK relies on for a stream."""

    def __init__(self, response: Response, host: str) -> None:
        self._response = response
        self._chunks = _limited_chunks(response, host)

    async def __anext__(self) -> bytes | bytearray | memoryview:
        return await anext(self._chunks)

    async def aclose(self) -> None:
        await self._response.aclose()


async def _limited_chunks(
    response: Response, host: str
) -> AsyncIterator[bytes | bytearray | memoryview]:
    content_type = response.headers.get("content-type", "")
    streamed = response.status == 200 and content_type.startswith(_STREAM_CONTENT_TYPE)
    limit = MAX_SANDBOX_RESPONSE_SIZE if streamed else MAX_SANDBOX_MESSAGE_SIZE
    size = 0
    header = b""
    # Bytes of the current message still to come.
    pending = 0
    async for chunk in response.content:
        size += len(chunk)
        if size > limit:
            raise _over_the_limit("response", limit, size, host)
        offset = 0
        while streamed and offset < len(chunk):
            if pending:
                passed = min(pending, len(chunk) - offset)
                pending -= passed
                offset += passed
                continue
            part = bytes(chunk[offset : offset + _ENVELOPE_HEADER_SIZE - len(header)])
            header += part
            offset += len(part)
            if len(header) == _ENVELOPE_HEADER_SIZE:
                # A flags byte, then the length: refused before it is buffered.
                pending = int.from_bytes(header[1:], "big")
                header = b""
                if pending > MAX_SANDBOX_MESSAGE_SIZE:
                    raise _over_the_limit(
                        "message", MAX_SANDBOX_MESSAGE_SIZE, pending, host
                    )
        yield chunk


def _over_the_limit(what: str, limit: int, measured: int, host: str) -> ConnectError:
    _log_limit_hit(what, limit=limit, measured=measured, host=host)
    # INTERNAL is the code the SDK gives an answer it cannot decode.
    return ConnectError(
        Code.INTERNAL, f"Sandbox sent a {what} over the limit of {limit // 2**20} MiB"
    )


def _log_limit_hit(what: str, *, limit: int, measured: int, host: str) -> None:
    """ERROR because Sentry's logging integration raises an event at ERROR and
    above; no user is in reach here, so the box answering is what names the hit."""
    logger.error(
        "A sandbox answer was refused for being over a read limit",
        extra={
            "json_fields": {
                "limit": what,
                "limit_bytes": limit,
                "measured_bytes": measured,
                "sandbox_host": host,
            }
        },
    )


def _host_of(url: object) -> str:
    """A detail of the log line, so anything unusable is simply no host."""
    return urlsplit(url).hostname or "" if isinstance(url, str) else ""


async def _count_api_body(response: httpx.Response) -> None:
    # Everything but a file the SDK reads whole, and decodes if it is JSON.
    request = response.request
    is_file = (
        request.method == "GET"
        and request.url.path.endswith(ENVD_API_FILES_ROUTE)
        and response.is_success
    )
    if not is_file:
        await _count_body(response, MAX_SANDBOX_MESSAGE_SIZE)


async def _count_body(
    response: httpx.Response, limit: int = MAX_SANDBOX_OUTPUT_SIZE
) -> None:
    if not isinstance(response.stream, httpx.AsyncByteStream):
        raise TypeError("Expected an async response stream")
    # The counter sees the bytes on the wire, so an encoded body would decode
    # past the limit unmetered however small it arrives.
    encoding = response.headers.get("content-encoding", "identity").lower()
    if encoding != "identity":
        raise SandboxOutputLimitError(
            f"Sandbox sent a {encoding}-encoded body, which cannot be limited "
            "while reading"
        )
    response.stream = _CountedBody(
        response.stream, limit, _host_of(str(response.request.url))
    )


class _CountedBody(httpx.AsyncByteStream):
    def __init__(self, body: httpx.AsyncByteStream, limit: int, host: str) -> None:
        self._body = body
        self._limit = limit
        self._host = host

    async def __aiter__(self) -> AsyncIterator[bytes]:
        limit = _OutputLimit(self._limit, _limit_name(self._limit), self._host)
        try:
            async for chunk in self._body:
                limit(chunk)
                yield chunk
        except SandboxOutputLimitError:
            # The SDK leaves open a response whose error it could not read.
            await self.aclose()
            raise

    async def aclose(self) -> None:
        await self._body.aclose()


def _limit_name(limit: int) -> str:
    return "message" if limit == MAX_SANDBOX_MESSAGE_SIZE else "output"
