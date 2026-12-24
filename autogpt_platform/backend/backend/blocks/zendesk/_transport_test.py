"""What the Zendesk client puts on the wire when a connection drops.

The other tests replace ``Requests.request``, so they can't see aiohttp's own
resend of a PUT. These run the real ``Requests`` and aiohttp against a server
on 127.0.0.1 that reads the whole request and closes the connection without
answering, as when Zendesk saves a comment and the response is lost.
"""

import asyncio
import json

import aiohttp
import pytest

from backend.blocks.zendesk._api import ZendeskClient
from backend.blocks.zendesk._config import TEST_CREDENTIALS
from backend.util.request import Requests

_TICKET = json.dumps({"ticket": {"id": 7, "status": "open"}}).encode()


class _DroppingServer:
    """Reads each request whole; drops the first connection unanswered and
    answers every later request with a ticket."""

    def __init__(self) -> None:
        self.methods: list[str] = []
        self.port = 0
        self._server: asyncio.Server | None = None

    async def __aenter__(self) -> "_DroppingServer":
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc: object) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()

    async def _handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode().split("\r\n")
            length = next(
                (
                    int(line.split(":", 1)[1])
                    for line in head
                    if line.lower().startswith("content-length:")
                ),
                0,
            )
            await reader.readexactly(length)
            self.methods.append(head[0].split(" ", 1)[0])
            if len(self.methods) > 1:
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(_TICKET)}\r\n".encode()
                    + b"Connection: close\r\n\r\n"
                    + _TICKET
                )
                await writer.drain()
        finally:
            writer.close()


def _client(port: int) -> ZendeskClient:
    """The client with its two transports aimed at the local server, built
    as the client builds them but trusting 127.0.0.1."""
    client = ZendeskClient(TEST_CREDENTIALS)
    client._base = f"http://127.0.0.1:{port}/api/v2"
    trusted = [f"127.0.0.1:{port}"]
    client._requests = Requests(
        trusted_origins=trusted, raise_for_status=False, retry_max_attempts=3
    )
    client._once = Requests(
        trusted_origins=trusted, raise_for_status=False, retry_max_attempts=1
    )
    return client


@pytest.mark.parametrize("public", [True, False], ids=["reply", "note"])
async def test_a_comment_is_not_sent_again_after_a_dropped_connection(public: bool):
    async with _DroppingServer() as server:
        with pytest.raises(aiohttp.ClientConnectionError, match="dropped"):
            await _client(server.port).add_comment(7, "Refunded", public=public)

    assert server.methods == ["PUT"]


async def test_a_field_update_is_sent_again_after_a_dropped_connection():
    """The control: setting a field twice is harmless, and this server does
    make aiohttp resend a PUT, so the test above can fail."""
    async with _DroppingServer() as server:
        ticket = await _client(server.port).update_ticket(7, {"status": "pending"})

    assert ticket.id == 7
    assert server.methods == ["PUT", "PUT"]
