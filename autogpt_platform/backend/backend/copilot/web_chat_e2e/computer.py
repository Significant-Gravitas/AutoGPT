"""A person's computer, connected to AutoGPT as the desktop app connects it.

The companion signs in with an access token issued to the Local PC app (the
token ``autogpt-shim auth`` holds), opens the computer's own channel at
``/ws/local-executor`` and says HELLO. The relay then lists the computer as
connected until the channel closes. The channel runs through the app's own
websocket route, token check and relay, on the test's event loop: only the
desktop app is stood in for.
"""

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import prisma.models
from prisma.enums import APIKeyPermission
from starlette.types import ASGIApp, Message, Scope

from backend.api.features.local_executor.oauth_app import (
    ensure_local_executor_oauth_app,
)
from backend.copilot.config import ChatConfig
from backend.copilot.tools.local_pc_relay import get_local_pc_relay
from backend.copilot.tools.local_pc_relay_protocol import machine_scope_id
from backend.data.auth.oauth import create_access_token

# How long the app may take to answer the companion, or to let its channel go.
_WAIT_SECONDS = 30


async def register_local_pc_app() -> str | None:
    """The deployment's Local PC app, registered as an installer registers
    it: its id when this call made the row, None when it was there already."""
    made = await ensure_local_executor_oauth_app(None)
    if made != "created":
        return None
    return (await _local_pc_app()).id


@asynccontextmanager
async def connected_computer(
    app: ASGIApp, user_id: str, machine_id: str
) -> AsyncIterator[None]:
    """*user_id*'s computer *machine_id*, connected for as long as the block
    runs, then gone, as when it is turned off."""
    token = await create_access_token(
        (await _local_pc_app()).id,
        user_id,
        [APIKeyPermission.CONNECT_LOCAL_EXECUTOR],
    )
    async with _Socket.opened(
        app, "/ws/local-executor", token.token.get_secret_value()
    ) as socket:
        await socket.send_json(_hello(machine_id))
        ack = await socket.receive_json()
        assert ack["type"] == "HELLO_ACK", ack
        await get_local_pc_relay().wait_for_presence(
            machine_scope_id(user_id, machine_id), timeout=_WAIT_SECONDS
        )
        yield


async def _local_pc_app() -> prisma.models.OAuthApplication:
    return await prisma.models.OAuthApplication.prisma().find_unique_or_raise(
        where={"clientId": ChatConfig().local_pc_executor_oauth_client_id}
    )


def _hello(machine_id: str) -> dict[str, Any]:
    """The HELLO a 2.x desktop app opens its computer's channel with."""
    return {
        "type": "HELLO",
        "id": str(uuid.uuid4()),
        "ts": time.time(),
        "payload": {
            "machine_id": machine_id,
            "display_name": "Work laptop",
            "platform": "linux",
            "arch": "x86_64",
            "shim_version": "2.0.0",
            "allowed_root": None,
            "capabilities": ["shell", "files", "directory_browse"],
            "protocol_version": "2.0",
        },
    }


class _Socket:
    """A websocket to the app, as a client on the same event loop holds one."""

    def __init__(
        self,
        task: "asyncio.Task[None]",
        to_app: "asyncio.Queue[Message]",
        from_app: "asyncio.Queue[Message]",
    ) -> None:
        self._task = task
        self._to_app = to_app
        self._from_app = from_app

    @classmethod
    @asynccontextmanager
    async def opened(
        cls, app: ASGIApp, path: str, token: str
    ) -> AsyncIterator["_Socket"]:
        to_app: asyncio.Queue[Message] = asyncio.Queue()
        from_app: asyncio.Queue[Message] = asyncio.Queue()
        to_app.put_nowait({"type": "websocket.connect"})

        async def serve() -> None:
            await app(_scope(path, token), to_app.get, from_app.put)

        task = asyncio.create_task(serve())
        socket = cls(task, to_app, from_app)
        try:
            accepted = await socket._next()
            assert accepted["type"] == "websocket.accept", accepted
            yield socket
        finally:
            await socket._close()

    async def send_json(self, value: dict[str, Any]) -> None:
        await self._to_app.put({"type": "websocket.receive", "text": json.dumps(value)})

    async def receive_json(self) -> dict[str, Any]:
        message = await self._next()
        assert message["type"] == "websocket.send", message
        return json.loads(message["text"])

    async def _next(self) -> Message:
        """The app's next message; fails if the app ends the channel first.
        However the wait ends, cancelled too, the read it started is gone."""
        message = asyncio.ensure_future(self._from_app.get())
        try:
            done, _ = await asyncio.wait(
                {message, self._task},
                timeout=_WAIT_SECONDS,
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not message.done():
                message.cancel()
                await asyncio.gather(message, return_exceptions=True)
        if message in done:
            return message.result()
        if self._task in done:
            raise AssertionError(f"the app ended the channel: {self._task!r}")
        raise AssertionError("the app did not answer the computer")

    async def _close(self) -> None:
        """Hang up, and wait for the app to let the channel go."""
        await self._to_app.put({"type": "websocket.disconnect", "code": 1000})
        done, _ = await asyncio.wait({self._task}, timeout=_WAIT_SECONDS)
        if not done:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            raise AssertionError("the app kept the computer's channel open")
        if not self._task.cancelled() and (error := self._task.exception()):
            raise error


def _scope(path: str, token: str) -> Scope:
    return {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"authorization", f"Bearer {token}".encode())],
        "server": ("test", 80),
        "client": ("127.0.0.1", 50001),
        "root_path": "",
        "subprotocols": [],
    }
