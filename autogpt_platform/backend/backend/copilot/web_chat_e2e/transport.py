"""Requests to the real app with its responses read as they stream, and the
stream's frames as a browser's AI SDK reads them."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import unquote

import httpx
from starlette.types import ASGIApp, Message, Scope

from backend.copilot.response_model import ResponseType


class StreamingASGITransport(httpx.AsyncBaseTransport):
    """Hands the app's response over as the app sends it.

    httpx's own ``ASGITransport`` waits for the whole body, and a started
    turn's stream ends only when its turn does. Closing a response tells the
    app its client left, as a browser closing the tab does.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        left = asyncio.Event()
        head: asyncio.Future[Message] = asyncio.get_running_loop().create_future()
        chunks: asyncio.Queue[bytes | None] = asyncio.Queue()
        received = False

        async def receive() -> Message:
            nonlocal received
            if not received:
                received = True
                return {"type": "http.request", "body": body, "more_body": False}
            await left.wait()
            return {"type": "http.disconnect"}

        async def send(message: Message) -> None:
            if message["type"] == "http.response.start":
                head.set_result(message)
            elif message["type"] == "http.response.body":
                if message.get("body"):
                    chunks.put_nowait(message["body"])
                if not message.get("more_body", False):
                    chunks.put_nowait(None)

        def ended(task: asyncio.Task[None]) -> None:
            chunks.put_nowait(None)
            if head.done():
                return
            error = None if task.cancelled() else task.exception()
            head.set_exception(error or AssertionError("the app sent no response"))

        async def answer() -> None:
            await self._app(_scope(request), receive, send)

        task = asyncio.create_task(answer())
        task.add_done_callback(ended)
        start = await head
        return httpx.Response(
            start["status"],
            headers=[(k.decode(), v.decode()) for k, v in start.get("headers", [])],
            stream=_Body(chunks, left, task),
            request=request,
        )


def opens_a_turn(stream: list[dict[str, Any]]) -> bool:
    """A new turn's stream opens with the status the send publishes."""
    return bool(stream) and stream[0]["data"].get("type") == ResponseType.STATUS


async def read_frames(response: httpx.Response) -> list[Any]:
    """The stream's frames, up to its end or to the status a new turn's
    stream opens with: no executor runs to say more after it."""
    frames: list[Any] = []
    frame: dict[str, Any] = {}
    data: list[str] = []
    async for line in response.aiter_lines():
        if line.startswith("id:"):
            frame["id"] = line[3:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].strip())
        elif not line and data:
            payload = "\n".join(data)
            if payload == "[DONE]":
                frames.append("[DONE]")
                return frames
            frame["data"] = json.loads(payload)
            frames.append(frame)
            if frame["data"].get("type") == ResponseType.STATUS:
                return frames
            frame, data = {}, []
    return frames


class _Body(httpx.AsyncByteStream):
    def __init__(
        self,
        chunks: "asyncio.Queue[bytes | None]",
        left: asyncio.Event,
        task: "asyncio.Task[None]",
    ) -> None:
        self._chunks = chunks
        self._left = left
        self._task = task

    async def __aiter__(self) -> AsyncIterator[bytes]:
        while (chunk := await self._chunks.get()) is not None:
            yield chunk

    async def aclose(self) -> None:
        self._left.set()
        done, _ = await asyncio.wait({self._task}, timeout=60)
        if not done:
            self._task.cancel()
            raise AssertionError("the app kept answering after its client left")
        if not self._task.cancelled() and (error := self._task.exception()):
            raise error


def _scope(request: httpx.Request) -> Scope:
    return {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": request.method,
        "headers": [(name.lower(), value) for name, value in request.headers.raw],
        "scheme": request.url.scheme,
        "path": unquote(request.url.path),
        "raw_path": request.url.raw_path.split(b"?")[0],
        "query_string": request.url.query,
        "server": (request.url.host, request.url.port or 80),
        "client": ("127.0.0.1", 50000),
        "root_path": "",
    }
