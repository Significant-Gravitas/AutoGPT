"""The real app as a browser reaches it, the accounts and chats a scenario
needs, and the turns the app hands the copilot executor.

Nothing of the app's is replaced: each request runs every middleware,
dependency and route, and a scenario makes its state through the app's own
routes and data layer. The app is configured as the hosted platform runs it
(``BEHAVE_AS=cloud``, payment on). Two things stand in for what is not ours.
The sign-in token's claims are taken as verified, as Better Auth signs them
in production. No copilot executor runs, so a turn the app starts stays
running until a scenario ends it the way the executor does.
"""

import asyncio
import json
import re
import sys
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx
import prisma.models
import pytest
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import SubscriptionTier
from pydantic import BaseModel
from pytest_snapshot.plugin import Snapshot
from starlette.types import Message, Scope

from backend.api.features.experts import experts_db
from backend.api.rest_api import app
from backend.copilot import stream_registry
from backend.copilot.executor.utils import (
    COPILOT_EXECUTION_EXCHANGE,
    COPILOT_EXECUTION_QUEUE_NAME,
    COPILOT_EXECUTION_ROUTING_KEY,
    create_copilot_queue_config,
)
from backend.copilot.model import ChatMessage, append_and_save_message
from backend.copilot.response_model import ResponseType
from backend.data.rabbitmq import AsyncRabbitMQ, Queue
from backend.data.user import get_or_create_user
from backend.util.background import _background_tasks
from backend.util.settings import BehaveAs, Settings

# What dev's chat route answered, one file per scenario.
DEV_ANSWERS = Path(__file__).parent / "dev_answers"

# Ids and times differ on every run; a record names them by what they are.
_ID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|\b[0-9a-f]{32,64}\b"
)
_STREAM_ID = re.compile(r"\b\d{13}-\d+\b")
_TIME = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?"
)
# "Resets in 19h 38m." counts down to the usage window's end.
_TIME_LEFT = re.compile(r"(?<=Resets in )[^.\"]+")
_TIME_FIELDS = frozenset(
    {
        "created_at",
        "enqueued_at",
        "request_arrival_at",
        "resetsAt",
        "started_at",
        "timestamp",
        "updated_at",
    }
)
# Sentry's trace ids differ on every request and say nothing about the chat.
_UNRECORDED_FIELDS = frozenset({"trace_headers"})
_UNRECORDED_HEADERS = frozenset({"content-length", "date", "server"})


def hosted(environment: pytest.MonkeyPatch) -> None:
    """Run as the hosted platform does: ``BEHAVE_AS=cloud`` for the settings
    read from here on, and in every module's settings, read at import."""
    environment.setenv("BEHAVE_AS", BehaveAs.CLOUD.value)
    for module in list(sys.modules.values()):
        settings = vars(module).get("settings")
        if isinstance(settings, Settings):
            environment.setattr(settings.config, "behave_as", BehaveAs.CLOUD)


def assert_answered_as_dev_did(
    snapshot: Snapshot, scenario: str, observed: dict[str, Any]
) -> None:
    """``observed`` is what dev's route answered in ``scenario``, recorded in
    ``DEV_ANSWERS`` by running this sweep on dev with ``--snapshot-update``."""
    snapshot.snapshot_dir = DEV_ANSWERS
    snapshot.assert_match(
        json.dumps(observed, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        f"{scenario}.json",
    )


class Account(BaseModel):
    user_id: str
    email: str
    label: str
    role: str = "user"

    def claims(self) -> dict[str, str]:
        return {"sub": self.user_id, "role": self.role, "email": self.email}


class World:
    """One scenario's accounts and chats, the app it talks to, and the turns
    the app hands the executor for them."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        turns: "_TurnTap",
        set_payment: Callable[[bool], None],
        environment: pytest.MonkeyPatch,
        new_template: Callable[[str], Awaitable[str]],
    ) -> None:
        self._client = client
        self._turns = turns
        self._new_template = new_template
        self._names: dict[str, str] = {}
        self._users: list[str] = []
        self._templates: list[str] = []
        self.chats: set[str] = set()
        # Settings an operator sets: payment on the platform's model, and the
        # environment's per-flag overrides.
        self.set_payment = set_payment
        self.environment = environment

    @classmethod
    @asynccontextmanager
    async def opened(
        cls,
        set_payment: Callable[[bool], None],
        environment: pytest.MonkeyPatch,
        new_template: Callable[[str], Awaitable[str]],
    ) -> AsyncIterator["World"]:
        """``new_template(name)`` adds a roster template and returns its id."""
        # The session's SpinTestServer answers every request as one test user;
        # here each request is signed in as the account a scenario names.
        overrides = dict(app.dependency_overrides)
        app.dependency_overrides.pop(get_user_id, None)
        app.dependency_overrides.pop(get_optional_user_id, None)
        turns = await _TurnTap.opened()
        client = httpx.AsyncClient(
            transport=StreamingASGITransport(), base_url="http://test"
        )
        world = cls(client, turns, set_payment, environment, new_template)
        try:
            yield world
        finally:
            await client.aclose()
            await world._settle()
            await turns.close(world.chats)
            await world._delete_everything()
            app.dependency_overrides.clear()
            app.dependency_overrides.update(overrides)

    def name(self, value: str, label: str) -> str:
        """Record ``value`` as ``label`` wherever it appears."""
        self._names[value] = label
        return value

    async def account(
        self,
        label: str = "user",
        *,
        tier: SubscriptionTier = SubscriptionTier.PRO,
        role: str = "user",
    ) -> Account:
        """A new account on ``tier``, as signing up and subscribing make one."""
        email = f"web-chat-e2e-{uuid.uuid4().hex[:12]}@example.com"
        user = await get_or_create_user(
            {"sub": str(uuid.uuid4()), "email": email, "name": label}
        )
        await prisma.models.User.prisma().update(
            where={"id": user.id}, data={"subscriptionTier": tier}
        )
        self._users.append(user.id)
        self.name(user.id, f"<{label}>")
        self.name(email, f"<{label}'s email>")
        return Account(user_id=user.id, email=email, label=label, role=role)

    async def expert(self, owner: Account, label: str = "expert") -> str:
        """An expert ``owner`` hired, with the work a hire starts settled."""
        suffix = uuid.uuid4().hex[:12]
        template_id = await self._new_template(f"Frankie {suffix}")
        self._templates.append(template_id)
        self.name(suffix, "<name>")
        hired = await experts_db.hire_expert(owner.user_id, template_id, None)
        await self._settle()
        return self.name(hired.expert.id, f"<{label}>")

    async def chat(self, owner: Account, label: str, **create: Any) -> str:
        """A chat ``owner`` makes from the web chat, as ``label``."""
        made = await self.request(owner, "POST", "/api/chat/sessions", create)
        assert made["status"] == 200, made
        chat_id = made["body"]["id"]
        self.chats.add(chat_id)
        await self._name_workspace(owner, chat_id)
        return self.name(chat_id, f"<{label}>")

    async def _name_workspace(self, owner: Account, chat_id: str) -> None:
        """Name the organization and team the chat was made in after its
        owner, wherever the records show them."""
        row = await prisma.models.ChatSession.prisma().find_unique(
            where={"id": chat_id}
        )
        assert row is not None
        if row.organizationId:
            self.name(row.organizationId, f"<{owner.label}'s organization>")
        if row.teamId:
            self.name(row.teamId, f"<{owner.label}'s team>")

    async def start(
        self, sender: Account, chat_id: str, text: str, **body: Any
    ) -> dict[str, Any]:
        """A send that must start a new turn, for the state a scenario needs."""
        answer = await self.send(sender, chat_id, {"message": text, **body})
        assert answer["status"] == 200, answer
        assert _opens_a_turn(answer["stream"]), answer
        return answer

    async def send(
        self,
        sender: Account | None,
        chat_id: str,
        body: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return await self.request(
            sender, "POST", f"/api/chat/sessions/{chat_id}/stream", body, headers
        )

    async def finish_turn(
        self, owner: Account, chat_id: str, reply: str | None = None
    ) -> None:
        """End the chat's running turn as the executor does: its reply saved,
        then the turn marked completed."""
        running, _ = await stream_registry.get_active_session(chat_id, owner.user_id)
        assert running is not None, "the chat has no running turn to finish"
        if reply is not None:
            await append_and_save_message(
                chat_id, ChatMessage(role="assistant", content=reply)
            )
        await stream_registry.mark_session_completed(chat_id, turn_id=running.turn_id)
        await self._settle()

    async def observe(
        self,
        sender: Account | None,
        chat_id: str,
        body: dict[str, Any],
        *,
        reader: Account | None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """The send under test: what the sender got, the turns it handed the
        executor, and the chat as ``reader`` (its owner) reads it afterwards."""
        await self._turns.taken(self.chats)
        observed: dict[str, Any] = {
            "answer": await self.send(sender, chat_id, body, headers),
            "turns": await self._turns.taken(self.chats),
        }
        if reader is not None:
            observed["chat"] = await self.read_chat(reader, chat_id)
        return self.recorded(observed)

    async def observe_create(
        self, creator: Account, body: dict[str, Any]
    ) -> dict[str, Any]:
        """The create under test: what the creator got, and the chat it made
        as they then load it."""
        observed: dict[str, Any] = {
            "answer": await self.request(creator, "POST", "/api/chat/sessions", body)
        }
        if observed["answer"]["status"] == 200:
            chat_id = observed["answer"]["body"]["id"]
            self.chats.add(chat_id)
            if chat_id not in self._names:
                self.name(chat_id, "<new chat>")
            await self._name_workspace(creator, chat_id)
            observed["chat"] = await self.read_chat(creator, chat_id)
        return self.recorded(observed)

    async def read_chat(self, reader: Account, chat_id: str) -> dict[str, Any]:
        """The chat as the web chat loads it: its messages and running turn,
        and the follow-ups queued for that turn."""
        path = f"/api/chat/sessions/{chat_id}"
        return {
            "session": await self.request(reader, "GET", path),
            "queued_follow_ups": await self.request(
                reader, "GET", f"{path}/messages/pending"
            ),
        }

    async def request(
        self,
        account: Account | None,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """One request as ``account`` (signed out for None), answered as a
        browser reads it."""
        if account is None:
            app.dependency_overrides.pop(get_jwt_payload, None)
        else:
            app.dependency_overrides[get_jwt_payload] = account.claims
        async with self._client.stream(
            method, path, json=body, headers=headers or {}
        ) as response:
            answer: dict[str, Any] = {
                "status": response.status_code,
                "headers": {
                    name: value
                    for name, value in sorted(response.headers.items())
                    if name not in _UNRECORDED_HEADERS
                },
            }
            if response.headers.get("content-type", "").startswith("text/event-stream"):
                answer["stream"] = await _frames(response)
            else:
                raw = await response.aread()
                answer["body"] = json.loads(raw) if raw else None
        await self._settle()
        return answer

    def recorded(self, value: Any) -> Any:
        """``value`` with every id and time named by what it is, keys sorted."""
        unnamed: dict[str, str] = {}

        def text(value: str) -> str:
            for real, label in self._names.items():
                value = value.replace(real, label)
            value = _ID.sub(
                lambda m: unnamed.setdefault(m.group(), f"<id {len(unnamed) + 1}>"),
                value,
            )
            value = _TIME_LEFT.sub("<time left>", value)
            return _TIME.sub("<time>", _STREAM_ID.sub("<stream id>", value))

        def walk(value: Any, field: str | None = None) -> Any:
            if field in _UNRECORDED_FIELDS:
                return "<not recorded>"
            if field in _TIME_FIELDS and value is not None:
                return "<time>"
            if field == "duration_ms" and value is not None:
                return "<duration>"
            if isinstance(value, dict):
                return {key: walk(value[key], key) for key in sorted(value)}
            if isinstance(value, list):
                return [walk(item) for item in value]
            if isinstance(value, str):
                return text(value)
            return value

        return walk(value)

    async def _settle(self) -> None:
        """Wait out the background work the app started for these accounts and
        chats, such as a morning briefing's registration."""
        mine = [user_id[:12] for user_id in self._users] + list(self.chats)
        tasks = [
            task
            for task in list(_background_tasks)
            if any(key in task.get_name() for key in mine)
        ]
        if tasks:
            await asyncio.wait(tasks, timeout=120)

    async def _delete_everything(self) -> None:
        sessions = prisma.models.ChatSession.prisma()
        await sessions.delete_many(where={"userId": {"in": self._users}})
        await prisma.models.Expert.prisma().delete_many(
            where={
                "OR": [
                    {"ownerUserId": {"in": self._users}},
                    {"id": {"in": self._templates}},
                ]
            }
        )
        await prisma.models.AgentPreset.prisma().delete_many(
            where={"userId": {"in": self._users}}
        )
        await prisma.models.LibraryAgent.prisma().delete_many(
            where={"userId": {"in": self._users}}
        )
        await prisma.models.User.prisma().delete_many(where={"id": {"in": self._users}})


def _opens_a_turn(stream: list[dict[str, Any]]) -> bool:
    """A new turn's stream opens with the status the send publishes."""
    return bool(stream) and stream[0]["data"].get("type") == ResponseType.STATUS


async def _frames(response: httpx.Response) -> list[Any]:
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


class _TurnTap:
    """Every turn the app hands the copilot executor, read from a queue of the
    sweep's own bound beside the executor's: publishing waits for the
    broker's confirmation, so a turn is here once its request has answered."""

    def __init__(self, client: AsyncRabbitMQ, name: str) -> None:
        self._client = client
        self._name = name

    @classmethod
    async def opened(cls) -> "_TurnTap":
        name = f"web-chat-e2e-turns-{uuid.uuid4().hex}"
        # The executor's own exchange and queue, as the app declares them,
        # and the sweep's queue beside it.
        config = create_copilot_queue_config()
        config.queues.append(
            Queue(
                name=name,
                durable=False,
                exchange=COPILOT_EXECUTION_EXCHANGE,
                routing_key=COPILOT_EXECUTION_ROUTING_KEY,
                # Gone within minutes should the sweep die mid-run.
                arguments={"x-expires": 600_000},
            )
        )
        client = AsyncRabbitMQ(config)
        await client.connect()
        return cls(client, name)

    async def taken(self, chats: set[str]) -> list[dict[str, Any]]:
        """The turns handed over for ``chats`` since the last call, in order."""
        channel = await self._client.get_channel()
        queue = await channel.get_queue(self._name)
        turns = []
        while (message := await queue.get(no_ack=True, fail=False)) is not None:
            turn = json.loads(message.body)
            if turn["session_id"] in chats:
                turns.append(turn)
        return turns

    async def close(self, chats: set[str]) -> None:
        """Take this sweep's turns off the executor's queue, leaving any other
        turn where it was, and drop the sweep's own queue."""
        channel = await self._client.get_channel()
        run_queue = await channel.get_queue(COPILOT_EXECUTION_QUEUE_NAME)
        others = []
        while (message := await run_queue.get(no_ack=False, fail=False)) is not None:
            if json.loads(message.body).get("session_id") in chats:
                await message.ack()
            else:
                others.append(message)
        for message in others:
            await message.reject(requeue=True)
        await (await channel.get_queue(self._name)).delete(
            if_unused=False, if_empty=False
        )
        await self._client.disconnect()


class StreamingASGITransport(httpx.AsyncBaseTransport):
    """Hands the app's response over as the app sends it.

    httpx's own ``ASGITransport`` waits for the whole body, and a started
    turn's stream ends only when its turn does. Closing a response tells the
    app its client left, as a browser closing the tab does.
    """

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

        task = asyncio.create_task(app(_scope(request), receive, send))
        task.add_done_callback(ended)
        start = await head
        return httpx.Response(
            start["status"],
            headers=[(k.decode(), v.decode()) for k, v in start.get("headers", [])],
            stream=_Body(chunks, left, task),
            request=request,
        )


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
