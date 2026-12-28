"""A message sent to a Local PC chat, from the chat's stream route to the end
of its turn, then read back the way the web reloads a chat.

A Local PC chat runs its turns on the person's own computer. When that computer
is not connected the turn cannot start, and the reason must be saved in the
chat: otherwise a reload shows the message with no reply and nothing saying
why. The saved card offers Try Again, which sends the message again; while the
computer is still not connected, the same card comes back. A message whose
computer is connected gets its reply and no such marker.

What runs is production's: the chat routes, the copilot executor's intake,
worker thread and processor, the SDK engine, the relay a computer connects
through, Postgres and Redis. The executor runs in this process (``_Pod``),
handed each turn straight from the route rather than through the broker, as
``executor/turn_handoff_test.py`` runs it. Played: the computer, by one socket
on the real relay, and, for the connected message, the model, by the billing
suite's fake provider, which the turn reaches through the load-test route
production gives a scripted model.
"""

import asyncio
import json
import platform
import threading
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from prisma.models import AuthUser

from backend.api.features.chat import routes as chat_routes
from backend.copilot import after_turn
from backend.copilot.billing_e2e.provider import FakeProvider
from backend.copilot.billing_e2e.replies import GREETING
from backend.copilot.config import ChatConfig
from backend.copilot.constants import COPILOT_RETRYABLE_ERROR_PREFIX
from backend.copilot.executor import manager as executor_manager
from backend.copilot.executor import processor as executor_processor
from backend.copilot.executor.manager import CoPilotExecutor
from backend.copilot.executor.processor import CoPilotProcessor
from backend.copilot.executor.utils import CoPilotExecutionEntry
from backend.copilot.model import (
    LocalExecutionTargetMetadata,
    create_chat_session,
    update_session_title,
)
from backend.copilot.sdk import service as sdk_service
from backend.copilot.sdk.cli_openrouter_compat_test import _resolve_cli_path
from backend.copilot.tools.local_pc_relay import RedisShimRelay
from backend.copilot.tools.local_pc_relay_test_support import FakeWebSocket
from backend.copilot.tools.local_pc_shim import ShimConnectionManager, ShimHello
from backend.data.org_migration import personal_org_tenancy
from backend.data.user import get_or_create_user_with_status

# What the person reads, live and after a reload.
_NOT_CONNECTED = (
    "Your Local PC executor isn't connected. Start it on your computer, then "
    "try again."
)
_MACHINE = "ada-laptop"
_ROOT = "/home/ada/Projects"
# Accounts in this domain named loadtest-scripted-… run the SDK engine against
# the stand-in model (``backend/copilot/load_test.py``).
_LOAD_TEST_DOMAIN = "local-pc-e2e.example"
_MANAGER = "backend.copilot.executor.manager"


@pytest.fixture(autouse=True)
def _no_memory_or_learning(monkeypatch: pytest.MonkeyPatch) -> None:
    """A turn also feeds the person's memory and skill learning, through clients
    of real providers that would outlive the test. Neither is what these tests
    are about, so both are off, as in the billing suite."""
    monkeypatch.setattr(
        sdk_service, "_graphiti_enabled", lambda _user_id, _session: False
    )
    monkeypatch.setattr(
        sdk_service, "_fetch_graphiti_context", AsyncMock(return_value=(False, ""))
    )
    monkeypatch.setattr(sdk_service, "_enqueue_graphiti_turn", AsyncMock())
    monkeypatch.setattr(sdk_service, "capture_chat_turn", AsyncMock())


@pytest.mark.asyncio(loop_scope="session")
async def test_a_message_to_a_computer_that_is_not_connected_says_why_after_a_reload(
    server, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FORCE_FLAG_LOCAL_PC_EXECUTOR", "true")
    email = f"ada-{uuid.uuid4().hex[:8]}@example.com"
    person = await _signed_up(email)
    chat = await _local_pc_chat(person)

    async with _Pod.running(), _browser(person, email) as web:
        errors = await web.send(chat, "Tidy up my Downloads folder")
        reloaded = await web.reload(chat)
        # Try Again sends the same message again.
        retry_errors = await web.send(chat, "Tidy up my Downloads folder")
        reloaded_after_retry = await web.reload(chat)

    not_connected = f"[code:local_pc_executor_unavailable] {_NOT_CONNECTED}"
    assert errors == retry_errors == [not_connected]
    # The card the web builds from that error as it streams, so a reload shows
    # the same one: it says why, and offers Try Again.
    card = ("assistant", f"{COPILOT_RETRYABLE_ERROR_PREFIX} {_NOT_CONNECTED}")
    assert _rows(reloaded) == [("user", "Tidy up my Downloads folder"), card]
    # Still not connected, so the retry ends with the same card.
    assert _rows(reloaded_after_retry) == [
        ("user", "Tidy up my Downloads folder"),
        card,
        ("user", "Tidy up my Downloads folder"),
        card,
    ]
    assert (
        reloaded_after_retry["chat_status"],
        reloaded_after_retry["active_stream"],
    ) == ("idle", None)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_message_to_a_connected_computer_gets_its_reply_and_no_marker(
    server, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with (
        _scripted_model(monkeypatch) as (model, email),
        _browser_on_a_connected_computer(email) as (web, chat),
        _Pod.running(),
    ):
        errors = await web.send(chat, "Say hello")
        reloaded = await web.reload(chat)

    assert errors == []
    assert model.calls, "the turn never reached the model"
    assert _rows(reloaded) == [("user", "Say hello"), ("assistant", GREETING)]
    assert (reloaded["chat_status"], reloaded["active_stream"]) == ("idle", None)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_answered_message_delivered_again_is_not_answered_again(
    server, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The broker hands a turn over again when the pod that ran it goes away
    before its ack arrives, here to a pod that never saw it."""
    async with (
        _scripted_model(monkeypatch) as (model, email),
        _browser_on_a_connected_computer(email) as (web, chat),
    ):
        async with _Pod.running() as pod:
            errors = await web.send(chat, "Say hello")
        answered = await web.reload(chat)
        calls = len(model.calls)
        async with _Pod.running() as next_pod:
            for message in pod.messages:
                await next_pod.publish_message("", message, None)
        reloaded = await web.reload(chat)

    assert errors == []
    assert calls, "the turn never reached the model"
    assert _rows(answered) == [("user", "Say hello"), ("assistant", GREETING)]
    assert _rows(reloaded) == _rows(answered)
    assert len(model.calls) == calls
    assert next_pod.acked == [1]
    assert (reloaded["chat_status"], reloaded["active_stream"]) == ("idle", None)


class _Web:
    """The chat page's two requests: send a message, then reload the chat."""

    def __init__(self, client: AsyncClient) -> None:
        self._client = client

    async def send(self, chat: str, text: str) -> list[str]:
        """Send *text* and read the reply's stream to its end; returns the
        errors it carried, as the web receives them."""
        response = await asyncio.wait_for(
            self._client.post(
                f"/api/chat/sessions/{chat}/stream", json={"message": text}
            ),
            timeout=120,
        )
        assert response.status_code == 200, response.text
        frames = [
            json.loads(line.removeprefix("data: "))
            for line in response.text.splitlines()
            if line.startswith("data: {")
        ]
        assert frames and frames[-1]["type"] == "finish", response.text
        return [frame["errorText"] for frame in frames if frame["type"] == "error"]

    async def reload(self, chat: str) -> dict[str, Any]:
        response = await self._client.get(f"/api/chat/sessions/{chat}")
        assert response.status_code == 200, response.text
        return response.json()


@asynccontextmanager
async def _scripted_model(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[FakeProvider, str]]:
    """The stand-in model, and an email whose account's turns reach it."""
    _require_cli()
    monkeypatch.setenv("FORCE_FLAG_LOCAL_PC_EXECUTOR", "true")
    # The stand-in answers as Anthropic does, so the turn names its model as
    # the direct transport does. A deployment set up for OpenRouter, as CI's
    # is, would ask it for OpenRouter's slug instead.
    monkeypatch.setattr(sdk_service.config, "use_openrouter", False)
    async with FakeProvider() as model:
        monkeypatch.setenv("CHAT_LOAD_TEST_EMAIL_DOMAIN", _LOAD_TEST_DOMAIN)
        monkeypatch.setenv("CHAT_LOAD_TEST_MODEL_URL", f"{model.url}/anthropic/v1")
        yield model, f"loadtest-scripted-{uuid.uuid4().hex[:8]}@{_LOAD_TEST_DOMAIN}"


@asynccontextmanager
async def _browser_on_a_connected_computer(
    email: str,
) -> AsyncIterator[tuple[_Web, str]]:
    """The browser of a person who signed up with *email*, and their chat on
    a computer that is connected."""
    person = await _signed_up(email)
    chat = await _local_pc_chat(person)
    async with _computer_connected(person, chat), _browser(person, email) as web:
        yield web, chat


@asynccontextmanager
async def _browser(user_id: str, email: str) -> AsyncIterator[_Web]:
    """The chat routes as the platform mounts them, for a signed-in person.
    Only the token's check is skipped; their org is resolved as in production."""
    app = FastAPI()
    app.include_router(chat_routes.router, prefix="/api/chat")
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": user_id,
        "role": "user",
        "email": email,
    }
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield _Web(client)


class _Pod:
    """One copilot executor, run in this process.

    Its intake, worker thread and processor are production's. The route's
    publish reaches the intake directly instead of through the broker, and the
    coroutines of a turn, and of the work a turn leaves for after it, run on
    this test's loop, where the Prisma client is connected.
    """

    def __init__(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.executor = CoPilotExecutor()
        processor = CoPilotProcessor()
        # In production each worker thread runs a loop of its own.
        processor.execution_loop = self.loop
        self.executor._executor = ThreadPoolExecutor(
            max_workers=1,
            initializer=lambda: setattr(
                executor_processor._tls, "processor", processor
            ),
        )
        self.messages: list[str] = []
        self.acked: list[int] = []
        self._turn_ids: list[str] = []
        # Done-callbacks between leaving `after_turn` and starting the thread
        # that runs what their turn deferred (`_dispatch_after_turn`).
        self._handing_on = 0
        self._handing_on_lock = threading.Lock()
        # A handoff that raised: a done-callback's error is logged and
        # dropped, so `_idle` fails on it instead.
        self._failed_handoffs: list[str] = []
        self._channel = SimpleNamespace(
            is_open=True,
            connection=SimpleNamespace(add_callback_threadsafe=lambda cb: cb()),
            basic_ack=self.acked.append,
            basic_nack=lambda _tag, requeue: None,
        )

    @classmethod
    @asynccontextmanager
    async def running(cls) -> AsyncIterator["_Pod"]:
        pod = cls()
        on_loop = SimpleNamespace(
            run=pod._on_loop,
            sleep=asyncio.sleep,
            CancelledError=asyncio.CancelledError,
        )
        with (
            patch(
                "backend.util.clients.get_async_copilot_queue",
                AsyncMock(return_value=pod),
            ),
            patch(f"{_MANAGER}.asyncio", on_loop),
            patch(
                f"{_MANAGER}._dispatch_after_turn",
                pod._counted(executor_manager._dispatch_after_turn),
            ),
        ):
            try:
                yield pod
            finally:
                try:
                    await pod._idle()
                finally:
                    pod.executor._executor.shutdown(wait=False)

    async def publish_message(
        self, routing_key: str, message: str, exchange: Any
    ) -> None:
        self.messages.append(message)
        self._turn_ids.append(
            CoPilotExecutionEntry.model_validate_json(message).turn_id
        )
        self.executor._handle_run_message(
            self._channel,
            SimpleNamespace(delivery_tag=len(self.messages)),
            None,
            message.encode(),
        )

    def _on_loop(self, coro: Awaitable[None]) -> None:
        asyncio.run_coroutine_threadsafe(coro, self.loop).result(60)

    def _counted(
        self, dispatch: Callable[[str, str, str | None], None]
    ) -> Callable[[str, str, str | None], None]:
        """*dispatch*, counted in `_handing_on` while it runs."""

        def counted(session_id: str, turn_id: str, error_msg: str | None) -> None:
            with self._handing_on_lock:
                self._handing_on += 1
            try:
                dispatch(session_id, turn_id, error_msg)
            except BaseException as e:
                self._failed_handoffs.append(f"{turn_id}: {e!r}")
                raise
            finally:
                with self._handing_on_lock:
                    self._handing_on -= 1

        return counted

    async def _idle(self) -> None:
        # The executor's threads finish on this loop, so wait, never join. A
        # turn leaves `active_tasks` before its done-callback hands on what it
        # deferred, and stays registered in `after_turn` until the handoff,
        # which unregisters it before it starts the thread that runs the work.
        busy: list[str] = []
        registered: list[str] = []
        active: list[str] = []
        handing_on = 0
        for _ in range(300):
            # Read in the order a turn's work moves on: running, registered,
            # handed on, then a thread. Each stage starts before the one
            # before it ends, so work that moves on between two reads is seen
            # by the later one.
            active = list(self.executor.active_tasks)
            registered = [t for t in self._turn_ids if after_turn.running_here(t)]
            with self._handing_on_lock:
                handing_on = self._handing_on
            busy = [
                t.name
                for t in threading.enumerate()
                if t.name.startswith(("after-turn-", "close-rejected-"))
            ]
            if not active and not registered and not handing_on and not busy:
                # A failed handoff is recorded before it stops counting.
                if self._failed_handoffs:
                    pytest.fail(f"After-turn handoffs failed: {self._failed_handoffs}")
                return
            await asyncio.sleep(0.1)
        # What is still running would carry into the next test.
        pytest.fail(
            f"The executor was still busy 30 s after the test: threads {busy}, "
            f"turns {registered}, active tasks {active}, handoffs {handing_on}, "
            f"failed handoffs {self._failed_handoffs}"
        )


@asynccontextmanager
async def _computer_connected(user_id: str, chat: str) -> AsyncIterator[None]:
    """The person's computer with this chat open: its socket for the chat,
    served on the real relay the way the platform's API serves the computer's
    own. Its machine connection, which only restores and detaches chats, is
    not played, so the turn's closing detach just logs that it can't."""
    relay = RedisShimRelay()
    socket = FakeWebSocket()
    serving = asyncio.create_task(
        ShimConnectionManager(relay=relay).serve_websocket(
            chat,
            socket,
            ShimHello(
                machine_id=_MACHINE,
                platform="linux",
                arch="x86_64",
                allowed_root=_ROOT,
                capabilities=["shell", "files"],
            ),
            user_id=user_id,
            client_id=ChatConfig().local_pc_executor_oauth_client_id,
        )
    )
    try:
        await relay.wait_for_presence(chat, timeout=10)
        yield
    finally:
        await socket.close()
        await asyncio.wait_for(serving, timeout=10)


async def _signed_up(email: str) -> str:
    """A person who signed up with *email* and has opened the platform once."""
    user_id = str(uuid.uuid4())
    await AuthUser.prisma().create(data={"id": user_id, "name": "Ada", "email": email})
    await get_or_create_user_with_status(
        {"sub": user_id, "email": email, "user_metadata": {"name": "Ada"}}
    )
    return user_id


async def _local_pc_chat(user_id: str) -> str:
    """A chat bound to a folder on the person's computer, stored as the chat
    create route stores it once the computer has granted the folder."""
    org_id, team_id = await personal_org_tenancy(user_id)
    chat = await create_chat_session(
        user_id,
        dry_run=False,
        organization_id=org_id,
        team_id=team_id,
        execution_target=LocalExecutionTargetMetadata(
            machine_id=_MACHINE,
            directory_ref="directory-1",
            allowed_root=_ROOT,
            root_fingerprint="a" * 64,
            root_grant="grant-1",
        ),
    )
    # A titled chat asks no model for its title.
    await update_session_title(chat.session_id, user_id, "Projects")
    return chat.session_id


def _rows(reloaded: dict[str, Any]) -> list[tuple[str, str]]:
    return [(m["role"], m["content"]) for m in reloaded["messages"]]


def _require_cli() -> None:
    """The connected message runs the bundled Claude Code CLI. The Linux SDK
    wheel bundles one, so there a missing one fails the test."""
    if _resolve_cli_path() is not None:
        return
    if platform.system() == "Linux":
        pytest.fail("No Claude Code CLI binary: the Linux SDK wheel bundles one")
    pytest.skip("No Claude Code CLI binary on this platform")
