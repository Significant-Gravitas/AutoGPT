"""Whose cloud computer a chat gets, and what a deleted chat leaves for its id,
through the real app: the chat routes, the database and Redis are real, and E2B
is a fake that keeps the boxes it makes.
"""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from e2b import SandboxQuery, SandboxState
from e2b.exceptions import SandboxNotFoundException
from pydantic import BaseModel

from backend.api.features.chat import routes as chat_routes
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.desktop._api import DesktopStream
from backend.blocks.desktop._common import user_volume_name
from backend.copilot import computer, transports
from backend.copilot.pending_messages import (
    PendingMessage,
    peek_pending_count,
    peek_pending_messages,
    push_pending_message,
)
from backend.copilot.tools import e2b_sandbox
from backend.copilot.tools.e2b_sandbox import SandboxOwner
from backend.data.db import prisma
from backend.data.redis_client import get_redis_async
from backend.util.background import _background_tasks
from backend.util.e2b_network import forget_sandbox

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"


class Box(BaseModel):
    sandbox_id: str
    metadata: dict[str, str]
    volumes: list[str]
    state: SandboxState = SandboxState.RUNNING
    started_at: datetime
    cpu_count: int = 1
    memory_mb: int = 2048
    template_id: str = "template"

    async def is_running(self) -> bool:
        return True

    async def pause(self) -> None:
        self.state = SandboxState.PAUSED


class FakeE2B:
    """Stands in for ``e2b.AsyncSandbox``."""

    def __init__(self) -> None:
        self.boxes: dict[str, Box] = {}
        self.connected: list[str] = []
        self.kills_fail = False
        self.listing_fails = False
        self.while_creating: Callable[[], Awaitable[None]] | None = None

    async def create(
        self, *, metadata: dict[str, str], volume_mounts: dict | None, **_: Any
    ) -> Box:
        if self.while_creating:
            await self.while_creating()
        box = Box(
            sandbox_id=f"box-{uuid.uuid4().hex}",
            metadata=metadata,
            volumes=list((volume_mounts or {}).values()),
            started_at=datetime.now(timezone.utc),
        )
        self.boxes[box.sandbox_id] = box
        return box

    async def connect(self, sandbox_id: str, **_: Any) -> Box:
        self.connected.append(sandbox_id)
        self.boxes[sandbox_id].state = SandboxState.RUNNING
        return self.boxes[sandbox_id]

    async def get_info(self, sandbox_id: str, **_: Any) -> Box:
        if sandbox_id not in self.boxes:
            raise SandboxNotFoundException(sandbox_id)
        return self.boxes[sandbox_id]

    async def kill(self, sandbox_id: str, **_: Any) -> bool:
        if self.kills_fail:
            raise ConnectionError("E2B is down")
        return self.boxes.pop(sandbox_id, None) is not None

    def list(self, *, query: SandboxQuery, **_: Any) -> "Listing":
        if self.listing_fails:
            raise ConnectionError("E2B is down")
        wanted = (query.metadata or {}).items()
        return Listing(
            [box for box in self.boxes.values() if wanted <= box.metadata.items()]
        )


class Listing:
    def __init__(self, boxes: list[Box]) -> None:
        self._boxes = boxes

    async def next_items(self) -> list[Box]:
        return self._boxes


class Screen:
    """Stands in for the desktop started inside a box."""

    def __init__(self, sandbox: Box) -> None:
        self._sandbox = sandbox

    async def ensure_display(self, *_: Any) -> None: ...

    async def is_workspace_mounted(self) -> bool:
        return True

    async def ensure_persistent_home(self) -> None: ...

    async def stop_stream(self) -> None: ...

    async def start_stream(self, password: str | None) -> tuple[DesktopStream, str]:
        box_id = self._sandbox.sandbox_id
        stream = DesktopStream(url=f"https://{box_id}.test/", sandbox_id=box_id)
        return stream, password or uuid.uuid4().hex


@pytest.fixture(autouse=True)
def a_model_to_chat_with(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(transports, "is_deployment_chat_available", lambda: True)


@pytest_asyncio.fixture(loop_scope="session")
async def e2b(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeE2B]:
    fake = FakeE2B()
    monkeypatch.setenv("CHAT_USE_E2B_SANDBOX", "true")
    monkeypatch.setenv("CHAT_E2B_API_KEY", "test-key")
    monkeypatch.setattr(computer, "chat_config", chat_routes.ChatConfig())
    monkeypatch.setattr(e2b_sandbox, "AsyncSandbox", fake)
    monkeypatch.setattr(e2b_sandbox, "DesktopSession", Screen)
    monkeypatch.setattr(computer, "DesktopSession", Screen)
    monkeypatch.setattr(e2b_sandbox, "ensure_template", AsyncMock())
    monkeypatch.setattr(e2b_sandbox, "take_baseline", AsyncMock())
    monkeypatch.setattr(e2b_sandbox, "run_internal", AsyncMock())
    monkeypatch.setattr(e2b_sandbox, "sleep", AsyncMock())
    monkeypatch.setattr(
        e2b_sandbox, "resolve_volume", AsyncMock(side_effect=lambda name, _key: name)
    )
    monkeypatch.setattr(computer, "platform_spend_refusal", AsyncMock(return_value=""))
    monkeypatch.setattr(computer, "_charge_box_time", AsyncMock())
    yield fake
    await _finish_kills()
    # Out of the count of running boxes, which every test here shares.
    for sandbox_id in fake.boxes:
        await forget_sandbox(sandbox_id)


async def test_a_chat_reusing_a_deleted_chats_id_gets_its_own_computer(
    api: httpx.AsyncClient,
    accounts: Accounts,
    e2b: FakeE2B,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _start_chat(api, first)
    firsts_box = await _open_computer(api, first, chat_id)
    assert e2b.boxes[firsts_box].volumes == [user_volume_name(first.user_id)]

    e2b.kills_fail = True
    await _delete_chat(api, first, chat_id)
    # Before the kill has run, the id already leads to no box.
    assert await _cached_box(chat_id) is None
    await _finish_kills()
    assert firsts_box in e2b.boxes
    errors = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    assert [e for e in errors if firsts_box in e]

    await _start_chat(api, second, chat_id)
    assert await _shown_box(api, second, chat_id) is None
    e2b.connected.clear()
    seconds_box = await _open_computer(api, second, chat_id)

    assert seconds_box != firsts_box
    assert e2b.connected == []
    assert e2b.boxes[seconds_box].metadata["autogpt_user"] == second.user_id
    assert e2b.boxes[seconds_box].volumes == [user_volume_name(second.user_id)]
    assert await _shown_box(api, second, chat_id) == seconds_box


async def test_a_box_still_cached_for_the_id_is_left_alone(
    api: httpx.AsyncClient, accounts: Accounts, e2b: FakeE2B
) -> None:
    """The person is checked where the box is handed over too, not only by the
    delete having forgotten it."""
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _start_chat(api, first)
    firsts_box = await _open_computer(api, first, chat_id)
    e2b.kills_fail = True
    await _delete_chat(api, first, chat_id)
    await _finish_kills()
    redis = await get_redis_async()
    await redis.set(_key(chat_id), firsts_box)

    await _start_chat(api, second, chat_id)
    e2b.connected.clear()
    seconds_box = await _open_computer(api, second, chat_id)

    assert seconds_box != firsts_box
    assert e2b.connected == []
    assert firsts_box in e2b.boxes
    assert await _cached_box(chat_id) == seconds_box


async def test_a_late_kill_ends_the_deleted_chats_box_and_not_the_next_ones(
    api: httpx.AsyncClient,
    accounts: Accounts,
    e2b: FakeE2B,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _start_chat(api, first)
    await _open_computer(api, first, chat_id)
    e2b.kills_fail = e2b.listing_fails = True
    seconds_box = ""

    async def the_id_is_reused_before_the_next_try(_seconds: float) -> None:
        nonlocal seconds_box
        if not seconds_box:
            await _start_chat(api, second, chat_id)
            seconds_box = await _open_computer(api, second, chat_id)
            e2b.kills_fail = e2b.listing_fails = False

    monkeypatch.setattr(e2b_sandbox, "sleep", the_id_is_reused_before_the_next_try)
    await _delete_chat(api, first, chat_id)
    await _finish_kills()

    assert seconds_box
    assert list(e2b.boxes) == [seconds_box]
    assert await _cached_box(chat_id) == seconds_box


async def test_a_chat_that_takes_the_id_during_the_delete_loses_nothing(
    api: httpx.AsyncClient,
    accounts: Accounts,
    e2b: FakeE2B,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first, second = await accounts.personal(), await accounts.personal()
    chat_id = await _start_chat(api, first)
    await _open_computer(api, first, chat_id)
    await push_pending_message(chat_id, PendingMessage(content="the deleted chat's"))
    next_ones = PendingMessage(content="the next chat's")
    delete_the_row = chat_routes.delete_chat_session
    seconds_box = ""

    async def and_the_id_is_taken_at_once(*args: Any, **scope: Any) -> bool:
        nonlocal seconds_box
        deleted = await delete_the_row(*args, **scope)
        await _start_chat(api, second, chat_id)
        seconds_box = await _open_computer(api, second, chat_id)
        await push_pending_message(chat_id, next_ones)
        return deleted

    monkeypatch.setattr(chat_routes, "delete_chat_session", and_the_id_is_taken_at_once)
    await _delete_chat(api, first, chat_id)
    await _finish_kills()

    assert seconds_box
    assert list(e2b.boxes) == [seconds_box]
    assert await _cached_box(chat_id) == seconds_box
    assert await peek_pending_messages(chat_id) == [next_ones]


async def test_a_computer_still_starting_when_its_chat_is_deleted_is_ended(
    api: httpx.AsyncClient, accounts: Accounts, e2b: FakeE2B
) -> None:
    person = await accounts.personal()
    chat_id = await _start_chat(api, person)

    async def the_chat_is_deleted() -> None:
        await _delete_chat(api, person, chat_id)
        await _finish_kills()

    e2b.while_creating = the_chat_is_deleted
    await _open_computer(api, person, chat_id)
    await _finish_kills()

    assert e2b.boxes == {}


async def test_a_deleted_chats_waiting_messages_go_with_it(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    person = await accounts.personal()
    chat_id = await _start_chat(api, person)
    await push_pending_message(chat_id, PendingMessage(content="for the next turn"))
    assert await peek_pending_count(chat_id) == 1

    await _delete_chat(api, person, chat_id)

    assert await peek_pending_count(chat_id) == 0


async def test_a_chat_that_stays_keeps_its_waiting_messages(
    api: httpx.AsyncClient, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    person = await accounts.personal()
    chat_id = await _start_chat(api, person)
    messages = [PendingMessage(content=f"message {n}") for n in range(2)]
    for message in messages:
        await push_pending_message(chat_id, message)
    delete_the_row = chat_routes.delete_chat_session

    async def after_a_turn_started(*args: Any, **scope: Any) -> bool:
        await prisma.chatsession.update(
            where={"id": chat_id}, data={"chatStatus": "running"}
        )
        return await delete_the_row(*args, **scope)

    monkeypatch.setattr(chat_routes, "delete_chat_session", after_a_turn_started)
    refused = await api.delete(f"{SESSIONS}/{chat_id}", headers=person.headers())

    assert refused.status_code == 409, refused.text
    assert await peek_pending_messages(chat_id) == messages


async def test_a_person_keeps_the_computer_of_their_own_chat(
    api: httpx.AsyncClient, accounts: Accounts, e2b: FakeE2B
) -> None:
    person = await accounts.personal()
    chat_id = await _start_chat(api, person)
    box = await _open_computer(api, person, chat_id)
    e2b.boxes[box].state = SandboxState.PAUSED

    assert await _open_computer(api, person, chat_id) == box
    assert list(e2b.boxes) == [box]

    await _delete_chat(api, person, chat_id)
    await _finish_kills()
    assert e2b.boxes == {}


async def _start_chat(
    api: httpx.AsyncClient, person: Account, chat_id: str | None = None
) -> str:
    chat_id = chat_id or str(uuid.uuid4())
    made = await api.post(
        SESSIONS, json={"session_id": chat_id}, headers=person.headers()
    )
    assert made.status_code == 200, made.text
    assert made.json()["id"] == chat_id
    return chat_id


async def _open_computer(api: httpx.AsyncClient, person: Account, chat_id: str) -> str:
    opened = await api.post(f"{SESSIONS}/{chat_id}/desktop", headers=person.headers())
    assert opened.status_code == 200, opened.text
    return opened.json()["sandbox_id"]


async def _shown_box(
    api: httpx.AsyncClient, person: Account, chat_id: str
) -> str | None:
    shown = await api.get(f"{SESSIONS}/{chat_id}/computer", headers=person.headers())
    assert shown.status_code == 200, shown.text
    box = shown.json()["box"]
    return box and box["sandbox_id"]


async def _delete_chat(api: httpx.AsyncClient, person: Account, chat_id: str) -> None:
    gone = await api.delete(f"{SESSIONS}/{chat_id}", headers=person.headers())
    assert gone.status_code == 204, gone.text


async def _finish_kills() -> None:
    for task in [
        task for task in _background_tasks if task.get_name().startswith("e2b-session-")
    ]:
        await task


def _key(chat_id: str) -> str:
    return SandboxOwner.for_session(chat_id).key()


async def _cached_box(chat_id: str) -> str | None:
    redis = await get_redis_async()
    raw = await redis.get(_key(chat_id))
    return raw.decode() if isinstance(raw, bytes) else raw
