"""That a turn broke off is in the chat itself: it survives the cached copy.

Each engine runs a turn against a fake provider and saves to Postgres as it does in
production, and the rows are read from there.
"""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from aiohttp import web

from backend.api.request_path.conftest import Accounts
from backend.copilot import pending_message_helpers
from backend.copilot.baseline import service as baseline
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    append_and_save_message,
    create_chat_session,
    upsert_chat_session,
)
from backend.copilot.pending_messages import PendingMessage
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamCheckpoint,
    StreamPendingDrained,
)
from backend.copilot.sdk import service as sdk_service
from backend.copilot.tree import root_envelope
from backend.data.db import prisma

from .billing_e2e.baseline_turns import BaselineTurns
from .billing_e2e.invoice import Route
from .billing_e2e.ledger import PlatformLedger
from .billing_e2e.provider import FakeProvider
from .billing_e2e.replies import TOOL_MARKER
from .billing_e2e.scenarios import SCENARIOS
from .billing_e2e.sdk_turns import SdkTurns
from .billing_e2e.thread_billing_test import _config
from .turn_ending import how_it_ended, note_broke_off

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def chat() -> AsyncIterator[ChatSession]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    accounts = Accounts()
    try:
        person = await accounts.personal()
        opened = await create_chat_session(person.user_id, dry_run=False)
        asked = await append_and_save_message(
            opened.session_id,
            ChatMessage(role="user", content=f"look it up {TOOL_MARKER}"),
        )
        assert asked is not None
        asked.title = "A turn that breaks off"
        yield asked
    finally:
        await accounts.clean_up()
        if connected_here:
            await prisma.disconnect()


@pytest.fixture(autouse=True)
def ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    PlatformLedger().install(monkeypatch)


async def test_a_baseline_turn_whose_provider_failed_after_a_tool(
    chat: ChatSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _BreaksAfterTheTool() as provider:
        await _baseline(monkeypatch, provider)(
            chat, str(chat.messages[-1].content), new_pod=False
        )

    rows = await _stored(chat)
    assert [row.role for row in rows] == ["user", "assistant", "assistant", "tool"]
    assert how_it_ended(rows) == "broke off"


async def test_a_baseline_turn_closed_after_it_took_up_a_message(
    chat: ChatSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before the model answers it."""
    async with _BreaksAfterTheTool(hangs=True) as provider:
        _baseline(monkeypatch, provider)
        monkeypatch.setattr(baseline, "drain_pending_messages", _one_waits())
        stream = baseline.stream_chat_completion_baseline(**_asked(chat))
        saved = await _close_at(StreamPendingDrained, stream, chat)

    rows = await _stored(chat)
    assert [row.role for row in rows] == saved
    assert saved == ["user", "assistant", "tool", "user"]
    assert how_it_ended(rows) == "broke off"


@pytest.mark.parametrize("closed_at", [StreamCheckpoint, StreamPendingDrained])
async def test_an_sdk_turn_closed_after_its_last_row_was_saved(
    closed_at: type[StreamBaseResponse],
    chat: ChatSession,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The row is in the database already when the turn breaks off: the result of its
    call, or a message of the user's it took up."""
    takes_one_up = closed_at is StreamPendingDrained
    monkeypatch.setattr(sdk_service, "_FLUSH_MESSAGE_THRESHOLD", 1)
    monkeypatch.setattr(
        pending_message_helpers, "upsert_chat_session", upsert_chat_session
    )
    async with FakeProvider() as provider:
        [scenario] = [s for s in SCENARIOS if s.id == "sdk-anthropic"]
        turns = SdkTurns(
            tmp_path,
            monkeypatch,
            provider,
            _config(sdk_service.config, scenario, provider),
        )
        stubs: dict[str, Any] = {
            **turns._stubs(chat),
            "upsert_chat_session": upsert_chat_session,
        }
        if takes_one_up:
            stubs["drain_pending_for_persist"] = _one_waits()
        with ExitStack() as stack:
            for name, value in stubs.items():
                stack.enter_context(patch.object(sdk_service, name, value))
            stream = sdk_service.stream_chat_completion_sdk(**_asked(chat))
            saved = await _close_at(closed_at, stream, chat)

    rows = await _stored(chat)
    # Nothing was added after the save: the note went to a row that was there.
    assert [row.role for row in rows] == saved
    assert saved == ["user", "assistant", "tool", *(["user"] if takes_one_up else [])]
    assert how_it_ended(rows) == "broke off"


async def test_the_note_leaves_the_rest_of_a_saved_row_alone(chat: ChatSession) -> None:
    """Others write to the row's metadata too, also after the turn has loaded it."""
    [asked] = chat.messages
    asked.metadata = {"loaded": "before"}
    await prisma.execute_raw(
        'UPDATE "ChatMessage" SET metadata = $2::jsonb WHERE "sessionId" = $1',
        chat.session_id,
        '{"loaded": "since", "outcome": "completed"}',
    )

    note_broke_off(chat.messages)
    await upsert_chat_session(chat)

    assert asked.metadata_to_add is None
    [stored] = await _stored(chat)
    assert how_it_ended([stored]) == "broke off"
    assert stored.metadata is not None
    assert stored.metadata["loaded"] == "since"
    assert stored.metadata["outcome"] == "completed"


def _baseline(monkeypatch: pytest.MonkeyPatch, provider: FakeProvider) -> BaselineTurns:
    [scenario] = [s for s in SCENARIOS if s.id == "baseline-openrouter"]
    turns = BaselineTurns(
        monkeypatch,
        _config(baseline.config, scenario, provider),
        provider,
        path=scenario.client_path,
        model=scenario.model,
    )
    for module in (baseline, pending_message_helpers):
        monkeypatch.setattr(module, "upsert_chat_session", upsert_chat_session)
    return turns


def _asked(chat: ChatSession) -> dict[str, Any]:
    return {
        "session_id": chat.session_id,
        "message": chat.messages[-1].content,
        "is_user_message": True,
        "user_id": chat.user_id,
        "session": chat,
        "envelope": root_envelope("turn-1", session_id=chat.session_id),
    }


def _one_waits() -> AsyncMock:
    """What the queue gives: one message of the user's, and then nothing."""
    waiting = [[PendingMessage(content="only Monday")]]
    return AsyncMock(side_effect=lambda *_: waiting.pop() if waiting else [])


async def _close_at(
    event_type: type[StreamBaseResponse],
    stream: AsyncGenerator[StreamBaseResponse, None],
    chat: ChatSession,
) -> list[str]:
    """Close *stream* at its first event of *event_type*, as a Stop between two
    events does. Gives the roles of the rows that were saved by then."""
    try:
        async for event in stream:
            if isinstance(event, event_type):
                break
        return [row.role for row in await _stored(chat)]
    finally:
        await stream.aclose()


async def _stored(chat: ChatSession) -> list[ChatMessage]:
    """The chat's rows as the database has them, whatever is cached."""
    rows = await prisma.chatmessage.find_many(
        where={"sessionId": chat.session_id}, order={"sequence": "asc"}
    )
    return [ChatMessage.from_db(row) for row in rows]


class _BreaksAfterTheTool(FakeProvider):
    """Hangs up once the tool it called gave its result, or *hangs* there."""

    def __init__(self, *, hangs: bool = False) -> None:
        super().__init__()
        self._hangs = hangs
        self._asked = 0

    async def _chat(self, request: web.Request, route: Route) -> web.StreamResponse:
        self._asked += 1
        if self._asked == 1:
            return await super()._chat(request, route)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        with suppress(ConnectionResetError):
            while self._hangs:
                await response.write(b": waiting\n\n")
                await asyncio.sleep(0.05)
        if request.transport is not None:
            request.transport.close()
        return response
