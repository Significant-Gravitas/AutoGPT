"""That a turn broke off is in the chat itself: it survives the cached copy.

Each engine runs a turn against a fake provider and saves to Postgres as it does in
production. The cache is emptied before the chat is read again.
"""

from collections.abc import AsyncIterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import pytest_asyncio
from aiohttp import web

from backend.api.request_path.conftest import Accounts
from backend.copilot.baseline import service as baseline
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    append_and_save_message,
    create_chat_session,
    get_chat_session,
    invalidate_session_cache,
    upsert_chat_session,
)
from backend.copilot.response_model import StreamCheckpoint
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
from .turn_ending import has_no_answer, how_it_ended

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
    async with _DropsTheSecondCall() as provider:
        [scenario] = [s for s in SCENARIOS if s.id == "baseline-openrouter"]
        turn = BaselineTurns(
            monkeypatch,
            _config(baseline.config, scenario, provider),
            provider,
            path=scenario.client_path,
            model=scenario.model,
        )
        monkeypatch.setattr(baseline, "upsert_chat_session", upsert_chat_session)
        await turn(chat, str(chat.messages[-1].content), new_pod=False)

    rows = await _read_again(chat)
    assert [row.role for row in rows] == ["user", "assistant", "assistant", "tool"]
    assert has_no_answer(how_it_ended(rows))


async def test_an_sdk_turn_closed_after_its_last_row_was_saved(
    chat: ChatSession, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row is in the database already when the turn breaks off."""
    monkeypatch.setattr(sdk_service, "_FLUSH_MESSAGE_THRESHOLD", 1)
    async with FakeProvider() as provider:
        [scenario] = [s for s in SCENARIOS if s.id == "sdk-anthropic"]
        turns = SdkTurns(
            tmp_path,
            monkeypatch,
            provider,
            _config(sdk_service.config, scenario, provider),
        )
        with ExitStack() as stack:
            stubs: dict[str, Any] = {
                **turns._stubs(chat),
                "upsert_chat_session": upsert_chat_session,
            }
            for name, value in stubs.items():
                stack.enter_context(patch.object(sdk_service, name, value))
            stream = sdk_service.stream_chat_completion_sdk(
                session_id=chat.session_id,
                message=chat.messages[-1].content,
                is_user_message=True,
                user_id=chat.user_id,
                session=chat,
                envelope=root_envelope("turn-1", session_id=chat.session_id),
            )
            async for event in stream:
                if isinstance(event, StreamCheckpoint):
                    break
            saved = [row.role for row in await _read_again(chat)]
            await stream.aclose()

    rows = await _read_again(chat)
    # Nothing was added after the save: the note went to a row that was there.
    assert [row.role for row in rows] == saved == ["user", "assistant", "tool"]
    assert has_no_answer(how_it_ended(rows))


async def _read_again(chat: ChatSession) -> list[ChatMessage]:
    await invalidate_session_cache(chat.session_id)
    stored = await get_chat_session(chat.session_id)
    assert stored is not None
    return stored.messages


class _DropsTheSecondCall(FakeProvider):
    """Hangs up once the tool it called gave its result."""

    def __init__(self) -> None:
        super().__init__()
        self._asked = 0

    async def _chat(self, request: web.Request, route: Route) -> web.StreamResponse:
        self._asked += 1
        if self._asked == 1:
            return await super()._chat(request, route)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        assert request.transport is not None
        request.transport.close()
        return response
