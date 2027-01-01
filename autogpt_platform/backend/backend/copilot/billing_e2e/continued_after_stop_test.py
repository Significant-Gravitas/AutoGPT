"""A chat stopped while a tool ran is answered when its next message runs
without the CLI session that was stopped.

The saved history then has a tool call without its result. The next turn starts
from the saved rows, when the transcript is gone, or from the transcript the
baseline engine made of them. The provider refuses a request with an open call,
as the real ones do.
"""

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any, Literal
from unittest.mock import AsyncMock

import psutil
import pytest

from backend.copilot.baseline import service as baseline
from backend.copilot.gate import policy as gate_policy
from backend.copilot.gate.policy import Effect
from backend.copilot.markers import is_error_marker
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.sdk.cli_environment_e2e_test import _config, _require_cli
from backend.copilot.sdk.tool_adapter import MCP_TOOL_PREFIX
from backend.copilot.session_cleanup import INTERRUPTED_TOOL_RESULT
from backend.copilot.tools.models import ToolResponseBase
from backend.copilot.transcript import TranscriptDownload

from .baseline_stop_test import _TEXT, _Chat, _HangingProvider
from .executor_turns import Executor, SdkTurnsViaExecutor
from .ledger import PlatformLedger
from .open_tool_calls_test import _StrictProvider
from .replies import AFTER_TOOL, GREETING, TOOL_MARKER
from .stop_mid_reply_test import (
    _clis_in,
    _Lookup,
    _paying_user,
    _StoppedExecutor,
    execution_loop,
)
from .wire import TOOL_NAME

paying_user = _paying_user
_execution_loop = execution_loop


@pytest.mark.asyncio(loop_scope="function")
async def test_an_sdk_chat_whose_transcript_is_gone(
    ledger: PlatformLedger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    execution_loop: asyncio.AbstractEventLoop,
) -> None:
    _require_cli()
    session = ChatSession.new("stop-in-a-tool-e2e-user", dry_run=False)
    session.title = "Stopped in a tool"
    cwd = tmp_path / "copilot-cwd"
    monkeypatch.setitem(gate_policy._EFFECTS, TOOL_NAME, Effect.READ)
    tool = _HangingLookup()
    async with _StrictProvider() as provider:
        provider.tool_name = f"{MCP_TOOL_PREFIX}{TOOL_NAME}"
        executor = _StoppedExecutor(
            monkeypatch, _config(), session, execution_loop, cwd
        )
        turns = SdkTurnsViaExecutor(
            tmp_path,
            monkeypatch,
            provider,
            _config(),
            executor,
            served_tools={TOOL_NAME: tool},
        )
        try:
            executor.stop_when = tool.running
            await _send(turns, session, f"look it up {TOOL_MARKER}")
            executor.stop_when = None
            await turns._delete("", session.session_id)
            for text in ("never mind, just say hi", "and again"):
                await _send(turns, session, text)
            await ledger.settle()
        finally:
            for process in _clis_in(cwd):
                with contextlib.suppress(psutil.Error):
                    process.kill()

    assert executor.stopped_mid_reply, "the tool never ran"
    assert any(row.tool_calls for row in session.messages)
    # The turn after the Stop had nothing to resume, the one after it had that.
    assert [resumed for _, resumed in turns.resumed] == [None, None, session.session_id]
    # The history is part of the next message, so the model asks for the tool again.
    _assert_each_was_answered(session, provider, AFTER_TOOL, GREETING)


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize("read_as", ["baseline", "sdk"])
async def test_a_baseline_chat_continued_on_the_sdk_engine(
    read_as: Literal["baseline", "sdk"],
    ledger: PlatformLedger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI doesn't resume the baseline's transcript, unless what says whose
    it is could not be read: it counts as the CLI's own then."""
    _require_cli()
    async with _Provider("in a tool") as provider:
        chat = _Chat(provider, monkeypatch)
        await chat.send("plan my week", stop_at="in a tool")
        await chat.send("just Monday")
        transcript = _uploaded()
        executor = Executor(monkeypatch, _config(), chat.session, use_sdk=True)
        turns = SdkTurnsViaExecutor(
            tmp_path, monkeypatch, provider, _config(), executor
        )
        for sequence, row in enumerate(chat.session.messages):
            row.sequence = sequence
        turns._transcripts[chat.session.session_id] = TranscriptDownload(
            content=transcript, message_count=sequence + 1, mode=read_as
        )
        await _send(turns, chat.session, "and Friday")
        await ledger.settle()

    # The CLI drops a message with an open call, its text with it.
    history = json.dumps(provider.requests[-1]["messages"])
    assert _TEXT in history
    assert INTERRUPTED_TOOL_RESULT in history
    resumed = chat.session.session_id if read_as == "sdk" else None
    assert turns.resumed == [(0, resumed)]
    _assert_each_was_answered(chat.session, provider, GREETING, GREETING)


def _assert_each_was_answered(
    session: ChatSession, provider: _StrictProvider, *replies: str
) -> None:
    """The stopped message ends on its marker and those after it on *replies*."""
    assert provider.refused == 0
    last_rows = [
        before
        for before, after in zip(session.messages, [*session.messages[1:], None])
        if after is None or after.role == "user"
    ]
    stopped, *answered = last_rows
    assert is_error_marker(stopped)
    assert [row.content for row in answered] == [*replies]


async def _send(turns: SdkTurnsViaExecutor, session: ChatSession, text: str) -> None:
    """The next message, on a pod that has only what was uploaded."""
    session.messages.append(ChatMessage(role="user", content=text))
    await asyncio.wait_for(turns(session, text, new_pod=True), timeout=60)


def _uploaded() -> bytes:
    """The last transcript the baseline engine stored."""
    upload = baseline.upload_transcript
    assert isinstance(upload, AsyncMock)
    assert upload.await_args is not None
    return upload.await_args.kwargs["content"]


class _Provider(_HangingProvider, _StrictProvider):
    pass


class _HangingLookup(_Lookup):
    """Its first call never returns. *running* is set once that one runs, on the
    loop that made the tool."""

    def __init__(self) -> None:
        self.running = asyncio.Event()
        self._loop = asyncio.get_running_loop()

    async def _execute(
        self, user_id: str | None, session: ChatSession, **kwargs: Any
    ) -> ToolResponseBase:
        if not self.running.is_set():
            self._loop.call_soon_threadsafe(self.running.set)
            await asyncio.Event().wait()
        return await super()._execute(user_id, session, **kwargs)
