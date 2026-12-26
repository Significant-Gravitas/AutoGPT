"""Cost and learning capture across a building-mode interruption and relaunch."""

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from claude_agent_sdk import AssistantMessage, TextBlock

from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamError,
    StreamTextDelta,
)
from backend.copilot.sdk.service import stream_chat_completion_sdk
from backend.copilot.transcript import cli_session_path
from backend.copilot.turn_ending import how_it_ended

from .conftest import build_cli_cost_row, build_test_transcript
from .retry_scenarios_test import _make_sdk_patches
from .turn_cost_test import _CALL_COST, _SDK_CWD, _SESSION_ID, _SVC, _result


@pytest.mark.asyncio
@pytest.mark.parametrize("result_before_restart", [False, True])
@pytest.mark.parametrize("stream_turn_start", [None, 1])
async def test_building_restart_preserves_cost_and_learning_capture(
    result_before_restart, stream_turn_start, tmp_path, monkeypatch
):
    with _restarting(result_before_restart, tmp_path, monkeypatch) as turn:
        session, launched, persist, capture = turn
        events = [
            event async for event in _stream(session, turn_start=stream_turn_start)
        ]
        await asyncio.sleep(0)

    assert [options.resume for options in launched] == [_SESSION_ID, _SESSION_ID]
    assert session.guide_in_system_prompt
    assert not any(isinstance(event, StreamError) for event in events)
    persist.assert_awaited_once()
    assert persist.await_args.kwargs["cost_usd"] == pytest.approx(2 * _CALL_COST)
    capture.assert_awaited_once()
    assert capture.await_args is not None
    assert capture.await_args.args[0] == "test-user"
    assert capture.await_args.args[1] is session
    assert capture.await_args.args[3] == "build an agent"
    assert capture.await_args.kwargs["initiating_user"] is session.messages[2]
    assert [message.content for message in session.messages[3:]] == [
        "before restart",
        "after restart",
    ]
    assert [message.content for message in capture.await_args.args[2]] == [
        "before restart",
        "after restart",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("result_before_restart", [False, True])
async def test_a_stop_after_the_restart_is_noted(
    result_before_restart, tmp_path, monkeypatch
):
    """Also when the CLI had sent its result, the end of a reply, before it."""
    with _restarting(result_before_restart, tmp_path, monkeypatch) as turn:
        session, launched, *_ = turn
        stream = _stream(session)
        try:
            async for event in stream:
                if isinstance(event, StreamTextDelta) and len(launched) == 2:
                    break
        finally:
            await stream.aclose()

    assert session.messages[-1].content == "after restart"
    assert how_it_ended(session.messages) == "broke off"


def _stream(
    session: ChatSession, *, turn_start: int | None = None
) -> AsyncGenerator[StreamBaseResponse, None]:
    return stream_chat_completion_sdk(
        session_id=_SESSION_ID,
        message="build an agent",
        is_user_message=True,
        user_id="test-user",
        session=session,
        turn_start=turn_start,
    )


@contextlib.contextmanager
def _restarting(
    result_before_restart: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[tuple[ChatSession, list, AsyncMock, AsyncMock]]:
    """A turn whose CLI is relaunched for building mode, before or after the first
    one sent its result."""
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    session_file = Path(cli_session_path(_SDK_CWD, _SESSION_ID))
    session_file.parent.mkdir(parents=True)
    transcript = build_test_transcript(
        [("user", "prior question"), ("assistant", "prior answer")]
    ) + build_cli_cost_row(_SESSION_ID, _CALL_COST)
    session = ChatSession(
        session_id=_SESSION_ID,
        user_id="test-user",
        usage=[],
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        messages=[
            ChatMessage(role="user", content="prior question"),
            ChatMessage(role="assistant", content="prior answer"),
            ChatMessage(role="user", content="build an agent"),
        ],
    )
    launched = []

    def client_factory(*args, **kwargs):
        launched.append(kwargs["options"])
        first_process = len(launched) == 1

        async def receive():
            if first_process:
                with session_file.open("a") as handle:
                    handle.write(build_cli_cost_row(_SESSION_ID, 2 * _CALL_COST))
                session.building_mode_requested = not result_before_restart
            yield AssistantMessage(
                content=[
                    TextBlock(
                        text="before restart" if first_process else "after restart"
                    )
                ],
                model="claude-sonnet-4-6",
            )
            if first_process:
                session.building_mode_requested = True
            yield _result((2 if first_process else 3) * _CALL_COST)

        client = MagicMock()
        client.query = AsyncMock()
        client.interrupt = AsyncMock()
        client.receive_response = receive
        context = AsyncMock()
        context.__aenter__.return_value = client
        context.__aexit__.return_value = None
        return context

    patches = _make_sdk_patches(
        session,
        original_transcript=transcript,
        compacted_transcript=None,
        client_side_effect=client_factory,
    )
    with contextlib.ExitStack() as stack:
        for target, kwargs in patches:
            stack.enter_context(patch(target, **kwargs))
        stack.enter_context(
            patch(
                f"{_SVC}.build_skills_update_notice",
                new_callable=AsyncMock,
                return_value=None,
            )
        )
        stack.enter_context(
            patch(
                f"{_SVC}.build_builder_system_prompt_suffix",
                new_callable=AsyncMock,
                side_effect=["", "<building_guide>guide</building_guide>"],
            )
        )
        persist = stack.enter_context(
            patch(f"{_SVC}.persist_and_record_usage", new_callable=AsyncMock)
        )
        capture = stack.enter_context(
            patch(f"{_SVC}.capture_chat_turn", new_callable=AsyncMock)
        )
        stack.enter_context(patch(f"{_SVC}.resolve_answered", new=_no_answered_cards))
        yield session, launched, persist, capture


async def _no_answered_cards(*_: Any, **__: Any) -> AsyncGenerator[Any, None]:
    return
    yield
