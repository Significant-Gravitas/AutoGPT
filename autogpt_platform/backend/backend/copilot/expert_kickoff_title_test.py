"""A hire's opening chat is titled after the expert, never from the hidden
kickoff prompt, in either engine. Every other chat keeps its generated title."""

import asyncio
import contextlib
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.baseline import service as baseline
from backend.copilot.baseline.service_cancellation_test import baseline_io
from backend.copilot.expert_kickoff import (
    EXPERT_KICKOFF_PROMPT,
    expert_kickoff_metadata,
)
from backend.copilot.model import ChatMessage, ChatSession, ChatSessionMetadata
from backend.copilot.sdk import retry_scenarios_test as scenarios
from backend.copilot.sdk import service as sdk
from backend.copilot.sdk.conftest import build_test_transcript
from backend.copilot.sdk.service import stream_chat_completion_sdk

__all__ = ["baseline_io"]

_SDK = "backend.copilot.sdk.service"
_SERVICE = "backend.copilot.service"
_turns = scenarios.TestStreamChatCompletionRetryIntegration()
EXPERT_ID = "expert-1"
TYPED = "Plan my week"


def _session(*, kickoff: bool) -> ChatSession:
    """A new chat whose only row is the hire's kickoff or a typed message."""
    message = EXPERT_KICKOFF_PROMPT if kickoff else TYPED
    return ChatSession(
        session_id="sess-title",
        user_id="user-1",
        usage=[],
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        title=None,
        expert_id=EXPERT_ID if kickoff else None,
        messages=[
            ChatMessage(
                role="user",
                content=message,
                metadata=expert_kickoff_metadata(EXPERT_ID) if kickoff else None,
            ),
        ],
        metadata=ChatSessionMetadata(origin="interactive"),
    )


@contextlib.contextmanager
def _title_spies():
    """Spy on both title paths: the generator and the direct title save."""
    experts = MagicMock()
    experts.get_expert = AsyncMock(return_value=SimpleNamespace(name="Ada"))
    with (
        patch(f"{_SERVICE}.update_session_title", new=AsyncMock()) as save_title,
        patch(f"{_SERVICE}.experts_db", new=MagicMock(return_value=experts)),
    ):
        yield save_title


async def _drain(tasks: set[asyncio.Task]) -> None:
    if tasks:
        await asyncio.gather(*list(tasks), return_exceptions=True)


async def _baseline_turn(
    monkeypatch: pytest.MonkeyPatch, session: ChatSession
) -> tuple[AsyncMock, AsyncMock]:
    stream = MagicMock()
    stream.__aiter__.return_value = []
    stream.close = AsyncMock()
    generate_title = AsyncMock()
    monkeypatch.setattr(
        baseline, "call_provider_stream", AsyncMock(return_value=stream)
    )
    monkeypatch.setattr(baseline, "download_transcript", AsyncMock(return_value=None))
    monkeypatch.setattr(baseline, "clear_pending_question", AsyncMock())
    monkeypatch.setattr(
        baseline, "build_skills_update_notice", AsyncMock(return_value="")
    )
    for name in (
        "build_expert_identity_suffix",
        "build_budget_ctx",
        "build_session_context",
        "build_skills_context",
    ):
        monkeypatch.setattr(baseline, name, AsyncMock(return_value=""))
    monkeypatch.setattr(f"{_SERVICE}.build_expert_context", AsyncMock(return_value=[]))
    monkeypatch.setattr(baseline, "_enqueue_graphiti_turn", AsyncMock())
    monkeypatch.setattr(baseline, "capture_chat_turn", AsyncMock())
    monkeypatch.setattr(baseline, "_update_title_async", generate_title)
    with _title_spies() as save_title:
        async with asyncio.timeout(10):
            async for _ in baseline.stream_chat_completion_baseline(
                session.session_id,
                message=session.messages[-1].content,
                user_id=session.user_id,
                session=session,
                is_user_message=True,
            ):
                pass
        await _drain(baseline._background_tasks)
    return generate_title, save_title


async def _sdk_turn(session: ChatSession) -> tuple[AsyncMock, AsyncMock]:
    patches = scenarios._make_sdk_patches(
        session,
        original_transcript=build_test_transcript([]),
        compacted_transcript=None,
        client_side_effect=lambda *_a, **_k: _turns._make_client_mock(
            result_message=_turns._make_result_message()
        ),
    )
    with contextlib.ExitStack() as stack:
        for target, kwargs in patches:
            stack.enter_context(patch(target, **kwargs))
        generate_title = stack.enter_context(
            patch(f"{_SDK}._update_title_async", new_callable=AsyncMock)
        )
        for target in (
            "clear_pending_question",
            "active_mode",
            "build_session_context",
            "build_turn_budget_block",
            "persist_and_record_usage",
            "build_builder_system_prompt_suffix",
            "build_expert_identity_suffix",
            "capture_chat_turn",
        ):
            stack.enter_context(
                patch(f"{_SDK}.{target}", new_callable=AsyncMock, return_value="")
            )
        stack.enter_context(
            patch(
                f"{_SDK}.first_message_expert_context",
                new_callable=AsyncMock,
                return_value=[],
            )
        )
        save_title = stack.enter_context(_title_spies())
        async with asyncio.timeout(30):
            async for _ in stream_chat_completion_sdk(
                session_id=session.session_id,
                message=session.messages[-1].content,
                is_user_message=True,
                user_id=session.user_id,
                session=session,
            ):
                pass
        await _drain(sdk._background_tasks)
    return generate_title, save_title


def _assert_title(
    generate_title: AsyncMock, save_title: AsyncMock, *, kickoff: bool
) -> None:
    if kickoff:
        for call in generate_title.call_args_list:
            assert EXPERT_KICKOFF_PROMPT not in call.args
        generate_title.assert_not_called()
        save_title.assert_awaited_once_with(
            "sess-title", "user-1", "Getting started with Ada", only_if_empty=True
        )
        return
    save_title.assert_not_called()
    generate_title.assert_called_once()
    assert generate_title.call_args.args[:3] == ("sess-title", TYPED, "user-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("kickoff", [True, False])
async def test_the_baseline_engine_titles_a_hire_after_the_expert(
    monkeypatch: pytest.MonkeyPatch, baseline_io: list[ChatSession], kickoff: bool
) -> None:
    generate_title, save_title = await _baseline_turn(
        monkeypatch, _session(kickoff=kickoff)
    )

    _assert_title(generate_title, save_title, kickoff=kickoff)


@pytest.mark.asyncio
@pytest.mark.parametrize("kickoff", [True, False])
async def test_the_sdk_engine_titles_a_hire_after_the_expert(kickoff: bool) -> None:
    generate_title, save_title = await _sdk_turn(_session(kickoff=kickoff))

    _assert_title(generate_title, save_title, kickoff=kickoff)
