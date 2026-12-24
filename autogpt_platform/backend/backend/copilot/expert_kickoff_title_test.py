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
from backend.copilot.service import _set_expert_kickoff_title

__all__ = ["baseline_io"]

_SDK = "backend.copilot.sdk.service"
_SERVICE = "backend.copilot.service"
_turns = scenarios.TestStreamChatCompletionRetryIntegration()
EXPERT_ID = "expert-1"
TYPED = "Plan my week"


def _session(*, kickoff: bool, expert_chat: bool = False) -> ChatSession:
    """A new chat whose only row is the hire's kickoff or a typed message,
    in an expert's chat or a plain one."""
    message = EXPERT_KICKOFF_PROMPT if kickoff else TYPED
    return ChatSession(
        session_id="sess-title",
        user_id="user-1",
        usage=[],
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        title=None,
        expert_id=EXPERT_ID if kickoff or expert_chat else None,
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
        "build_matched_skills_notice",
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
            "build_matched_skills_notice",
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
        generate_title.assert_not_called()
        save_title.assert_awaited_once_with(
            "sess-title", "user-1", "Getting started with Ada", only_if_empty=True
        )
        return
    save_title.assert_not_called()
    generate_title.assert_called_once()
    assert generate_title.call_args.args[:3] == ("sess-title", TYPED, "user-1")


# The hire's kickoff; a typed first message in a plain chat; and a typed
# first message in an expert's chat, which still gets a generated title.
_CHATS = pytest.mark.parametrize(
    "kickoff, expert_chat",
    [(True, True), (False, False), (False, True)],
    ids=["kickoff", "typed", "typed-in-expert-chat"],
)


@pytest.mark.asyncio
@_CHATS
async def test_the_baseline_engine_titles_a_hire_after_the_expert(
    monkeypatch: pytest.MonkeyPatch,
    baseline_io: list[ChatSession],
    kickoff: bool,
    expert_chat: bool,
) -> None:
    generate_title, save_title = await _baseline_turn(
        monkeypatch, _session(kickoff=kickoff, expert_chat=expert_chat)
    )

    _assert_title(generate_title, save_title, kickoff=kickoff)


@pytest.mark.asyncio
@_CHATS
async def test_the_sdk_engine_titles_a_hire_after_the_expert(
    kickoff: bool, expert_chat: bool
) -> None:
    generate_title, save_title = await _sdk_turn(
        _session(kickoff=kickoff, expert_chat=expert_chat)
    )

    _assert_title(generate_title, save_title, kickoff=kickoff)


async def _kickoff_title_for(expert: object) -> AsyncMock:
    """Run the kickoff title for one expert lookup result (a value, ``None``
    or an exception) and return the title save."""
    experts = MagicMock()
    experts.get_expert = AsyncMock(
        side_effect=expert if isinstance(expert, Exception) else None,
        return_value=expert,
    )
    with (
        patch(f"{_SERVICE}.update_session_title", new=AsyncMock()) as save_title,
        patch(f"{_SERVICE}.experts_db", new=MagicMock(return_value=experts)),
    ):
        await _set_expert_kickoff_title("sess-title", "user-1", EXPERT_ID)
    return save_title


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name, title",
    [
        ("Ada", "Getting started with Ada"),
        ("  Ada \n\t Lovelace  ", "Getting started with Ada Lovelace"),
        (
            "A" * 100,
            ("Getting started with " + "A" * 100)[:47] + "...",
        ),
    ],
    ids=["plain", "odd-whitespace", "long"],
)
async def test_the_kickoff_title_is_one_line_within_the_title_cap(
    name: str, title: str
) -> None:
    save_title = await _kickoff_title_for(SimpleNamespace(name=name))

    save_title.assert_awaited_once_with(
        "sess-title", "user-1", title, only_if_empty=True
    )
    assert len(title) <= 50


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expert",
    [None, RuntimeError("database down"), SimpleNamespace(name=" \n\t ")],
    ids=["expert-missing", "lookup-error", "blank-name"],
)
async def test_the_kickoff_title_leaves_the_chat_untitled_without_a_name(
    expert: object,
) -> None:
    save_title = await _kickoff_title_for(expert)

    save_title.assert_not_called()
