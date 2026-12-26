import asyncio
from collections import deque
from collections.abc import Iterator
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai.types.chat import ChatCompletionChunk

from backend.copilot import pending_message_helpers
from backend.copilot.baseline import service
from backend.copilot.context import set_execution_context
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.model_router import ResolvedModel
from backend.copilot.pending_messages import MAX_PENDING_MESSAGES, PendingMessage
from backend.copilot.response_model import StreamFinish
from backend.copilot.tool_image import ToolImage


@pytest.mark.parametrize("count", [MAX_PENDING_MESSAGES + 3, 2 * MAX_PENDING_MESSAGES])
@pytest.mark.parametrize("refill", [False, True])
async def test_final_baseline_turn_consumes_all_recovered_messages(
    monkeypatch: pytest.MonkeyPatch, baseline_io: None, count: int, refill: bool
) -> None:
    session = ChatSession.new("user-1", dry_run=False)
    session.title = "Existing conversation"
    session.messages = [
        ChatMessage(role="user", content="Earlier task"),
        ChatMessage(role="assistant", content="Earlier reply"),
        ChatMessage(role="user", content="Continue"),
    ]
    pending = [PendingMessage(content=f"Queued payload {i:02}") for i in range(count)]
    queue = deque(pending)
    late: list[PendingMessage] = []
    pops = 0

    async def drain(
        session_id: str, *, limit: int = MAX_PENDING_MESSAGES
    ) -> list[PendingMessage]:
        nonlocal pops
        pops += 1
        assert pops <= 2, "New producers must not extend the initial drain"
        batch = [queue.popleft() for _ in range(min(len(queue), limit))]
        if refill:
            arriving = [
                PendingMessage(content=f"Late payload {pops}:{i}")
                for i in range(MAX_PENDING_MESSAGES - len(queue))
            ]
            late.extend(arriving)
            queue.extend(arriving)
        return batch

    monkeypatch.setattr(
        pending_message_helpers, "peek_pending_count", AsyncMock(return_value=count)
    )
    monkeypatch.setattr(
        pending_message_helpers, "drain_pending_messages", AsyncMock(side_effect=drain)
    )
    mid_turn_drain = AsyncMock(return_value=[])
    monkeypatch.setattr(service, "drain_pending_messages", mid_turn_drain)
    persist = AsyncMock(return_value=True)
    monkeypatch.setattr(service, "persist_pending_as_user_rows", persist)
    provider = AsyncMock(return_value=_final_stream())
    monkeypatch.setattr(service, "call_provider_stream", provider)

    async def collect_events():
        return [
            event
            async for event in service.stream_chat_completion_baseline(
                session.session_id,
                user_id="user-1",
                session=session,
                is_user_message=False,
            )
        ]

    events = await asyncio.wait_for(collect_events(), timeout=10)

    assert isinstance(events[-1], StreamFinish)
    assert list(queue) == late
    mid_turn_drain.assert_not_awaited()
    persist.assert_awaited_once()
    assert persist.await_args is not None
    assert persist.await_args.args[2] == pending
    provider.assert_awaited_once()
    assert provider.await_args is not None
    messages = provider.await_args.kwargs["messages"]
    for message in pending:
        assert sum(message.content in str(row["content"]) for row in messages) == 1


@pytest.mark.parametrize("with_image", [False, True])
async def test_recovered_message_already_in_history_reaches_model_once(
    monkeypatch: pytest.MonkeyPatch, baseline_io: None, with_image: bool
) -> None:
    session = ChatSession.new("user-1", dry_run=False)
    session.title = "Existing conversation"
    pending = PendingMessage(
        content="Include these recovered weekly totals",
        model_image=(
            ToolImage(mime_type="image/png", data_base64="cGl4ZWxz")
            if with_image
            else None
        ),
    )
    session.messages = [
        ChatMessage(role="user", content="Earlier task", sequence=0),
        ChatMessage(id=pending.id, role="user", content=pending.content, sequence=1),
        ChatMessage(role="user", content="Continue", sequence=2),
    ]
    monkeypatch.setattr(
        pending_message_helpers, "peek_pending_count", AsyncMock(return_value=1)
    )
    monkeypatch.setattr(
        pending_message_helpers,
        "drain_pending_messages",
        AsyncMock(return_value=[pending]),
    )
    monkeypatch.setattr(service, "drain_pending_messages", AsyncMock(return_value=[]))
    monkeypatch.setattr(
        service, "persist_pending_as_user_rows", AsyncMock(return_value=True)
    )
    provider = AsyncMock(return_value=_final_stream())
    monkeypatch.setattr(service, "call_provider_stream", provider)
    events = [
        event
        async for event in service.stream_chat_completion_baseline(
            session.session_id,
            user_id="user-1",
            session=session,
            is_user_message=False,
        )
    ]
    assert isinstance(events[-1], StreamFinish)
    assert provider.await_args is not None
    messages = provider.await_args.kwargs["messages"]
    assert sum(pending.content in str(row["content"]) for row in messages) == 1
    assert str(messages).count("data:image/png;base64,cGl4ZWxz") == int(with_image)


@pytest.fixture
def baseline_io(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(
        service,
        "config",
        service.config.model_copy(
            update={"use_e2b_sandbox": False, "use_local": False}
        ),
    )
    for name, value in {
        "resolve_model_route": ResolvedModel(
            model="anthropic/claude-sonnet-4-6", source="env"
        ),
        "_build_system_prompt": ("System prompt", None),
        "persist_and_record_usage": None,
        "download_transcript": None,
        "_upload_final_transcript": None,
    }.items():
        monkeypatch.setattr(service, name, AsyncMock(return_value=value))
    held_statuses = MagicMock()
    held_statuses.__aiter__.return_value = []
    monkeypatch.setattr(
        service, "resolve_answered", MagicMock(return_value=held_statuses)
    )
    monkeypatch.setattr(service, "_get_main_client", MagicMock())
    monkeypatch.setattr(
        service,
        "upsert_chat_session",
        AsyncMock(side_effect=lambda session, **_: session),
    )
    try:
        yield
    finally:
        set_execution_context(None, None)


def _final_stream() -> MagicMock:
    stream = MagicMock()
    stream.__aiter__.return_value = [
        ChatCompletionChunk.model_validate(
            {
                "id": "final",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "anthropic/claude-sonnet-4-6",
                "choices": [
                    {"index": 0, "finish_reason": "stop", "delta": {"content": "Done"}}
                ],
            }
        )
    ]
    stream.close = AsyncMock()
    return stream
