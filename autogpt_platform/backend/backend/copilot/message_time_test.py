"""Memory dates what a person said by when they wrote it, in either engine, and
not by when the reply to it ended."""

import asyncio
import contextlib
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.baseline import service as baseline
from backend.copilot.baseline.service_cancellation_test import baseline_io
from backend.copilot.graphiti import context_refresh, ingest
from backend.copilot.graphiti.scope import MemoryScope
from backend.copilot.message_time import when_written
from backend.copilot.model import ChatMessage, ChatSession, ChatSessionMetadata
from backend.copilot.pending_messages import PendingMessage
from backend.copilot.sdk import retry_scenarios_test as scenarios
from backend.copilot.sdk import service as sdk
from backend.copilot.sdk.conftest import build_test_transcript

__all__ = ["baseline_io"]

_SDK = "backend.copilot.sdk.service"
_turns = scenarios.TestStreamChatCompletionRetryIntegration()
MESSAGE = "My passport runs out in two weeks."
# Long enough before the test that no reply's own time could pass for them.
SENT = datetime(2026, 3, 2, 9, 0, tzinfo=timezone.utc)
FOLLOW_UP_SENT = SENT + timedelta(minutes=20)


def _pending(at: datetime | None) -> PendingMessage:
    return PendingMessage(content="And hers too.", enqueued_at=_unix(at))


def _unix(at: datetime | None) -> float:
    return at.timestamp() if at else 0.0


@pytest.mark.parametrize(
    "arrived, queued, expected",
    [
        (SENT, None, SENT),
        # The time the message a carried-on turn began with came in says
        # nothing about the ones queued since.
        (SENT, [FOLLOW_UP_SENT], FOLLOW_UP_SENT),
        (None, [SENT, FOLLOW_UP_SENT], FOLLOW_UP_SENT),
        (None, [FOLLOW_UP_SENT, SENT], FOLLOW_UP_SENT),
    ],
)
def test_the_time_is_the_last_one_a_message_came_in_at(
    arrived: datetime | None, queued: list[datetime] | None, expected: datetime
) -> None:
    pending = [_pending(at) for at in queued] if queued else None

    assert when_written(_unix(arrived), pending) == expected


@pytest.mark.parametrize("queued", [None, [], [_pending(None)]])
def test_a_turn_told_no_time_takes_the_moment_it_is_asked(
    queued: list[PendingMessage] | None,
) -> None:
    before = datetime.now(timezone.utc)
    written = when_written(0.0, queued)

    assert before - timedelta(seconds=1) <= written
    assert written <= datetime.now(timezone.utc) + timedelta(seconds=1)


@pytest.fixture
def remembered(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """What reaches the memory graph's queue, from the real hand-over on. Nothing
    is recalled for these turns, which would ask the graph and a model service."""
    episodes: list[dict[str, Any]] = []
    monkeypatch.setattr(
        context_refresh, "refresh_warm_context", AsyncMock(return_value=None)
    )

    async def enqueue(_scope: MemoryScope, payload: dict[str, Any]) -> bool:
        episodes.append(payload)
        return True

    monkeypatch.setattr(ingest, "_enqueue_payload", enqueue)
    monkeypatch.setattr(ingest, "resolve_user_name", AsyncMock(return_value="Ana"))
    monkeypatch.setattr(
        ingest,
        "resolve_memory_scope",
        AsyncMock(return_value=MemoryScope.for_user("user-1")),
    )
    yield episodes


def _session() -> ChatSession:
    now = datetime.now(timezone.utc)
    return ChatSession(
        session_id="sess-time",
        user_id="user-1",
        usage=[],
        started_at=now,
        updated_at=now,
        title="Chat",
        messages=[
            ChatMessage(role="user", content="hi"),
            ChatMessage(role="assistant", content="Hello."),
            ChatMessage(role="user", content=MESSAGE),
        ],
        metadata=ChatSessionMetadata(origin="interactive"),
    )


async def _baseline_turn(
    monkeypatch: pytest.MonkeyPatch,
    *,
    arrived_at: float,
    waiting: PendingMessage | None = None,
    folds: bool = True,
) -> datetime:
    """Run a turn whose start finds ``waiting`` queued, and puts it back unless
    it ``folds``; returns when it called the model."""
    stream = MagicMock()
    stream.__aiter__.return_value = []
    stream.close = AsyncMock()
    called_at: list[datetime] = []

    async def call(*_: object, **__: object) -> MagicMock:
        called_at.append(datetime.now(timezone.utc))
        return stream

    monkeypatch.setattr(baseline, "call_provider_stream", call)
    for name, value in {
        "download_transcript": None,
        "clear_pending_question": None,
        "build_skills_update_notice": "",
        "capture_chat_turn": None,
    }.items():
        monkeypatch.setattr(baseline, name, AsyncMock(return_value=value))
    drains = iter([[waiting] if waiting else []])
    monkeypatch.setattr(
        baseline,
        "drain_pending_safe",
        AsyncMock(side_effect=lambda *_, **__: next(drains, [])),
    )
    monkeypatch.setattr(
        baseline, "persist_pending_as_user_rows", AsyncMock(return_value=folds)
    )
    # ``baseline_io`` stubs the hand-over these tests are about.
    monkeypatch.setattr(
        baseline, "enqueue_conversation_turn", ingest.enqueue_conversation_turn
    )
    session = _session()
    async with asyncio.timeout(30):
        async for _ in baseline.stream_chat_completion_baseline(
            session.session_id,
            message=MESSAGE,
            user_id=session.user_id,
            session=session,
            request_arrival_at=arrived_at,
        ):
            pass
        await asyncio.gather(*baseline._background_tasks)
    return called_at[0]


async def _sdk_turn(
    *, arrived_at: float, sent_meanwhile: PendingMessage | None = None
) -> datetime:
    """Run a turn, and the one it carries on into when its end finds
    ``sent_meanwhile`` queued; returns when it first called the model."""
    session = _session()
    called_at: list[datetime] = []

    def client(*_: object, **__: object) -> MagicMock:
        called_at.append(datetime.now(timezone.utc))
        return _turns._make_client_mock(result_message=_turns._make_result_message())

    drains = iter([[], [sent_meanwhile] if sent_meanwhile else []])
    patches = scenarios._make_sdk_patches(
        session,
        original_transcript=build_test_transcript(
            [("user", "hi"), ("assistant", "Hello.")]
        ),
        compacted_transcript=None,
        client_side_effect=client,
    )
    with contextlib.ExitStack() as stack:
        for target, kwargs in patches:
            # The shared set-up stubs the hand-over these tests are about.
            if target != f"{_SDK}._enqueue_graphiti_turn":
                stack.enter_context(patch(target, **kwargs))
        for name, value in {
            "_update_title_async": "",
            "clear_pending_question": "",
            "active_mode": "",
            "build_session_context": "",
            "build_turn_budget_block": "",
            "build_matched_skills_notice": "",
            "persist_and_record_usage": "",
            "build_builder_system_prompt_suffix": "",
            "capture_chat_turn": None,
            "persist_pending_as_user_rows": True,
        }.items():
            stack.enter_context(
                patch(f"{_SDK}.{name}", new=AsyncMock(return_value=value))
            )
        stack.enter_context(
            patch(
                f"{_SDK}.drain_pending_safe",
                new=AsyncMock(side_effect=lambda *_, **__: next(drains, [])),
            )
        )
        async with asyncio.timeout(30):
            async for _ in sdk.stream_chat_completion_sdk(
                session_id=session.session_id,
                message=MESSAGE,
                user_id=session.user_id,
                session=session,
                request_arrival_at=arrived_at,
            ):
                pass
            await asyncio.gather(*sdk._background_tasks)
    return called_at[0]


def _dates(episodes: list[dict[str, Any]]) -> list[tuple[str, datetime]]:
    return [(e["episode_body"], e["reference_time"]) for e in episodes]


@pytest.mark.asyncio
async def test_the_baseline_engine_remembers_when_a_message_came_in(
    monkeypatch: pytest.MonkeyPatch,
    baseline_io: list[ChatSession],
    remembered: list[dict[str, Any]],
) -> None:
    await _baseline_turn(monkeypatch, arrived_at=SENT.timestamp())

    assert _dates(remembered) == [(f"Ana: {MESSAGE}", SENT)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "waiting_since, dated",
    [(FOLLOW_UP_SENT, FOLLOW_UP_SENT), (SENT - timedelta(minutes=5), SENT)],
    ids=["sent after it", "sent before it"],
)
async def test_messages_folded_into_one_are_dated_by_the_last(
    monkeypatch: pytest.MonkeyPatch,
    baseline_io: list[ChatSession],
    remembered: list[dict[str, Any]],
    waiting_since: datetime,
    dated: datetime,
) -> None:
    await _baseline_turn(
        monkeypatch, arrived_at=SENT.timestamp(), waiting=_pending(waiting_since)
    )

    [(words, date)] = _dates(remembered)
    assert MESSAGE in words and "And hers too." in words
    assert date == dated


@pytest.mark.asyncio
async def test_a_message_left_for_the_next_turn_does_not_date_this_one(
    monkeypatch: pytest.MonkeyPatch,
    baseline_io: list[ChatSession],
    remembered: list[dict[str, Any]],
) -> None:
    await _baseline_turn(
        monkeypatch,
        arrived_at=SENT.timestamp(),
        waiting=_pending(FOLLOW_UP_SENT),
        folds=False,
    )

    assert _dates(remembered) == [(f"Ana: {MESSAGE}", SENT)]


@pytest.mark.asyncio
async def test_the_sdk_engine_remembers_when_a_message_came_in(
    remembered: list[dict[str, Any]],
) -> None:
    await _sdk_turn(arrived_at=SENT.timestamp())

    assert _dates(remembered) == [(f"Ana: {MESSAGE}", SENT)]


@pytest.mark.asyncio
async def test_a_message_sent_during_a_reply_keeps_its_own_time(
    remembered: list[dict[str, Any]],
) -> None:
    await _sdk_turn(
        arrived_at=SENT.timestamp(), sent_meanwhile=_pending(FOLLOW_UP_SENT)
    )

    assert sorted(_dates(remembered), key=lambda episode: episode[1]) == [
        (f"Ana: {MESSAGE}", SENT),
        ("Ana: And hers too.", FOLLOW_UP_SENT),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["baseline", "sdk"])
async def test_a_turn_told_no_time_is_dated_by_its_start(
    monkeypatch: pytest.MonkeyPatch,
    baseline_io: list[ChatSession],
    remembered: list[dict[str, Any]],
    engine: str,
) -> None:
    """A message from a chat platform: its turn starts as it comes in."""
    before = datetime.now(timezone.utc)
    called_at = (
        await _baseline_turn(monkeypatch, arrived_at=0.0)
        if engine == "baseline"
        else await _sdk_turn(arrived_at=0.0)
    )

    [(_, dated)] = _dates(remembered)
    assert before - timedelta(seconds=1) <= dated <= called_at
