import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.graphiti.context_marker import (
    INJECTED_MEMORY_NONCE,
    mark_injected_memory_block,
)
from backend.copilot.graphiti.recall_fake_redis import FakeRedis

from .session_hints import without_stale_send_hints

_NOTE_REDIS = "backend.copilot.graphiti.forget_marker.get_redis_async"
_USER = "user-1"
# Stamped by another pod: a restore can run anywhere after the send.
_BLOCK = mark_injected_memory_block(
    "<temporal_context>a fact</temporal_context>"
).replace(INJECTED_MEMORY_NONCE, "0123456789abcdef" * 2)
_HINT = (
    "\n\n<matched_skills>\nPossible procedures for this request, selected "
    "from your current skills.\n- skill:x: y\n</matched_skills>"
)
_SENT = f"the question{_HINT}\n\n{_BLOCK}"
_MIN = timedelta(minutes=1)


@pytest.fixture(autouse=True)
def note_redis():
    redis = FakeRedis()
    with patch(_NOTE_REDIS, new=AsyncMock(return_value=redis)):
        yield redis


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent_ago", "last_ago", "forgot_ago", "keep_cached", "kept"),
    [
        (_MIN, _MIN, None, True, True),
        (60 * _MIN, _MIN, None, True, True),
        (6 * _MIN, 6 * _MIN, None, True, False),
        (None, None, None, True, False),
        (60 * _MIN, _MIN, 20 * _MIN, True, False),
        (2 * _MIN, _MIN, 5 * _MIN, True, False),
        (2 * _MIN, _MIN, 30 * _MIN, True, True),
        (25 * 60 * _MIN, _MIN, None, True, False),
        (_MIN, _MIN, None, False, False),
    ],
    ids=[
        "cached",
        "session-older-than-the-cache",
        "cache-cold",
        "no-timestamp",
        "forgot-after-it-was-sent",
        "sent-while-a-forget-ran",
        "sent-well-after-a-forget",
        "older-than-a-day",
        "baseline-engine",
    ],
)
async def test_a_restore_keeps_a_query_s_hints_only_while_they_are_cached(
    note_redis, sent_ago, last_ago, forgot_ago, keep_cached, kept
) -> None:
    """A query keeps its memory block and skill hint while the provider
    caches the previous request (SECRT-4108), and only if it was sent well
    after the user's last forget and within the last day; otherwise the
    restore drops both."""
    now = datetime.now(UTC)
    if forgot_ago is not None:
        note_redis.values[f"copilot:memory-forgot:{_USER}"] = (
            now - forgot_ago
        ).isoformat()
    content = _session(sent_ago, last_ago)

    result = await without_stale_send_hints(content, _USER, keep_cached=keep_cached)

    if kept:
        assert result == content
    else:
        assert _query_text(result) == "the question"


@pytest.mark.asyncio
async def test_a_note_that_cannot_be_read_keeps_no_hint() -> None:
    down = AsyncMock(side_effect=ConnectionError("redis down"))

    with patch(_NOTE_REDIS, new=down):
        result = await without_stale_send_hints(
            _session(_MIN, _MIN), _USER, keep_cached=True
        )

    assert _query_text(result) == "the question"


@pytest.mark.asyncio
async def test_a_byte_that_is_not_utf8_survives_the_drop() -> None:
    corrupt = b'{"type": "progress", "data": "\xff"}\n'
    content = _session(None, None) + corrupt

    result = await without_stale_send_hints(content, _USER, keep_cached=True)

    assert _query_text(result) == "the question"
    assert result.endswith(corrupt)


def _session(sent_ago: timedelta | None, last_ago: timedelta | None) -> bytes:
    """A CLI session file: the query as sent, then the answer, each stamped
    with when the CLI wrote it (``None``: no stamp)."""
    now = datetime.now(UTC)
    query: dict = {
        "type": "user",
        "message": {"role": "user", "content": [{"type": "text", "text": _SENT}]},
    }
    answer: dict = {
        "type": "assistant",
        "message": {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
    }
    if sent_ago is not None:
        query["timestamp"] = (now - sent_ago).isoformat()
    if last_ago is not None:
        answer["timestamp"] = (now - last_ago).isoformat()
    return f"{json.dumps(query)}\n{json.dumps(answer)}\n".encode()


def _query_text(content: bytes) -> str:
    return json.loads(content.splitlines()[0])["message"]["content"][0]["text"]
