import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.graphiti.context_marker import (
    INJECTED_MEMORY_NONCE,
    mark_injected_memory_block,
)
from backend.copilot.graphiti.recall_fake_redis import FakeRedis, with_forget_record

from .session_hints import (
    SessionHintsError,
    without_send_hints_in_line,
    without_stale_send_hints,
)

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
_DAYS = 3 * 24 * 60 * _MIN


@pytest.fixture(autouse=True)
def note_redis():
    redis = FakeRedis()
    with patch(_NOTE_REDIS, new=AsyncMock(return_value=redis)):
        yield redis


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sent_ago", "last_ago", "record", "keep_cached", "kept"),
    [
        (_MIN, _MIN, {}, True, True),
        (60 * _MIN, _MIN, {}, True, True),
        (6 * _MIN, 6 * _MIN, {}, True, False),
        (None, None, {}, True, False),
        (60 * _MIN, _MIN, {"ended": 20 * _MIN}, True, False),
        (2 * _MIN, _MIN, {"ended": 5 * _MIN}, True, False),
        (2 * _MIN, _MIN, {"ended": 30 * _MIN}, True, True),
        (2 * _MIN, _MIN, {"running": 30 * _MIN}, True, False),
        (2 * _MIN, _MIN, None, True, False),
        (2 * _MIN, _MIN, {"began": 5 * _MIN}, True, False),
        (25 * 60 * _MIN, _MIN, {}, True, False),
        (_MIN, _MIN, {}, False, False),
    ],
    ids=[
        "cached",
        "session-older-than-the-cache",
        "cache-cold",
        "no-timestamp",
        "forgot-after-it-was-sent",
        "sent-just-after-a-forget-ended",
        "sent-well-after-a-forget",
        "sent-while-a-forget-runs",
        "no-forget-record",
        "forget-record-just-begun",
        "older-than-a-day",
        "baseline-engine",
    ],
)
async def test_a_restore_keeps_a_query_s_hints_only_while_they_are_cached(
    note_redis, sent_ago, last_ago, record, keep_cached, kept
) -> None:
    """A query keeps its memory block and skill hint while the provider
    caches the previous request (SECRT-4108), and only if no forget runs, it
    was sent well after the last one ended and after the user's forget record
    began, and within the last day; otherwise the restore drops both."""
    now = datetime.now(UTC)
    if record is not None:
        with_forget_record(
            note_redis,
            _USER,
            began=now - record.get("began", _DAYS),
            ended=[now - record["ended"]] if "ended" in record else [],
            running=[now - record["running"]] if "running" in record else [],
        )
    content = _session(sent_ago, last_ago)

    result = await without_stale_send_hints(content, _USER, keep_cached=keep_cached)

    if kept:
        assert result == content
    else:
        assert _query_text(result) == "the question"


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["blocks", "string"])
async def test_a_query_holding_only_hints_it_may_not_keep_stops_the_restore(
    shape,
) -> None:
    """Taking the block out would empty the query, which ``--resume``
    rejects, so the restore declines the session rather than keep the block."""
    text = f"\n\n{_BLOCK}"
    content = text if shape == "string" else [{"type": "text", "text": text}]
    query = {"type": "user", "message": {"role": "user", "content": content}}

    with pytest.raises(SessionHintsError):
        await without_stale_send_hints(
            f"{json.dumps(query)}\n".encode(), _USER, keep_cached=True
        )


@pytest.mark.asyncio
async def test_a_line_holding_a_hint_that_is_not_json_stops_the_restore() -> None:
    content = _session(None, None) + f'{{"type": "user", "text": "{_BLOCK}\n'.encode()

    with pytest.raises(SessionHintsError):
        await without_stale_send_hints(content, _USER, keep_cached=True)


def test_a_retry_leaves_a_query_it_cannot_scrub_for_the_next_restore() -> None:
    query = {"type": "user", "message": {"role": "user", "content": _BLOCK}}
    line = json.dumps(query)

    assert without_send_hints_in_line(line) == line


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
