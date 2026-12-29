"""Which background record a poll of a reused child chat reads."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.background_child_lookup import (
    _RecordedRow,
    _task_for_poll,
    background_child_result,
)
from backend.copilot.background_task import BackgroundTask


def _task(
    *,
    task_id: str,
    outcome: str | None,
    result_sequence: int | None = None,
    child_turn_id: str = "turn-1",
) -> BackgroundTask:
    return BackgroundTask.model_construct(
        id=task_id,
        user_id="alice",
        parent_session_id="launch-chat",
        child_session_id="child-1",
        launch_turn_id="launch",
        child_turn_id=child_turn_id,
        context={},
        outcome=outcome,
        result_sequence=result_sequence,
    )


@pytest.mark.asyncio
async def test_poll_prefers_the_in_flight_record():
    inflight = _task(task_id="new", outcome=None, child_turn_id="turn-2")
    done = _task(task_id="old", outcome="completed", result_sequence=4)
    with patch(
        "backend.copilot.background_child_lookup.db.query_raw_with_schema",
        AsyncMock(return_value=[inflight, done]),
    ):
        chosen = await _task_for_poll("child-1", "alice")
    assert chosen is inflight


@pytest.mark.asyncio
async def test_poll_hides_a_completed_record_after_a_later_delegation():
    done = _task(task_id="old", outcome="completed", result_sequence=4)
    queries = AsyncMock(side_effect=[[done], [object()]])
    with patch(
        "backend.copilot.background_child_lookup.db.query_raw_with_schema",
        queries,
    ):
        chosen = await _task_for_poll("child-1", "alice")
    assert chosen is None
    later_sql = queries.await_args_list[1].args[0]
    assert "from_session_id" not in later_sql
    assert "delegate:%" in later_sql
    assert "handoff:%" in later_sql


@pytest.mark.asyncio
async def test_poll_keeps_a_completed_record_after_a_plain_later_message():
    done = _task(task_id="old", outcome="completed", result_sequence=4)
    queries = AsyncMock(side_effect=[[done], []])
    with patch(
        "backend.copilot.background_child_lookup.db.query_raw_with_schema",
        queries,
    ):
        chosen = await _task_for_poll("child-1", "alice")
    assert chosen is done
    later_sql = queries.await_args_list[1].args[0]
    assert "sequence>$2" in later_sql
    assert "from_session_id" not in later_sql
    assert "delegate:%" in later_sql


@pytest.mark.asyncio
async def test_poll_keeps_a_completed_record_when_no_later_turn_exists():
    done = _task(task_id="old", outcome="completed", result_sequence=4)
    queries = AsyncMock(side_effect=[[done], []])
    with patch(
        "backend.copilot.background_child_lookup.db.query_raw_with_schema",
        queries,
    ):
        chosen = await _task_for_poll("child-1", "alice")
    assert chosen is done


@pytest.mark.asyncio
async def test_task_specific_read_keeps_the_named_record():
    named = _task(task_id="old", outcome="completed", result_sequence=4)
    queries = AsyncMock(side_effect=[[named], []])
    with patch(
        "backend.copilot.background_child_lookup.db.query_raw_with_schema",
        queries,
    ):
        chosen = await background_child_result("child-1", "alice", "old")
    assert chosen is not None
    assert chosen.outcome == "completed"
    assert chosen.parent_session_id == "launch-chat"
    assert queries.await_args_list[0].args[1:4] == ("old", "alice", "child-1")


@pytest.mark.asyncio
async def test_in_flight_poll_reports_the_launching_parent():
    inflight = _task(task_id="new", outcome=None)
    with patch(
        "backend.copilot.background_child_lookup._task_for_poll",
        AsyncMock(return_value=inflight),
    ):
        recorded = await background_child_result("child-1", "alice")
    assert recorded is not None
    assert recorded.parent_session_id == "launch-chat"
    assert recorded.outcome is None


@pytest.mark.asyncio
async def test_the_record_carries_what_the_turns_calls_gave_back():
    """A held call's approval card is a tool row, which can come after the row
    that holds the answer; its late result is a user row naming the card."""
    done = _task(task_id="old", outcome="completed", result_sequence=4)
    rows = [
        _row(role="assistant", content="I need approval."),
        _row(role="tool", content="the card", tool_call_id="c"),
        _row(role="user", content="the result", metadata='{"held_call": {}}'),
    ]
    queries = AsyncMock(return_value=rows)
    with (
        patch(
            "backend.copilot.background_child_lookup._task_for_poll",
            AsyncMock(return_value=done),
        ),
        patch(
            "backend.copilot.background_child_lookup.db.query_raw_with_schema",
            queries,
        ),
    ):
        recorded = await background_child_result("child-1", "alice")

    assert recorded is not None
    assert recorded.response_text == "I need approval."
    assert [
        (row.role, row.content, row.tool_call_id, row.metadata)
        for row in recorded.turn_results
    ] == [
        ("tool", "the card", "c", None),
        ("user", "the result", None, {"held_call": {}}),
    ]
    assert "'tool','user'" in queries.await_args.args[0]


def _row(
    *,
    role: str,
    content: str,
    tool_call_id: str | None = None,
    metadata: str | None = None,
) -> _RecordedRow:
    return _RecordedRow(
        role=role,
        content=content,
        tool_call_id=tool_call_id,
        metadata=metadata,
        written_from=datetime.now(UTC),
    )
