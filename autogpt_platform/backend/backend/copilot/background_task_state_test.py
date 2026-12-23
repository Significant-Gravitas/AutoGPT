"""Card status stays tied to the background task the card launched."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest

from backend.copilot.background_task_db import _TaskState, get_session_background_state


def _row(*, task_id: str, outcome: str | None) -> _TaskState:
    return _TaskState(
        id=task_id,
        outcome=outcome,
        child_session_id="child-1",
        parent_session_id="parent-1",
        followup_state="finished",
        created_at=datetime.now(UTC),
    )


@pytest.mark.asyncio
async def test_card_status_reads_the_named_task_not_the_latest():
    latest = _row(task_id="task-b", outcome="completed")
    earlier = _row(task_id="task-a", outcome="cancelled")
    with patch(
        "backend.copilot.background_task_db.db.query_raw_with_schema",
        AsyncMock(return_value=[latest, earlier]),
    ):
        named = await get_session_background_state("child-1", "alice", "task-a")
        session = await get_session_background_state("child-1", "alice")
    assert named.outcome == "cancelled"
    assert session.outcome == "completed"
