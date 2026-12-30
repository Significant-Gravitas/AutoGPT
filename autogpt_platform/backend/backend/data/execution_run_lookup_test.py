"""``get_schedules_run_since`` on what the query engine hands back, without a
database. The query itself, on PostgreSQL, is in
``executor/schedule_skips_db_test.py``."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.models import AgentGraphExecution

from backend.data.execution import get_schedules_run_since

_SINCE = datetime(2026, 11, 29, 10, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "latest",
    ["2026-11-29T10:00:01", "2026-11-29T10:00:01+00:00"],
    ids=["no offset", "a UTC offset"],
)
@pytest.mark.asyncio
async def test_a_grouped_time_without_an_offset_is_read_as_utc(latest: str):
    """The engine sends grouped times as text. One with no offset is UTC, as
    the column is, so it compares with the aware times asked about rather
    than raising."""
    actions = MagicMock(
        group_by=AsyncMock(
            return_value=[{"scheduleId": "s1", "_max": {"createdAt": latest}}]
        )
    )
    with patch.object(AgentGraphExecution, "prisma", return_value=actions):
        ran = await get_schedules_run_since(
            "u1", [("s1", _SINCE), ("s1", _SINCE + timedelta(seconds=2))]
        )

    assert ran == [True, False]
    actions.group_by.assert_awaited_once()
