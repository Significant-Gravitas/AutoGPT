"""The due list stops at the sweep deadline and names the last judged row."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import prisma.models

from backend.api.features.experts import idle_instructions as idle
from backend.api.features.experts.idle_instructions_test import NOW, _row, _table


async def test_a_due_list_stops_at_the_deadline_after_the_last_judged_row():
    expert = SimpleNamespace(
        ownerUserId="user-1",
        createdAt=NOW - timedelta(days=5),
        organizationId="org-1",
        teamId=None,
    )
    rows = _table(
        find_many=AsyncMock(
            return_value=[
                _row(id="idle-1", Expert=expert),
                _row(id="idle-2", Expert=expert),
            ]
        )
    )
    clock = {"now": 0.0}

    async def activity(*_args, **_kwargs):
        clock["now"] = 10.0
        return NOW, True

    with (
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
        patch.object(idle, "expert_activity", activity),
        patch.object(idle, "monotonic", side_effect=lambda: clock["now"]),
    ):
        page = await idle.list_due_idle_instructions(NOW, budget_seconds=5.0)

    assert page.due == []
    assert page.next_after_id == "idle-1"
