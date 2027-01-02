"""The due list stops at the sweep deadline and names the last judged row."""

import asyncio
from unittest.mock import AsyncMock, patch

import prisma.models

from backend.api.features.experts import idle_instructions as idle
from backend.api.features.experts.idle_instructions_test import (
    NOW,
    _expert,
    _row,
    _table,
)


async def test_a_due_list_stops_at_the_deadline_after_the_last_judged_row():
    expert = _expert()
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
        patch.object(idle, "_JUDGE_BATCH", 1),
    ):
        page = await idle.list_due_idle_instructions(NOW, budget_seconds=5.0)

    assert page.due == []
    assert page.next_after_id == "idle-1"


async def test_due_rows_are_judged_a_batch_at_a_time():
    expert = _expert()
    rows = _table(
        find_many=AsyncMock(
            return_value=[_row(id=f"idle-{n}", Expert=expert) for n in range(7)]
        )
    )
    running = 0
    most = 0

    async def activity(*_args, **_kwargs):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0)
        running -= 1
        return NOW, True

    with (
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
        patch.object(idle, "expert_activity", activity),
    ):
        await idle.list_due_idle_instructions(NOW)

    assert most == idle._JUDGE_BATCH
