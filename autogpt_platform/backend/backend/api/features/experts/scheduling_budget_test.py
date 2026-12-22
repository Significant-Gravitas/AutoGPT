from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import prisma.models
import pytest
from prisma.enums import ResourceVisibility

from backend.api.features.experts import scheduling, scheduling_budget
from backend.util.exceptions import ExpertRunPausedError


def _budget_row(**overrides):
    values = {
        "id": "expert-1",
        "name": "Maria",
        "organizationId": "org-1",
        "teamId": None,
        "isArchived": False,
        "schedulesPausedAt": None,
        "weeklyBudget": None,
        "dailyBudget": None,
        "fiveHourBudget": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _gate_mocks(mocker, row, spends: dict[str, int]):
    expert_client = mocker.MagicMock()
    expert_client.find_first = AsyncMock(return_value=row)
    mocker.patch.object(prisma.models.Expert, "prisma", return_value=expert_client)

    async def read(_expert_id: str, window: str, _now: datetime | None = None) -> int:
        return spends.get(window, 0)

    mocker.patch.object(scheduling_budget, "get_spend", side_effect=read)
    mocker.patch.object(
        scheduling_budget,
        "get_weekly_spend",
        new=AsyncMock(return_value=spends.get("week", 0)),
    )
    mocker.patch.object(
        scheduling_budget, "get_reset_count", new=AsyncMock(return_value=0)
    )
    pause = mocker.patch.object(
        scheduling_budget, "pause_expert_schedules", new=AsyncMock(return_value=True)
    )
    post = mocker.patch.object(
        scheduling_budget.chat_db, "append_expert_run_message", new=AsyncMock()
    )
    return pause, post


def _utc(hour: int, minute: int, second: int = 0) -> datetime:
    """A time on Wednesday 2026-09-09. Its 5-hour windows run from 15:00 to
    20:00 and from 20:00 to 01:00 UTC."""
    return datetime(2026, 9, 9, hour, minute, second, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_budget_gate_fails_closed_for_non_private_expert(mocker) -> None:
    expert_client = mocker.MagicMock()
    expert_client.find_first = AsyncMock(return_value=None)
    spend = mocker.patch.object(scheduling_budget, "get_weekly_spend", new=AsyncMock())
    mocker.patch.object(prisma.models.Expert, "prisma", return_value=expert_client)

    with pytest.raises(ExpertRunPausedError, match="unavailable"):
        await scheduling.enforce_expert_run_budget("owner", "shared-expert")

    where = expert_client.find_first.call_args.kwargs["where"]
    assert where["ownerUserId"] == "owner"
    assert where["visibility"] == ResourceVisibility.PRIVATE
    spend.assert_not_awaited()


def test_short_budgets_are_none_unless_a_positive_cap_is_set() -> None:
    assert scheduling.effective_daily_budget(_budget_row()) is None
    assert scheduling.effective_daily_budget(_budget_row(dailyBudget=0)) is None
    assert scheduling.effective_daily_budget(_budget_row(dailyBudget=300)) == 300
    assert scheduling.effective_five_hour_budget(_budget_row()) is None
    assert scheduling.effective_five_hour_budget(_budget_row(fiveHourBudget=120)) == 120


@pytest.mark.asyncio
async def test_five_hour_limit_blocks_the_run_without_pausing_schedules(
    mocker,
) -> None:
    pause, post = _gate_mocks(
        mocker, _budget_row(fiveHourBudget=100), {"fivehour": 100, "week": 10}
    )

    with pytest.raises(ExpertRunPausedError, match="5-hour"):
        await scheduling.enforce_expert_run_budget("owner", "expert-1")

    pause.assert_not_awaited()
    post.assert_awaited_once()
    assert "resets at" in post.await_args.kwargs["content"]


@pytest.mark.asyncio
async def test_daily_limit_blocks_the_run_without_pausing_schedules(mocker) -> None:
    pause, post = _gate_mocks(
        mocker, _budget_row(dailyBudget=200), {"day": 250, "fivehour": 10}
    )

    with pytest.raises(ExpertRunPausedError, match="daily") as refused:
        await scheduling.enforce_expert_run_budget("owner", "expert-1")

    pause.assert_not_awaited()
    post.assert_awaited_once()
    assert refused.value.resets_at is not None


@pytest.mark.asyncio
async def test_runs_pass_while_under_every_limit(mocker) -> None:
    pause, post = _gate_mocks(
        mocker,
        _budget_row(dailyBudget=200, fiveHourBudget=100, weeklyBudget=1_000),
        {"day": 199, "fivehour": 99, "week": 10},
    )

    await scheduling.enforce_expert_run_budget("owner", "expert-1")

    pause.assert_not_awaited()
    post.assert_not_awaited()


@pytest.mark.asyncio
async def test_limits_left_unset_are_never_read(mocker) -> None:
    _gate_mocks(mocker, _budget_row(weeklyBudget=1_000), {})

    await scheduling.enforce_expert_run_budget("owner", "expert-1")

    scheduling_budget.get_spend.assert_not_called()


@pytest.mark.asyncio
async def test_each_five_hour_window_posts_one_limit_message(mocker) -> None:
    """Blocked runs in one 5-hour window post one message, under one id, so
    the thread shows it once, and the next window gets its own. A spend read
    that starts before a window ends and returns after counts as that
    window's: the message gives its reset time and is the same message."""
    clock = SimpleNamespace(now=_utc(15, 30), read_ends=None)
    mocker.patch.object(scheduling_budget, "spend_now", side_effect=lambda: clock.now)
    _pause, post = _gate_mocks(mocker, _budget_row(fiveHourBudget=100), {})

    async def read(_expert_id: str, window: str, _now: datetime | None = None) -> int:
        if clock.read_ends is not None:
            clock.now = clock.read_ends
        return 100 if window == "fivehour" else 0

    mocker.patch.object(scheduling_budget, "get_spend", side_effect=read)

    async def message_of_a_blocked_run(
        starts: datetime, read_ends: datetime | None = None
    ) -> dict:
        clock.now, clock.read_ends = starts, read_ends
        with pytest.raises(ExpertRunPausedError, match="5-hour"):
            await scheduling.enforce_expert_run_budget("owner", "expert-1")
        return post.await_args.kwargs

    early = await message_of_a_blocked_run(_utc(15, 30))
    late = await message_of_a_blocked_run(_utc(19, 59, 59), read_ends=_utc(20, 0, 1))
    next_window = await message_of_a_blocked_run(_utc(20, 30))

    assert "resets at 20:00 UTC" in early["content"]
    assert late["message_id"] == early["message_id"]
    assert "resets at 20:00 UTC" in late["content"]
    assert next_window["message_id"] != early["message_id"]
    assert "resets at 01:00 UTC" in next_window["content"]


@pytest.mark.asyncio
async def test_a_weekly_breach_pauses_while_a_short_limit_is_spent(mocker) -> None:
    """The daily limit lifts on its own at midnight, but a weekly breach
    pauses the schedules until the owner resumes them. With both spent, the
    run is refused for the weekly budget and the schedules pause, as they did
    before there were short limits."""
    pause, _post = _gate_mocks(
        mocker,
        _budget_row(dailyBudget=100, weeklyBudget=100),
        {"day": 100, "week": 150},
    )

    with pytest.raises(ExpertRunPausedError, match="weekly"):
        await scheduling.enforce_expert_run_budget("owner", "expert-1")

    pause.assert_awaited_once()


@pytest.mark.asyncio
async def test_chat_turn_is_refused_once_the_weekly_budget_is_spent(mocker) -> None:
    pause, post = _gate_mocks(mocker, _budget_row(weeklyBudget=1_000), {"week": 1_880})

    with pytest.raises(ExpertRunPausedError, match="new chat turns are refused"):
        await scheduling.enforce_expert_chat_budget("owner", "expert-1")

    pause.assert_awaited_once()
    post.assert_awaited_once()
    assert "reset the weekly budget" in str(post.await_args)
    assert "does not clear a daily or 5-hour limit" in str(post.await_args)


@pytest.mark.asyncio
async def test_chat_turn_is_refused_while_a_short_limit_is_spent(mocker) -> None:
    pause, _post = _gate_mocks(
        mocker,
        _budget_row(dailyBudget=200, weeklyBudget=1_000),
        {"day": 250, "week": 10},
    )

    with pytest.raises(ExpertRunPausedError, match="new chat turns and runs"):
        await scheduling.enforce_expert_chat_budget("owner", "expert-1")

    pause.assert_not_awaited()


@pytest.mark.asyncio
async def test_chat_turn_passes_while_under_every_limit(mocker) -> None:
    pause, post = _gate_mocks(
        mocker,
        _budget_row(dailyBudget=200, fiveHourBudget=100, weeklyBudget=1_000),
        {"day": 199, "fivehour": 99, "week": 10},
    )

    await scheduling.enforce_expert_chat_budget("owner", "expert-1")

    pause.assert_not_awaited()
    post.assert_not_awaited()


@pytest.mark.asyncio
async def test_paused_schedules_do_not_stop_a_chat_turn(mocker) -> None:
    """Pausing the schedules stops runs, not a conversation with the expert."""
    _gate_mocks(
        mocker,
        _budget_row(
            schedulesPausedAt=datetime(2026, 9, 1, tzinfo=timezone.utc),
            weeklyBudget=1_000,
        ),
        {"week": 10},
    )

    await scheduling.enforce_expert_chat_budget("owner", "expert-1")


@pytest.mark.asyncio
async def test_chat_gate_leaves_a_missing_expert_to_the_route(mocker) -> None:
    _gate_mocks(mocker, None, {})

    await scheduling.enforce_expert_chat_budget("owner", "gone")


@pytest.mark.asyncio
async def test_weekly_cap_still_pauses_when_short_limits_are_fine(mocker) -> None:
    pause, _post = _gate_mocks(
        mocker,
        _budget_row(dailyBudget=10_000, weeklyBudget=100),
        {"day": 5, "week": 150},
    )

    with pytest.raises(ExpertRunPausedError, match="weekly"):
        await scheduling.enforce_expert_run_budget("owner", "expert-1")

    pause.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_thread_post_does_not_change_the_decision(mocker) -> None:
    _pause, post = _gate_mocks(mocker, _budget_row(dailyBudget=100), {"day": 100})
    post.side_effect = RuntimeError("db down")

    with pytest.raises(ExpertRunPausedError, match="daily"):
        await scheduling.enforce_expert_run_budget("owner", "expert-1")
