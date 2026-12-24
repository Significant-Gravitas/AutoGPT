"""Optional daily and 5-hour spend limits: storage, roster reads, resets."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import prisma.models
import pytest

from backend.api.features.experts import experts_db, scheduling


def _row(expert_id: str = "expert-1", **overrides):
    values = {"id": expert_id, "dailyBudget": None, "fiveHourBudget": None}
    values.update(overrides)
    return SimpleNamespace(**values)


def _expert_client(mocker, *, updated: int = 1, found=True, paused_at=None):
    """The owner's expert, hired into an organization they still work in."""
    client = mocker.MagicMock()
    client.update_many = AsyncMock(return_value=updated)
    client.find_first = AsyncMock(
        return_value=(
            SimpleNamespace(
                id="expert-1",
                schedulesPausedAt=paused_at,
                organizationId="org-1",
                teamId="team-1",
            )
            if found
            else None
        )
    )
    mocker.patch.object(prisma.models.Expert, "prisma", return_value=client)
    mocker.patch.object(
        experts_db, "has_live_resource_access", AsyncMock(return_value=True)
    )
    return client


@pytest.mark.asyncio
async def test_update_budget_defaults_to_the_weekly_cap_only(mocker) -> None:
    client = _expert_client(mocker)
    mocker.patch.object(experts_db, "get_expert", new=AsyncMock(return_value="expert"))

    await experts_db.update_budget("owner", "expert-1", 500)

    assert client.update_many.await_args.kwargs["data"] == {"weeklyBudget": 500}


@pytest.mark.asyncio
async def test_update_budget_writes_only_the_named_fields(mocker) -> None:
    client = _expert_client(mocker)
    mocker.patch.object(experts_db, "get_expert", new=AsyncMock(return_value="expert"))

    await experts_db.update_budget(
        "owner",
        "expert-1",
        None,
        daily_budget=2_000,
        five_hour_budget=300,
        fields={"daily_budget", "five_hour_budget"},
    )

    # The weekly cap is untouched: it is not in `fields`.
    assert client.update_many.await_args.kwargs["data"] == {
        "dailyBudget": 2_000,
        "fiveHourBudget": 300,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("cleared", [None, 0])
async def test_update_budget_stores_no_limit_as_null(mocker, cleared) -> None:
    client = _expert_client(mocker)
    mocker.patch.object(experts_db, "get_expert", new=AsyncMock(return_value="expert"))

    await experts_db.update_budget(
        "owner", "expert-1", None, daily_budget=cleared, fields={"daily_budget"}
    )

    assert client.update_many.await_args.kwargs["data"] == {"dailyBudget": None}


@pytest.mark.asyncio
async def test_update_budget_with_nothing_to_change_writes_nothing(mocker) -> None:
    client = _expert_client(mocker)
    mocker.patch.object(experts_db, "get_expert", new=AsyncMock(return_value="expert"))

    result = await experts_db.update_budget("owner", "expert-1", None, fields=set())

    assert result == "expert"
    client.update_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_budget_unknown_expert_is_not_found(mocker) -> None:
    _expert_client(mocker, updated=0)

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.update_budget(
            "owner", "expert-1", None, daily_budget=5, fields={"daily_budget"}
        )


@pytest.mark.asyncio
async def test_short_spends_skip_redis_for_experts_without_limits(mocker) -> None:
    read = mocker.patch.object(experts_db, "get_spend", new=AsyncMock(return_value=7))

    now = datetime(2026, 9, 9, 15, 30, tzinfo=UTC)

    spends = await experts_db._short_window_spends(
        [_row("a"), _row("b", dailyBudget=100), _row("c", fiveHourBudget=50)], now
    )

    assert spends == {"b": (7, 7), "c": (7, 7)}
    assert read.await_count == 4
    # Every read uses the caller's clock, never a fresh one per window.
    assert all(call.args[2] == now for call in read.await_args_list)


@pytest.mark.asyncio
async def test_short_spends_degrade_a_failed_read_to_zero(mocker) -> None:
    mocker.patch.object(
        experts_db, "get_spend", new=AsyncMock(side_effect=RuntimeError("redis"))
    )

    spends = await experts_db._short_window_spends(
        [_row("a", dailyBudget=100)], datetime.now(UTC)
    )

    assert spends == {"a": (0, 0)}


@pytest.mark.asyncio
async def test_reset_budget_window_clears_the_counter_and_returns_the_expert(
    mocker,
) -> None:
    _expert_client(mocker)
    reset = mocker.patch.object(
        experts_db, "reset_window_spend", new=AsyncMock(return_value=True)
    )
    mocker.patch.object(experts_db, "get_expert", new=AsyncMock(return_value="expert"))

    assert await experts_db.reset_budget_window("owner", "expert-1", "day") == "expert"

    reset.assert_awaited_once_with("expert-1", "day")


@pytest.mark.asyncio
async def test_weekly_reset_lifts_a_pause_the_weekly_budget_caused(mocker) -> None:
    _expert_client(mocker, paused_at=datetime.now(UTC))
    mocker.patch.object(
        experts_db, "reset_window_spend", new=AsyncMock(return_value=True)
    )
    mocker.patch.object(
        scheduling, "has_open_weekly_budget_pause", new=AsyncMock(return_value=True)
    )
    resume = mocker.patch.object(
        scheduling, "resume_expert_schedules", new=AsyncMock(return_value=True)
    )
    mocker.patch.object(experts_db, "get_expert", new=AsyncMock(return_value="expert"))

    await experts_db.reset_budget_window("owner", "expert-1", "week")

    # Only the weekly counter was reset, so the other windows stay untouched.
    resume.assert_awaited_once_with("owner", "expert-1", reset_all_windows=False)


@pytest.mark.asyncio
async def test_weekly_reset_finishes_a_resume_that_was_cut_off(mocker) -> None:
    """A resume that cleared the pause column but died before closing the
    pause event (and waking the memory crons) is finished by the reset."""
    _expert_client(mocker, paused_at=None)
    mocker.patch.object(
        experts_db, "reset_window_spend", new=AsyncMock(return_value=True)
    )
    mocker.patch.object(
        scheduling, "has_open_weekly_budget_pause", new=AsyncMock(return_value=True)
    )
    resume = mocker.patch.object(
        scheduling, "resume_expert_schedules", new=AsyncMock(return_value=True)
    )
    mocker.patch.object(experts_db, "get_expert", new=AsyncMock(return_value="expert"))

    await experts_db.reset_budget_window("owner", "expert-1", "week")

    resume.assert_awaited_once_with("owner", "expert-1", reset_all_windows=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("window", "paused_at", "weekly_pause"),
    [
        ("week", None, False),  # not paused: nothing to resume
        ("week", datetime(2026, 9, 9, tzinfo=UTC), False),  # manual pause stays
        ("day", datetime(2026, 9, 9, tzinfo=UTC), True),  # short windows never resume
    ],
)
async def test_reset_leaves_other_pauses_alone(
    mocker, window, paused_at, weekly_pause
) -> None:
    _expert_client(mocker, paused_at=paused_at)
    mocker.patch.object(
        experts_db, "reset_window_spend", new=AsyncMock(return_value=True)
    )
    mocker.patch.object(
        scheduling,
        "has_open_weekly_budget_pause",
        new=AsyncMock(return_value=weekly_pause),
    )
    resume = mocker.patch.object(
        scheduling, "resume_expert_schedules", new=AsyncMock(return_value=True)
    )
    mocker.patch.object(experts_db, "get_expert", new=AsyncMock(return_value="expert"))

    await experts_db.reset_budget_window("owner", "expert-1", window)

    resume.assert_not_awaited()


@pytest.mark.asyncio
async def test_reset_budget_window_refuses_experts_the_user_does_not_own(
    mocker,
) -> None:
    _expert_client(mocker, found=False)
    reset = mocker.patch.object(
        experts_db, "reset_window_spend", new=AsyncMock(return_value=True)
    )

    with pytest.raises(experts_db.ExpertNotFoundError):
        await experts_db.reset_budget_window("owner", "expert-1", "fivehour")

    reset.assert_not_awaited()


@pytest.mark.asyncio
async def test_reset_budget_window_surfaces_a_counter_failure(mocker) -> None:
    _expert_client(mocker)
    mocker.patch.object(
        experts_db, "reset_window_spend", new=AsyncMock(return_value=False)
    )

    with pytest.raises(experts_db.BudgetResetFailedError):
        await experts_db.reset_budget_window("owner", "expert-1", "week")
