"""Tests for idle instructions: when one is due, who may touch it, and the
claim that stops two sweeps starting the same run."""

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import prisma.enums
import prisma.errors
import prisma.models
import pytest

from backend.api.features.experts import idle_instructions as idle
from backend.api.features.experts.idle_instructions import (
    IdleInstructionInput,
    IdleInstructionInvalidError,
    IdleInstructionNotFoundError,
    idle_turn_message,
    is_due,
)
from backend.data.expert_access import owner_access_where

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)


def _due(**overrides) -> bool:
    args = dict(
        now=NOW,
        idle_minutes=60,
        cooldown_minutes=None,
        paused=False,
        busy=False,
        last_activity_at=NOW - timedelta(minutes=90),
        last_run_at=None,
    )
    args.update(overrides)
    return is_due(**args)


# --- when the run starts ----------------------------------------------------


def test_runs_once_the_expert_has_been_quiet_long_enough():
    assert _due(last_activity_at=NOW - timedelta(minutes=60)) is True


def test_does_not_run_while_the_expert_is_still_inside_the_idle_time():
    assert _due(last_activity_at=NOW - timedelta(minutes=59)) is False


def test_an_expert_just_messaged_is_not_interrupted():
    assert _due(last_activity_at=NOW - timedelta(seconds=5)) is False


# --- active hours -----------------------------------------------------------
# NOW is Saturday 2026-12-19 12:00 UTC, which is 07:00 in New York (UTC-5).

NY = "America/New_York"
NINE = 9 * 60
SEVENTEEN = 17 * 60


def test_without_active_hours_it_runs_at_any_time():
    assert _due(active_days=[], active_start_minute=None, active_end_minute=None)


def test_it_waits_for_the_window_to_open_in_the_owners_timezone():
    window = dict(
        active_start_minute=NINE, active_end_minute=SEVENTEEN, active_timezone=NY
    )
    assert _due(**window) is False  # 07:00 in New York
    assert _due(now=NOW + timedelta(hours=3), **window) is True  # 10:00
    assert _due(now=NOW + timedelta(hours=9), **window) is True  # 16:00
    assert _due(now=NOW + timedelta(hours=10), **window) is False  # 17:00


def test_the_window_end_is_exclusive_and_the_start_inclusive():
    window = dict(
        active_start_minute=NINE, active_end_minute=SEVENTEEN, active_timezone=NY
    )
    assert _due(now=NOW + timedelta(hours=2), **window) is True  # 09:00
    assert _due(now=NOW + timedelta(hours=10), **window) is False  # 17:00


def test_only_the_chosen_weekdays_are_active():
    weekdays = dict(active_days=[0, 1, 2, 3, 4], active_timezone="UTC")
    assert _due(**weekdays) is False  # Saturday
    assert _due(active_days=[5], active_timezone="UTC") is True


def test_the_weekday_is_read_in_the_owners_timezone_not_utc():
    # 03:00 UTC Saturday is still Friday evening in New York.
    early = datetime(2026, 12, 19, 3, 0, tzinfo=UTC)
    quiet = early - timedelta(hours=3)
    assert _due(now=early, last_activity_at=quiet, active_days=[4], active_timezone=NY)
    assert not _due(
        now=early, last_activity_at=quiet, active_days=[5], active_timezone=NY
    )


def test_a_window_across_midnight_belongs_to_the_day_it_opened():
    night = dict(
        active_start_minute=22 * 60,
        active_end_minute=6 * 60,
        active_timezone="UTC",
    )
    early_saturday = datetime(2026, 12, 19, 3, 0, tzinfo=UTC)
    quiet = early_saturday - timedelta(hours=3)
    # 03:00 Saturday is the tail of Friday's window.
    assert _due(now=early_saturday, last_activity_at=quiet, active_days=[4], **night)
    assert not _due(
        now=early_saturday, last_activity_at=quiet, active_days=[5], **night
    )
    # 12:00 is outside the window whatever the day.
    assert _due(**night) is False


def test_an_unreadable_timezone_never_runs():
    assert _due(active_days=[5], active_timezone="Not/AZone") is False
    assert _due(active_days=[5], active_timezone=None) is False


def test_active_hours_do_not_start_the_clock_over():
    # Quiet for two days but outside the window: it runs the moment it opens.
    window = dict(
        active_start_minute=NINE, active_end_minute=SEVENTEEN, active_timezone=NY
    )
    long_quiet = NOW - timedelta(days=2)
    assert _due(last_activity_at=long_quiet, **window) is False
    assert _due(now=NOW + timedelta(hours=3), last_activity_at=long_quiet, **window)


# --- not while busy or paused -----------------------------------------------


def test_never_runs_while_the_expert_is_busy_however_long_it_has_been():
    assert _due(busy=True, last_activity_at=NOW - timedelta(days=3)) is False


def test_never_runs_while_paused():
    assert _due(paused=True, last_activity_at=NOW - timedelta(days=3)) is False


# --- the cooldown -----------------------------------------------------------


def test_with_a_cooldown_no_second_run_before_it_passes():
    assert _due(cooldown_minutes=120, last_run_at=NOW - timedelta(minutes=119)) is False


def test_with_a_cooldown_it_runs_again_once_it_passes_even_if_still_idle():
    assert _due(cooldown_minutes=120, last_run_at=NOW - timedelta(minutes=120)) is True


def test_with_a_cooldown_the_idle_time_still_has_to_have_passed():
    assert (
        _due(
            cooldown_minutes=10,
            last_run_at=NOW - timedelta(hours=5),
            last_activity_at=NOW - timedelta(minutes=5),
        )
        is False
    )


def test_without_a_cooldown_one_quiet_spell_gets_one_run():
    last_activity = NOW - timedelta(hours=5)
    assert (
        _due(
            last_activity_at=last_activity,
            last_run_at=last_activity + timedelta(hours=2),
        )
        is False
    )


def test_without_a_cooldown_it_runs_again_after_the_expert_was_active():
    assert (
        _due(
            last_activity_at=NOW - timedelta(hours=2),
            last_run_at=NOW - timedelta(hours=4),
        )
        is True
    )


# --- input rules ------------------------------------------------------------


def test_input_needs_a_prompt_or_a_workflow():
    with pytest.raises(ValueError):
        IdleInstructionInput()
    with pytest.raises(ValueError):
        IdleInstructionInput(prompt="   ")
    assert IdleInstructionInput(prompt="p").idle_minutes == 60


def test_input_checks_the_active_hours():
    base = dict(prompt="Tidy.")
    with pytest.raises(ValueError):
        IdleInstructionInput(**base, active_days=[7], active_timezone="UTC")
    with pytest.raises(ValueError):
        IdleInstructionInput(**base, active_start_minute=60)  # end missing
    with pytest.raises(ValueError):
        IdleInstructionInput(
            **base, active_start_minute=60, active_end_minute=60, active_timezone="UTC"
        )
    with pytest.raises(ValueError):
        IdleInstructionInput(**base, active_days=[1])  # no timezone
    with pytest.raises(ValueError):
        IdleInstructionInput(**base, active_days=[1], active_timezone="Nowhere/Land")


def test_input_tidies_the_active_days():
    ok = IdleInstructionInput(prompt="Tidy.", active_days=[4, 0, 4], active_timezone=NY)
    assert ok.active_days == [0, 4]
    every = IdleInstructionInput(
        prompt="Tidy.", active_days=list(range(7)), active_timezone=NY
    )
    assert every.active_days == [] and every.active_timezone is None


def test_input_trims_the_prompt_and_bounds_the_times():
    assert IdleInstructionInput(prompt="  hi  ").prompt == "hi"
    with pytest.raises(ValueError):
        IdleInstructionInput(prompt="x", idle_minutes=idle.MIN_IDLE_MINUTES - 1)
    with pytest.raises(ValueError):
        IdleInstructionInput(prompt="x", cooldown_minutes=0)


# --- the message the expert sees --------------------------------------------


def test_the_turn_says_it_is_an_idle_run_and_carries_the_instructions():
    text = idle_turn_message(
        idle_minutes=45,
        prompt="Tidy the backlog.",
        workflow_name="Backlog Sweep",
        workflow_library_agent_id="lib-1",
    )
    assert "idle run" in text
    assert "not a message from the owner" in text
    assert "45 minutes" in text
    assert "Tidy the backlog." in text
    assert "Backlog Sweep" in text and "lib-1" in text


def test_with_both_the_workflow_runs_first_then_the_prompt():
    text = idle_turn_message(
        idle_minutes=45,
        prompt="Email me a summary.",
        workflow_name="Backlog Sweep",
        workflow_library_agent_id="lib-1",
    )
    assert text.index("Step 1") < text.index("Backlog Sweep")
    assert text.index("Backlog Sweep") < text.index("Step 2")
    assert text.index("Step 2") < text.index("Email me a summary.")


def test_a_workflow_only_turn_just_runs_the_workflow():
    text = idle_turn_message(
        idle_minutes=45,
        prompt=None,
        workflow_name="Backlog Sweep",
        workflow_library_agent_id="lib-1",
    )
    assert "Backlog Sweep" in text and "Step 1" not in text


def test_a_prompt_only_turn_does_not_mention_a_workflow():
    text = idle_turn_message(
        idle_minutes=60,
        prompt="Tidy.",
        workflow_name=None,
        workflow_library_agent_id=None,
    )
    assert "workflow" not in text


# --- per-user isolation -----------------------------------------------------


def _table(**methods) -> MagicMock:
    return MagicMock(**methods)


async def test_setting_on_another_users_expert_is_refused_and_writes_nothing():
    experts = _table(find_first=AsyncMock(return_value=None))
    rows = _table(create=AsyncMock(), update=AsyncMock())
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=experts),
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
        pytest.raises(IdleInstructionNotFoundError),
    ):
        await idle.set_idle_instruction(
            "intruder", "expert-1", IdleInstructionInput(prompt="Do it.")
        )

    assert experts.find_first.await_args.kwargs["where"] == {
        "id": "expert-1",
        **owner_access_where("intruder"),
    }
    rows.create.assert_not_awaited()
    rows.update.assert_not_awaited()


async def test_reading_filters_on_the_caller():
    rows = _table(find_first=AsyncMock(return_value=None))
    with patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows):
        assert await idle.get_idle_instruction("intruder", "expert-1") is None

    assert rows.find_first.await_args.kwargs["where"] == {
        "expertId": "expert-1",
        "userId": "intruder",
    }


async def test_pausing_and_removing_another_users_instruction_finds_nothing():
    rows = _table(
        find_first=AsyncMock(return_value=None),
        update=AsyncMock(),
        delete_many=AsyncMock(return_value=0),
    )
    with patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows):
        with pytest.raises(IdleInstructionNotFoundError):
            await idle.set_idle_paused("intruder", "expert-1", paused=True)
        with pytest.raises(IdleInstructionNotFoundError):
            await idle.delete_idle_instruction("intruder", "expert-1")

    rows.update.assert_not_awaited()
    assert rows.delete_many.await_args.kwargs["where"] == {
        "expertId": "expert-1",
        "userId": "intruder",
    }


async def test_a_workflow_from_another_expert_is_refused():
    experts = _table(find_first=AsyncMock(return_value=SimpleNamespace(id="expert-1")))
    workflows = _table(find_first=AsyncMock(return_value=None))
    rows = _table(create=AsyncMock(), update=AsyncMock())
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=experts),
        patch.object(prisma.models.ExpertWorkflow, "prisma", return_value=workflows),
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
        pytest.raises(IdleInstructionInvalidError),
    ):
        await idle.set_idle_instruction(
            "user-1",
            "expert-1",
            IdleInstructionInput(workflow_id="foreign", use_connected_services=True),
        )

    assert workflows.find_first.await_args.kwargs["where"] == {
        "id": "foreign",
        "expertId": "expert-1",
        **idle.RUNNABLE_WORKFLOWS,
    }
    rows.create.assert_not_awaited()


async def test_editing_keeps_when_it_last_ran():
    experts = _table(find_first=AsyncMock(return_value=SimpleNamespace(id="expert-1")))
    rows = _table(upsert=AsyncMock(return_value=_row()))
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=experts),
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
    ):
        await idle.set_idle_instruction(
            "user-1", "expert-1", IdleInstructionInput(prompt="New words.")
        )

    data = rows.upsert.await_args.kwargs["data"]["update"]
    assert "lastRunAt" not in data and "lastRunSessionId" not in data
    assert data["prompt"] == "New words."
    assert data["failureStreak"] == 0


async def test_a_first_save_that_loses_the_create_updates_the_row_instead():
    experts = _table(find_first=AsyncMock(return_value=SimpleNamespace(id="expert-1")))
    rows = _table(
        upsert=AsyncMock(
            side_effect=prisma.errors.UniqueViolationError(
                {"user_facing_error": {"meta": {}}}, message="Unique constraint"
            )
        ),
        update=AsyncMock(return_value=_row()),
    )
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=experts),
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
    ):
        saved = await idle.set_idle_instruction(
            "user-1", "expert-1", IdleInstructionInput(prompt="New words.")
        )

    assert saved.id == "idle-1"
    assert rows.update.await_args.kwargs["where"] == {"expertId": "expert-1"}
    assert rows.update.await_args.kwargs["data"]["prompt"] == "New words."


@pytest.mark.parametrize(
    "library_agent",
    [None, SimpleNamespace(isDeleted=True, name="Gone")],
    ids=["unlinked", "deleted"],
)
def test_a_workflow_gone_from_the_library_reads_as_none(library_agent):
    workflow = SimpleNamespace(
        id="workflow-1",
        libraryAgentId="lib-1" if library_agent else None,
        LibraryAgent=library_agent,
        StoreListingVersion=None,
    )

    saved = idle._to_model(_row(workflowId="workflow-1", Workflow=workflow))

    assert (saved.workflow_id, saved.workflow_name) == (None, None)


async def test_a_row_with_nothing_left_to_run_says_why_once():
    rows = _table(update_many=AsyncMock())
    expert = _expert()
    with (
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
        patch.object(
            idle,
            "expert_activity",
            AsyncMock(return_value=(NOW - timedelta(hours=2), False)),
        ),
    ):
        row = _row(prompt=None, Expert=expert)
        assert await idle._due_instruction(row, NOW) is None
        row.lastSkipReason = idle.SKIP_NO_WORKFLOW
        assert await idle._due_instruction(row, NOW) is None

    rows.update_many.assert_awaited_once()
    assert rows.update_many.await_args.kwargs["data"] == {
        "lastSkipReason": idle.SKIP_NO_WORKFLOW
    }


async def test_failures_in_a_row_pause_the_instruction():
    rows = _table(update_many=AsyncMock())
    with patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows):
        await idle.record_idle_run_outcome("idle-1", "user-1", failed=True)

    count, pause = [call.kwargs for call in rows.update_many.await_args_list]
    assert count["data"] == {"failureStreak": {"increment": 1}}
    assert pause["where"] == {
        "id": "idle-1",
        "userId": "user-1",
        "pausedAt": None,
        "failureStreak": {"gte": idle.PAUSE_AFTER},
    }
    assert pause["data"]["lastSkipReason"] == idle.SKIP_FAILING
    assert pause["data"]["pausedAt"] is not None


async def test_a_run_that_worked_clears_the_failure_count():
    rows = _table(update_many=AsyncMock())
    with patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows):
        await idle.record_idle_run_outcome("idle-1", "user-1", failed=False)

    rows.update_many.assert_awaited_once_with(
        where={"id": "idle-1", "userId": "user-1"}, data={"failureStreak": 0}
    )


async def test_the_idle_definition_is_saved_with_the_instruction():
    experts = _table(find_first=AsyncMock(return_value=SimpleNamespace(id="expert-1")))
    rows = _table(upsert=AsyncMock(return_value=_row()))
    with (
        patch.object(prisma.models.Expert, "prisma", return_value=experts),
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
    ):
        await idle.set_idle_instruction(
            "user-1",
            "expert-1",
            IdleInstructionInput(
                prompt="Tidy.",
                count_automation_activity=True,
                active_days=[0, 4],
                active_start_minute=540,
                active_end_minute=1020,
                active_timezone="UTC",
            ),
        )

    data = rows.upsert.await_args.kwargs["data"]["create"]
    assert data["countAutomationActivity"] is True
    assert data["activeDays"] == [0, 4]
    assert (data["activeStartMinute"], data["activeEndMinute"]) == (540, 1020)
    assert data["activeTimezone"] == "UTC"


def _expert(**overrides) -> SimpleNamespace:
    base = dict(
        ownerType=prisma.enums.OwnerType.USER,
        ownerUserId="user-1",
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        isTemplate=False,
        createdAt=NOW - timedelta(days=5),
        organizationId="org-1",
        teamId=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _row(**overrides) -> SimpleNamespace:
    base = dict(
        id="idle-1",
        expertId="expert-1",
        userId="user-1",
        prompt="Tidy.",
        workflowId=None,
        Workflow=None,
        idleMinutes=60,
        cooldownMinutes=None,
        pausedAt=None,
        countAutomationActivity=False,
        useConnectedServices=False,
        activeDays=[],
        activeStartMinute=None,
        activeEndMinute=None,
        activeTimezone=None,
        lastRunAt=None,
        lastRunSessionId=None,
        lastSkipReason=None,
        createdAt=NOW,
        updatedAt=NOW,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


# --- gathering the facts for the sweep --------------------------------------


def _sessions(busy: int = 0) -> MagicMock:
    return MagicMock(count=AsyncMock(return_value=busy))


@contextmanager
def _working(sessions: MagicMock, *, runs: int = 0):
    """The expert's chats, and how many of its workflow runs are going."""
    executions = MagicMock(count=AsyncMock(return_value=runs))
    with (
        patch.object(prisma.models.ChatSession, "prisma", return_value=sessions),
        patch.object(
            prisma.models.AgentGraphExecution, "prisma", return_value=executions
        ),
    ):
        yield executions


def _last_activity(at: datetime | None):
    return patch.object(
        idle,
        "query_raw_with_schema",
        AsyncMock(return_value=[SimpleNamespace(lastActivity=at)]),
    )


# What the query counts is tested against a database, in
# ``idle_instructions_db_test.py``.
async def test_the_activity_query_is_told_which_chats_to_leave_out():
    with _working(_sessions()), _last_activity(NOW - timedelta(hours=3)) as query:
        last, busy = await idle.expert_activity(
            "user-1",
            "expert-1",
            now=NOW,
            floor=NOW - timedelta(days=30),
            count_automation=True,
            exclude_session_id="idle-chat",
            exclude_session_ids=("new-idle-chat",),
        )

    assert (last, busy) == (NOW - timedelta(hours=3), False)
    assert query.await_args.args[1:] == (
        "user-1",
        "expert-1",
        ["new-idle-chat", "idle-chat"],
        True,
    )


async def test_a_time_read_without_a_zone_is_utc():
    naive = (NOW - timedelta(hours=1)).replace(tzinfo=None)
    with _working(_sessions()), _last_activity(naive):
        last, _ = await idle.expert_activity(
            "user-1", "expert-1", now=NOW, floor=NOW - timedelta(days=1)
        )

    assert last == NOW - timedelta(hours=1)


@pytest.mark.parametrize("latest", [None, NOW - timedelta(days=9)])
async def test_an_expert_with_nothing_newer_counts_from_when_it_was_hired(latest):
    floor = NOW - timedelta(days=2)
    with _working(_sessions()), _last_activity(latest):
        last, _ = await idle.expert_activity("user-1", "expert-1", now=NOW, floor=floor)

    assert last == floor


async def test_a_queued_or_running_chat_makes_the_expert_busy():
    sessions = _sessions(busy=1)
    with _working(sessions), _last_activity(None):
        _, busy = await idle.expert_activity(
            "user-1", "expert-1", now=NOW, floor=NOW - timedelta(days=1)
        )

    assert busy is True
    where = sessions.count.await_args.kwargs["where"]
    assert where["userId"] == "user-1" and where["expertId"] == "expert-1"
    assert set(where["chatStatus"]["in"]) == {
        prisma.enums.ChatSessionStatus.queued,
        prisma.enums.ChatSessionStatus.running,
    }
    # A chat that has been quiet for hours is judged by the live check instead.
    assert where["updatedAt"] == {"gte": NOW - idle.BUSY_STALE_AFTER}


async def test_a_workflow_run_left_running_makes_the_expert_busy():
    with _working(_sessions(), runs=1) as executions:
        assert await idle.expert_is_busy("user-1", "expert-1", now=NOW) is True

    where = executions.count.await_args.kwargs["where"]
    assert where["userId"] == "user-1" and where["expertId"] == "expert-1"
    assert where["createdAt"] == {"gte": NOW - idle.RUN_STALE_AFTER}


async def test_the_chat_being_admitted_does_not_make_the_expert_busy():
    sessions = _sessions()
    with _working(sessions):
        assert (
            await idle.expert_is_busy(
                "user-1",
                "expert-1",
                now=NOW,
                exclude_session_id="idle-chat",
            )
            is False
        )

    where = sessions.count.await_args.kwargs["where"]
    assert where["id"] == {"not": "idle-chat"}


async def test_quiet_in_flight_chats_are_handed_to_the_live_check():
    sessions = MagicMock()
    sessions.find_many = AsyncMock(
        return_value=[SimpleNamespace(id="chat-a"), SimpleNamespace(id="chat-b")]
    )
    with patch.object(prisma.models.ChatSession, "prisma", return_value=sessions):
        ids = await idle.stale_in_flight("user-1", "expert-1", now=NOW)

    assert ids == ["chat-a", "chat-b"]
    where = sessions.find_many.await_args.kwargs["where"]
    assert where["userId"] == "user-1" and where["expertId"] == "expert-1"
    assert where["updatedAt"] == {"lt": NOW - idle.BUSY_STALE_AFTER}
    assert set(where["chatStatus"]["in"]) == {
        prisma.enums.ChatSessionStatus.queued,
        prisma.enums.ChatSessionStatus.running,
    }


async def test_the_sweep_lists_only_due_rows_for_the_experts_own_owner():
    expert = _expert()
    due = _row(Expert=expert)
    wrong_owner = _row(id="idle-2", userId="intruder", Expert=expert)
    not_yet = _row(id="idle-3", idleMinutes=10_000, Expert=expert)
    rows = _table(find_many=AsyncMock(return_value=[due, wrong_owner, not_yet]))
    with (
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
        patch.object(
            idle,
            "expert_activity",
            AsyncMock(return_value=(NOW - timedelta(hours=2), False)),
        ),
        patch.object(idle, "stale_in_flight", AsyncMock(return_value=["chat-x"])),
    ):
        result = await idle.list_due_idle_instructions(NOW)

    assert [d.id for d in result.due] == ["idle-1"]
    assert result.next_after_id is None
    assert result.due[0].observed_updated_at == NOW
    assert result.due[0].observed_workflow_id is None
    assert result.due[0].stale_in_flight_session_ids == ["chat-x"]
    assert result.due[0].organization_id == "org-1"
    where = rows.find_many.await_args.kwargs["where"]
    assert where["pausedAt"] is None
    assert where["Expert"]["is"] == {
        "isArchived": False,
        "isTemplate": False,
        "schedulesPausedAt": None,
    }


async def test_a_busy_expert_is_left_out_of_the_sweep():
    expert = _expert()
    rows = _table(find_many=AsyncMock(return_value=[_row(Expert=expert)]))
    with (
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
        patch.object(
            idle,
            "expert_activity",
            AsyncMock(return_value=(NOW - timedelta(days=1), True)),
        ),
    ):
        assert (await idle.list_due_idle_instructions(NOW)).due == []


# --- claiming ---------------------------------------------------------------


async def test_a_claim_only_wins_if_the_row_is_as_the_sweep_saw_it():
    seen = NOW - timedelta(hours=3)
    rows = _table(update_many=AsyncMock(return_value=1))
    with patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows):
        assert (
            await idle.claim_idle_instruction("idle-1", seen, NOW, NOW, "workflow-1")
            is True
        )

    assert rows.update_many.await_args.kwargs["where"] == {
        "id": "idle-1",
        "pausedAt": None,
        "lastRunAt": seen,
        # An edit since the sweep read the row changes this and refuses the claim.
        "updatedAt": NOW,
        # Uninstall clears this without bumping updatedAt.
        "workflowId": "workflow-1",
    }
    assert rows.update_many.await_args.kwargs["data"]["lastRunAt"] == NOW


async def test_admission_rechecks_due_with_the_pre_claim_last_run():
    expert = SimpleNamespace(createdAt=NOW - timedelta(days=5))
    row = _row(Expert=expert, lastRunAt=NOW, idleMinutes=60)
    rows = _table(find_unique=AsyncMock(return_value=row))
    with (
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
        patch.object(
            idle,
            "expert_activity",
            AsyncMock(return_value=(NOW - timedelta(minutes=5), False)),
        ),
    ):
        # The owner turn five minutes ago reset the quiet interval.
        assert (
            await idle.instruction_still_due("idle-1", "user-1", "expert-1", None, NOW)
            is False
        )
        # Still quiet for two hours, judged against the pre-claim last run.
        idle.expert_activity.return_value = (NOW - timedelta(hours=2), False)
        assert (
            await idle.instruction_still_due("idle-1", "user-1", "expert-1", None, NOW)
            is True
        )
        row.countAutomationActivity = True
        row.lastRunSessionId = "idle-chat"
        assert (
            await idle.instruction_still_due(
                "idle-1",
                "user-1",
                "expert-1",
                None,
                NOW,
                "new-idle-chat",
            )
            is True
        )
        assert idle.expert_activity.await_args.kwargs["count_automation"] is True
        assert (
            idle.expert_activity.await_args.kwargs["exclude_session_id"] == "idle-chat"
        )
        assert idle.expert_activity.await_args.kwargs["exclude_session_ids"] == (
            "new-idle-chat",
        )


async def test_a_second_sweep_that_saw_the_same_row_loses_the_claim():
    rows = _table(update_many=AsyncMock(return_value=0))
    with patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows):
        assert await idle.claim_idle_instruction("idle-1", None, NOW, NOW) is False


async def test_a_skip_before_the_claim_only_says_why():
    rows = _table(update_many=AsyncMock())
    with patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows):
        await idle.record_idle_skip("idle-1", idle.SKIP_BUDGET)

    # lastRunAt is not touched: it may be another sweep's finished run.
    assert rows.update_many.await_args.kwargs["data"] == {
        "lastSkipReason": idle.SKIP_BUDGET
    }


async def test_releasing_a_claim_gives_the_cooldown_back_only_if_it_is_still_ours():
    seen = NOW - timedelta(hours=3)
    rows = _table(update_many=AsyncMock(return_value=1))
    with patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows):
        assert await idle.release_idle_claim("idle-1", NOW, seen, idle.SKIP_BUSY)

    kwargs = rows.update_many.await_args.kwargs
    assert kwargs["where"] == {"id": "idle-1", "lastRunAt": NOW}
    assert kwargs["data"] == {"lastSkipReason": idle.SKIP_BUSY, "lastRunAt": seen}


async def test_a_claim_another_sweep_has_replaced_is_not_released():
    rows = _table(update_many=AsyncMock(return_value=0))
    with patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows):
        assert not await idle.release_idle_claim("idle-1", NOW, None, idle.SKIP_BUSY)


async def test_the_sweep_resumes_where_the_last_pass_stopped():
    expert = _expert()
    full_page = [_row(id=f"idle-{n}", Expert=expert) for n in range(idle._SWEEP_PAGE)]
    rows = _table(find_many=AsyncMock(return_value=full_page))
    with (
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
        patch.object(idle, "expert_activity", AsyncMock(return_value=(NOW, True))),
    ):
        page = await idle.list_due_idle_instructions(NOW, after_id="idle-start")

    assert page.next_after_id == full_page[-1].id
    assert rows.find_many.await_count == idle._SWEEP_PAGES_PER_PASS
    first = rows.find_many.await_args_list[0].kwargs
    assert first["cursor"] == {"id": "idle-start"} and first["skip"] == 1


async def test_the_busy_check_asks_about_live_turns_in_this_experts_chats():
    sessions = _sessions(busy=1)
    with patch.object(prisma.models.ChatSession, "prisma", return_value=sessions):
        assert await idle.expert_is_busy("user-1", "expert-1", now=NOW) is True

    where = sessions.count.await_args.kwargs["where"]
    assert where["userId"] == "user-1" and where["expertId"] == "expert-1"
    assert where["updatedAt"] == {"gte": NOW - idle.BUSY_STALE_AFTER}


async def test_every_quiet_in_flight_chat_is_handed_to_the_live_check():
    first = [SimpleNamespace(id=f"c{n:03}") for n in range(idle._STALE_PAGE)]
    second = [SimpleNamespace(id="c999")]
    sessions = MagicMock()
    sessions.find_many = AsyncMock(side_effect=[first, second])
    with patch.object(prisma.models.ChatSession, "prisma", return_value=sessions):
        ids = await idle.stale_in_flight("user-1", "expert-1", now=NOW)

    assert len(ids) == idle._STALE_PAGE + 1 and ids[-1] == "c999"
    assert sessions.find_many.await_args_list[1].kwargs["cursor"] == {"id": "c099"}


def test_a_workflow_needs_permission_to_use_connected_services():
    with pytest.raises(ValueError, match="connected services"):
        IdleInstructionInput(workflow_id="w")

    allowed = IdleInstructionInput(workflow_id="w", use_connected_services=True)

    assert allowed.use_connected_services is True
    assert IdleInstructionInput(prompt="Tidy.").use_connected_services is False


def test_a_workflow_only_turn_waits_for_the_run_to_finish():
    """A run that fails after an unwaited start would be counted as a success."""
    text = idle_turn_message(
        idle_minutes=45,
        prompt=None,
        workflow_name="Backlog Sweep",
        workflow_library_agent_id="lib-1",
    )
    assert "wait for it to finish" in text


@pytest.mark.parametrize("paused,written", [(None, False), (True, True)])
async def test_saving_changes_the_pause_only_when_asked(paused, written):
    rows = _table(upsert=AsyncMock(return_value=_row()))
    with (
        patch.object(idle, "_require_owned_expert", AsyncMock()),
        patch.object(prisma.models.ExpertIdleInstruction, "prisma", return_value=rows),
    ):
        await idle.set_idle_instruction(
            "user-1", "expert-1", IdleInstructionInput(prompt="p", paused=paused)
        )

    data = rows.upsert.await_args.kwargs["data"]
    assert ("pausedAt" in data["update"]) is written
