"""Tests for starting idle runs: the spend gate, the owner's usage, the claim,
and what a started run looks like."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.experts.idle_instructions import (
    SKIP_BUDGET,
    SKIP_BUSY,
    SKIP_CONNECTION,
    SKIP_ORGANIZATION,
    SKIP_PLAN,
    SKIP_REFUSED,
    SKIP_UNAVAILABLE,
    SKIP_UNCHECKED,
    SKIP_USAGE,
    DueIdleInstruction,
    DueIdlePage,
)
from backend.copilot.active_turns import ConcurrentTurnLimitError
from backend.copilot.executor.utils import TurnPublishUnconfirmed
from backend.copilot.permissions import ALL_TOOL_NAMES
from backend.executor import idle_runs
from backend.util.exceptions import ExpertRunPausedError

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)
_M = "backend.executor.idle_runs"


def _due(**overrides) -> DueIdleInstruction:
    base = dict(
        id="idle-1",
        user_id="user-1",
        expert_id="expert-1",
        prompt="Tidy the backlog.",
        workflow_name=None,
        workflow_library_agent_id=None,
        idle_minutes=60,
        observed_last_run_at=None,
        observed_updated_at=NOW,
        observed_workflow_id=None,
    )
    base.update(overrides)
    return DueIdleInstruction(**base)


def _db(**overrides) -> MagicMock:
    db = MagicMock()
    db.claim_idle_instruction = AsyncMock(return_value=True)
    db.record_idle_run_session = AsyncMock()
    db.record_idle_skip = AsyncMock()
    db.release_idle_claim = AsyncMock(return_value=True)
    db.expert_is_busy = AsyncMock(return_value=False)
    db.list_due_idle_instructions = AsyncMock(return_value=DueIdlePage(due=[]))
    for name, value in overrides.items():
        setattr(db, name, value)
    return db


def _session() -> SimpleNamespace:
    return SimpleNamespace(
        session_id="chat-1",
        expert_id="expert-1",
        organization_id=None,
        team_id=None,
        metadata=SimpleNamespace(llm_auth_provider="p", llm_credential_id="c"),
    )


@pytest.fixture
def started():
    """Everything a run needs to start, so a test breaks one thing."""
    db = _db()
    schedule = AsyncMock()
    budget = AsyncMock()
    with (
        patch(f"{_M}._enforce_expert_run_budget", budget),
        patch(f"{_M}.experts_db", return_value=db),
        patch(f"{_M}.resolve_default_chat_route", AsyncMock(return_value=("p", "c"))),
        patch(
            f"{_M}.turn_refusal",
            AsyncMock(return_value=SimpleNamespace(refusal=None)),
        ) as refusal,
        patch(
            f"{_M}.create_chat_session", AsyncMock(return_value=_session())
        ) as create,
        patch(f"{_M}.schedule_turn", schedule),
        patch(f"{_M}.delete_chat_session", AsyncMock(return_value=True)) as delete,
    ):
        yield SimpleNamespace(
            db=db,
            budget=budget,
            schedule=schedule,
            refusal=refusal,
            create=create,
            delete=delete,
        )


async def test_a_due_run_starts_one_unattended_idle_turn(started):
    assert await idle_runs.start_idle_run(_due(), now=NOW) == "started"

    started.create.assert_awaited_once()
    assert started.create.await_args.kwargs["origin"] == "automation"
    assert started.create.await_args.kwargs["expert_id"] == "expert-1"
    started.schedule.assert_awaited_once()
    kwargs = started.schedule.await_args.kwargs
    assert kwargs["unattended"] is True
    assert kwargs["user_id"] == "user-1"
    assert "idle run" in kwargs["message"]
    assert "Tidy the backlog." in kwargs["message"]
    started.db.claim_idle_instruction.assert_awaited_once_with(
        "idle-1", None, NOW, NOW, None
    )
    started.db.expert_is_busy.assert_awaited_once_with("user-1", "expert-1", now=NOW)
    started.refusal.assert_awaited_once_with("user-1", "p", None)
    assert started.schedule.await_args.kwargs["refuse_if_expert_busy"] is True
    assert started.schedule.await_args.kwargs["expert_id"] == "expert-1"
    started.db.record_idle_run_session.assert_awaited_once_with("idle-1", "chat-1")


async def test_an_idle_run_cannot_schedule_more_work(started):
    await idle_runs.start_idle_run(_due(), now=NOW)

    assert _allowed(started).isdisjoint({"schedule_routine", "schedule_followup"})
    # A misspelt name in the list would silently allow nothing.
    assert set(started.schedule.await_args.kwargs["permissions"].tools) <= (
        ALL_TOOL_NAMES
    )


async def test_the_spend_limit_stops_the_run_and_says_so(started):
    started.budget.side_effect = ExpertRunPausedError(
        "This expert reached its weekly budget.", "expert-1", spend_limit=True
    )

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "skipped"

    started.create.assert_not_awaited()
    started.schedule.assert_not_awaited()
    started.db.claim_idle_instruction.assert_not_awaited()
    started.db.record_idle_skip.assert_awaited_once_with("idle-1", SKIP_BUDGET)


async def test_a_paused_expert_is_not_run(started):
    started.budget.side_effect = ExpertRunPausedError(
        "This expert is archived.", "expert-1"
    )

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "skipped"

    started.schedule.assert_not_awaited()
    started.db.record_idle_skip.assert_awaited_once_with("idle-1", SKIP_UNAVAILABLE)


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ({"return_value": "off"}, SKIP_ORGANIZATION),
        ({"return_value": "flag_unanswered"}, SKIP_UNCHECKED),
        ({"side_effect": RuntimeError("flags down")}, SKIP_UNCHECKED),
    ],
    ids=["off", "unanswered", "unreadable"],
)
async def test_an_organization_refusal_says_what_stopped_it(started, answer, reason):
    with patch(f"{_M}.background_start_refusal", AsyncMock(**answer)):
        outcome = await idle_runs.start_idle_run(_due(organization_id="org-1"), now=NOW)

    assert outcome == "skipped"
    started.schedule.assert_not_awaited()
    started.db.record_idle_skip.assert_awaited_once_with("idle-1", reason)


async def test_the_owners_usage_limit_stops_the_run(started):
    started.refusal.return_value = SimpleNamespace(
        refusal=SimpleNamespace(reason="usage limit", kind="usage")
    )

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "skipped"

    started.schedule.assert_not_awaited()
    started.db.record_idle_skip.assert_awaited_once_with("idle-1", SKIP_USAGE)


def _registry(**sessions):
    """A stand-in turn registry: chat id to a registry entry, or an error."""

    async def get_session(session_id):
        value = sessions.get(session_id)
        if isinstance(value, Exception):
            raise value
        return value

    return patch(f"{_M}.stream_registry.get_session", get_session)


async def test_a_live_turn_in_a_quiet_chat_blocks_the_run(started):
    # A long command: the chat has been quiet for hours but the turn is alive.
    due = _due(stale_in_flight_session_ids=["chat-old"])
    with _registry(**{"chat-old": SimpleNamespace(status="running")}):
        assert await idle_runs.start_idle_run(due, now=NOW) == "skipped"

    started.schedule.assert_not_awaited()
    started.db.claim_idle_instruction.assert_not_awaited()
    started.db.record_idle_skip.assert_awaited_once_with("idle-1", SKIP_BUSY)


async def test_a_lost_turn_in_a_quiet_chat_does_not_block_the_run(started):
    due = _due(stale_in_flight_session_ids=["chat-gone", "chat-done"])
    with _registry(**{"chat-done": SimpleNamespace(status="completed")}):
        assert await idle_runs.start_idle_run(due, now=NOW) == "started"

    started.schedule.assert_awaited_once()


async def test_an_unreachable_turn_registry_counts_as_busy(started):
    due = _due(stale_in_flight_session_ids=["chat-old"])
    with _registry(**{"chat-old": ConnectionError("redis down")}):
        assert await idle_runs.start_idle_run(due, now=NOW) == "skipped"

    started.schedule.assert_not_awaited()
    started.db.record_idle_skip.assert_awaited_once_with("idle-1", SKIP_BUSY)


async def test_losing_the_claim_starts_nothing(started):
    started.db.claim_idle_instruction.return_value = False

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "lost_claim"

    started.create.assert_not_awaited()
    started.schedule.assert_not_awaited()
    started.db.record_idle_skip.assert_not_awaited()


async def test_a_busy_expert_at_start_time_is_skipped(started):
    started.schedule.side_effect = ConcurrentTurnLimitError("busy")

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "skipped"

    # The claim was taken, so it is handed back, and only if it is still ours.
    started.db.release_idle_claim.assert_awaited_once_with(
        "idle-1", NOW, None, SKIP_BUSY
    )
    started.db.record_idle_skip.assert_not_awaited()
    started.db.record_idle_run_session.assert_not_awaited()
    started.delete.assert_awaited_once()


async def test_a_turn_that_started_after_the_list_was_read_blocks_the_run(started):
    started.db.expert_is_busy.return_value = True

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "skipped"

    started.db.claim_idle_instruction.assert_not_awaited()
    started.schedule.assert_not_awaited()
    started.db.record_idle_skip.assert_awaited_once_with("idle-1", SKIP_BUSY)


async def test_the_chat_is_linked_only_after_the_turn_is_dispatched(started):
    order: list[str] = []
    started.schedule.side_effect = lambda **_: order.append("schedule")
    started.db.record_idle_run_session.side_effect = lambda *_: order.append("record")

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "started"

    assert order == ["schedule", "record"]


async def test_a_failure_recording_the_chat_does_not_undo_a_dispatched_run(started):
    started.db.record_idle_run_session.side_effect = RuntimeError("db down")

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "started"

    started.db.release_idle_claim.assert_not_awaited()


async def test_an_unconfirmed_publication_keeps_the_claim(started):
    started.schedule.side_effect = TurnPublishUnconfirmed("lost confirm")

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "unconfirmed"

    started.db.release_idle_claim.assert_not_awaited()
    started.db.record_idle_run_session.assert_awaited_once_with("idle-1", "chat-1")


async def test_a_sweep_cancelled_before_dispatch_gives_the_claim_back(started):
    started.create.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await idle_runs.start_idle_run(_due(), now=NOW)

    started.db.release_idle_claim.assert_awaited_once()
    assert started.db.release_idle_claim.await_args.args[:3] == ("idle-1", NOW, None)


async def test_a_sweep_cancelled_while_publishing_keeps_the_claim(started):
    async def cancel_after_publish(**kwargs):
        kwargs["on_publishing"]()
        raise asyncio.CancelledError()

    started.schedule.side_effect = cancel_after_publish

    with pytest.raises(asyncio.CancelledError):
        await idle_runs.start_idle_run(_due(), now=NOW)

    started.db.release_idle_claim.assert_not_awaited()


async def test_a_sweep_cancelled_before_publication_gives_the_claim_back(started):
    started.schedule.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await idle_runs.start_idle_run(_due(), now=NOW)

    started.db.release_idle_claim.assert_awaited_once()


async def test_a_sweep_cancelled_during_the_claim_gives_it_back(started):
    started.db.claim_idle_instruction.side_effect = asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        await idle_runs.start_idle_run(_due(), now=NOW)

    started.db.release_idle_claim.assert_awaited_once()
    started.schedule.assert_not_awaited()


async def test_a_cancelled_claim_finishes_before_it_is_released(started):
    order: list[str] = []
    started_claim = asyncio.Event()

    async def slow_claim(*_args):
        started_claim.set()
        await asyncio.sleep(0.05)
        order.append("claimed")
        return True

    async def release(*_args):
        order.append("released")
        return True

    started.db.claim_idle_instruction.side_effect = slow_claim
    started.db.release_idle_claim.side_effect = release

    task = asyncio.create_task(idle_runs.start_idle_run(_due(), now=NOW))
    await asyncio.wait_for(started_claim.wait(), timeout=10)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=10)

    assert order == ["claimed", "released"]
    started.schedule.assert_not_awaited()


async def test_an_expert_that_went_away_runs_nothing(started):
    started.create.return_value = SimpleNamespace(
        **{**vars(_session()), "expert_id": None}
    )

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "skipped"

    started.schedule.assert_not_awaited()


async def test_an_unexpected_error_is_recorded_not_raised(started):
    started.create.side_effect = RuntimeError("boom")

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "failed"

    started.db.release_idle_claim.assert_awaited_once()


async def test_the_sweep_starts_each_due_run_and_one_failure_does_not_stop_the_rest():
    first, second, third = _due(id="a"), _due(id="b"), _due(id="c")
    db = _db(
        list_due_idle_instructions=AsyncMock(
            return_value=DueIdlePage(due=[first, second, third])
        )
    )
    outcomes = {"a": "started", "b": RuntimeError("boom"), "c": "skipped"}

    async def fake_start(due, *, now):
        outcome = outcomes[due.id]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with (
        patch(f"{_M}.experts_db", return_value=db),
        patch(f"{_M}.start_idle_run", side_effect=fake_start),
    ):
        counts = await idle_runs.run_idle_sweep(NOW)

    assert counts == {"started": 1, "failed": 1, "skipped": 1}


async def test_experts_without_idle_instructions_start_nothing():
    db = _db()
    with (
        patch(f"{_M}.experts_db", return_value=db),
        patch(f"{_M}.start_idle_run", AsyncMock()) as start,
    ):
        assert await idle_runs.run_idle_sweep(NOW) == {}

    start.assert_not_awaited()


async def test_a_sweep_that_runs_out_of_time_resumes_after_the_last_page(monkeypatch):
    monkeypatch.setattr(idle_runs, "_resume_after_id", None)
    pages = [
        DueIdlePage(due=[_due(id="a")], next_after_id="cursor-1"),
        DueIdlePage(due=[_due(id="b")], next_after_id="cursor-2"),
        DueIdlePage(due=[_due(id="c")]),
    ]
    db = _db(list_due_idle_instructions=AsyncMock(side_effect=pages))
    calls: list[str] = []

    async def fake_start(due, *, now):
        calls.append(due.id)
        if due.id == "b":
            raise asyncio.CancelledError()  # the deadline lands during page two
        return "started"

    with (
        patch(f"{_M}.experts_db", return_value=db),
        patch(f"{_M}.start_idle_run", side_effect=fake_start),
    ):
        with pytest.raises(asyncio.CancelledError):
            await idle_runs.run_idle_sweep(NOW)
        assert idle_runs._resume_after_id == "cursor-1"

        db.list_due_idle_instructions.side_effect = [DueIdlePage(due=[_due(id="c")])]
        assert await idle_runs.run_idle_sweep(NOW) == {"started": 1}

    reads = [c.args[1] for c in db.list_due_idle_instructions.await_args_list]
    assert reads == [None, "cursor-1", "cursor-1"]
    assert idle_runs._resume_after_id is None


async def test_a_cancelled_sweep_resumes_after_the_last_finished_run(monkeypatch):
    monkeypatch.setattr(idle_runs, "_resume_after_id", None)
    db = _db(
        list_due_idle_instructions=AsyncMock(
            return_value=DueIdlePage(
                due=[_due(id="a"), _due(id="b")], next_after_id="cursor-1"
            )
        )
    )

    async def fake_start(due, *, now):
        if due.id == "b":
            raise asyncio.CancelledError()
        return "started"

    with (
        patch(f"{_M}.experts_db", return_value=db),
        patch(f"{_M}.start_idle_run", side_effect=fake_start),
    ):
        with pytest.raises(asyncio.CancelledError):
            await idle_runs.run_idle_sweep(NOW)

    assert idle_runs._resume_after_id == "a"


async def test_a_run_without_permission_cannot_reach_connected_services(started):
    await idle_runs.start_idle_run(_due(), now=NOW)

    allowed = _allowed(started)
    assert {"web_search", "read_workspace_file", "write_workspace_file"} <= allowed
    assert allowed.isdisjoint(
        {
            "run_agent",
            "bash_exec",
            "post_to_chat_platform",
            "run_block",
            "run_mcp_tool",
            "message_session",
            "resume_schedule",
            "share_run",
            "browser_act",
            "delete_schedule",
            "schedule_routine",
        }
    )


async def test_a_permitted_run_may_reach_connected_services(started):
    await idle_runs.start_idle_run(_due(use_connected_services=True), now=NOW)

    allowed = _allowed(started)
    assert {"run_agent", "bash_exec", "post_to_chat_platform", "share_run"} <= allowed
    # Never, whatever the owner granted: these outlast the run or leave its filter.
    assert allowed.isdisjoint(
        {"schedule_routine", "resume_schedule", "message_session"}
    )


def _allowed(started) -> frozenset[str]:
    permissions = started.schedule.await_args.kwargs["permissions"]
    return permissions.effective_allowed_tools(ALL_TOOL_NAMES)


@pytest.mark.parametrize(
    "kind,reason",
    [
        ("usage", SKIP_USAGE),
        ("plan_ended", SKIP_PLAN),
        ("no_plan", SKIP_PLAN),
        ("codex_access", SKIP_CONNECTION),
        ("banned", SKIP_REFUSED),
        ("outage", SKIP_REFUSED),
    ],
)
async def test_a_refused_turn_says_what_refused_it(started, kind, reason):
    started.refusal.return_value = SimpleNamespace(
        refusal=SimpleNamespace(reason="x", kind=kind)
    )

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "skipped"

    started.db.record_idle_skip.assert_awaited_once_with("idle-1", reason)


async def test_a_spend_limit_is_named_whatever_its_wording(started):
    started.budget.side_effect = ExpertRunPausedError(
        "The team has used its weekly credits.", "expert-1", spend_limit=True
    )

    assert await idle_runs.start_idle_run(_due(), now=NOW) == "skipped"

    started.db.record_idle_skip.assert_awaited_once_with("idle-1", SKIP_BUDGET)


async def test_listing_leaves_time_to_start_what_it_found(started):
    await idle_runs.run_idle_sweep(now=NOW)

    listed = started.db.list_due_idle_instructions.await_args.kwargs
    assert listed["budget_seconds"] <= 35
