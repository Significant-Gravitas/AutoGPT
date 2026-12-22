"""Background subtask handoff and continuation regressions."""

import asyncio
import logging
import threading
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot import background_execution
from backend.copilot.background_execution import background_timeout
from backend.copilot.executor.processor import CoPilotProcessor
from backend.copilot.executor.utils import CoPilotExecutionEntry, CoPilotLogMetadata
from backend.copilot.tools.run_sub_session import RunSubSessionTool
from backend.copilot.tree import TreeRefusal, TurnEnvelope


def test_background_delivery_is_explicitly_opt_in():
    parameters = RunSubSessionTool().parameters
    assert parameters["properties"]["background"]["default"] is False
    assert "background" not in parameters["required"]


@pytest.mark.asyncio
async def test_worker_enforces_an_inherited_deadline_even_during_silent_work():
    entry = CoPilotExecutionEntry(
        session_id="child",
        user_id="owner",
        turn_id="turn",
        message="work",
        message_metadata={
            "background_task_id": "task",
            "background_task_stage": "child",
        },
        envelope=TurnEnvelope(
            tree_id="tree",
            depth=1,
            deadline_at=datetime.now(UTC) + timedelta(milliseconds=25),
        ),
    )
    cancelled = asyncio.Event()

    async def silent_work(*_args, **_kwargs):
        try:
            await asyncio.sleep(0.3)
            pytest.fail("The worker ran beyond the inherited deadline")
        finally:
            cancelled.set()

    with (
        patch(
            "backend.copilot.executor.processor.claim_background_execution",
            AsyncMock(return_value=True),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.publish_chunk",
            silent_work,
        ),
        patch(
            "backend.copilot.executor.processor.finish_background_execution",
            AsyncMock(),
        ),
        patch(
            "backend.copilot.executor.processor.stream_registry.mark_session_completed",
            AsyncMock(),
        ),
        patch(
            "backend.copilot.executor.processor.close_browser_daemon",
            AsyncMock(return_value=False),
        ),
    ):
        assert await CoPilotProcessor()._execute_async(
            entry,
            threading.Event(),
            MagicMock(),
            CoPilotLogMetadata(logging.getLogger("test")),
        )
    assert cancelled.is_set()


def test_background_work_keeps_no_clock_of_its_own_and_foreground_is_unchanged():
    entry = CoPilotExecutionEntry(session_id="session", user_id="owner", message="work")
    assert background_timeout(entry) is None
    entry.message_metadata = {"background_task_id": "task"}
    assert background_timeout(entry) is None
    # Only a deadline the launching turn already had is enforced.
    entry.envelope = TurnEnvelope(
        tree_id="tree", depth=1, deadline_at=datetime.now(UTC) + timedelta(seconds=30)
    )
    timeout = background_timeout(entry)
    assert timeout is not None and 0 < timeout <= 30


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [TreeRefusal("Budget used up."), ValueError()])
async def test_admission_failure_closes_the_stream_even_if_finalization_fails(
    monkeypatch: pytest.MonkeyPatch, error: Exception
):
    entry = CoPilotExecutionEntry(
        session_id="child",
        user_id="owner",
        turn_id="turn",
        message="work",
        message_metadata={
            "background_task_id": "task",
            "background_task_stage": "child",
        },
        envelope=TurnEnvelope(
            tree_id="tree",
            depth=1,
            deadline_at=datetime.now(UTC) + timedelta(minutes=1),
        ),
    )
    monkeypatch.setattr(
        background_execution,
        "background_task_db",
        lambda: MagicMock(claim_background_turn=AsyncMock(return_value=True)),
    )
    monkeypatch.setattr(background_execution, "reopen_closed_tree", AsyncMock())
    monkeypatch.setattr(
        background_execution, "readmit_turn", AsyncMock(side_effect=error)
    )
    finish = AsyncMock(side_effect=RuntimeError("Database unavailable"))
    monkeypatch.setattr(background_execution, "finish_background_execution", finish)
    completed = AsyncMock()
    monkeypatch.setattr(
        background_execution.stream_registry, "mark_session_completed", completed
    )

    with pytest.raises(type(error)) as raised:
        await background_execution.claim_background_execution(entry)

    assert raised.value is error
    message = str(error) or type(error).__name__
    finish.assert_awaited_once_with(entry, message)
    completed.assert_awaited_once_with("child", error_message=message, turn_id="turn")


@pytest.mark.asyncio
async def test_a_pickup_another_worker_claimed_says_so_before_its_cleanup(
    monkeypatch,
):
    """The caller learns the turn is another worker's before the cleanup
    runs, so a cleanup that raises can't pass for this worker's failure."""
    entry = CoPilotExecutionEntry(
        session_id="child",
        user_id="owner",
        turn_id="turn",
        message="work",
        message_metadata={
            "background_task_id": "task",
            "background_task_stage": "child",
        },
        envelope=TurnEnvelope(
            tree_id="tree",
            depth=1,
            deadline_at=datetime.now(UTC) + timedelta(minutes=1),
        ),
    )
    monkeypatch.setattr(
        background_execution,
        "background_task_db",
        lambda: MagicMock(claim_background_turn=AsyncMock(return_value=False)),
    )
    told: list[str] = []
    cleanup_error = ConnectionError("database unavailable")

    async def cleanup(*_args):
        told.append("cleanup")
        raise cleanup_error

    monkeypatch.setattr(
        background_execution, "_close_unstarted_background_turn", cleanup
    )

    with pytest.raises(ConnectionError) as raised:
        await background_execution.claim_background_execution(
            entry, on_claimed_elsewhere=lambda: told.append("claimed elsewhere")
        )

    assert raised.value is cleanup_error
    assert told == ["claimed elsewhere", "cleanup"]


def _scoped_task(child_scope=None):
    from types import SimpleNamespace

    from backend.copilot.background_task import BackgroundChildScope

    return SimpleNamespace(
        user_id="alice",
        context=SimpleNamespace(
            organization_id="org-a",
            team_id=None,
            expert_id="expert-a",
            child_scope=(
                BackgroundChildScope(
                    organization_id="org-b", team_id=None, expert_id="expert-b"
                )
                if child_scope
                else None
            ),
        ),
    )


def _chat(org, expert):
    from types import SimpleNamespace

    return SimpleNamespace(
        userId="alice", organizationId=org, teamId=None, expertId=expert
    )


def test_a_delegated_child_is_checked_in_the_teammates_scope():
    from backend.copilot.background_task_db import _matches_scope

    task = _scoped_task(child_scope=True)
    assert _matches_scope(_chat("org-b", "expert-b"), task, child=True)
    # The launching chat is still the parent's scope.
    assert _matches_scope(_chat("org-a", "expert-a"), task)
    assert not _matches_scope(_chat("org-b", "expert-b"), task)
    assert not _matches_scope(_chat("org-a", "expert-a"), task, child=True)


def test_a_child_without_its_own_scope_stays_in_the_parents():
    from backend.copilot.background_task_db import _matches_scope

    task = _scoped_task()
    assert _matches_scope(_chat("org-a", "expert-a"), task, child=True)
    assert not _matches_scope(_chat("org-b", "expert-b"), task, child=True)


@pytest.mark.asyncio
async def test_parent_pins_stay_on_the_task_context():
    from backend.copilot import background_subtasks

    turn_pin = background_subtasks.CredentialPin(id="turn-cred")
    with (
        patch.object(
            background_subtasks,
            "selected_credentials",
            AsyncMock(return_value={"github": "parent-cred"}),
        ),
        patch.object(
            background_subtasks,
            "turn_credential_pins",
            return_value={"slack": turn_pin},
        ),
    ):
        pins = await background_subtasks._inherited_credential_pins("parent")
    assert pins["github"].id == "parent-cred"
    assert pins["slack"] == turn_pin


def test_delegated_child_metadata_omits_pins_followup_keeps_them():
    from backend.copilot.background_task import (
        BackgroundChildScope,
        BackgroundContext,
        BackgroundTask,
        task_metadata,
    )
    from backend.copilot.credential_selection import CredentialPin
    from backend.copilot.tree import TurnEnvelope
    from backend.copilot.trial_cost_context import TrialCostContext

    envelope = TurnEnvelope(tree_id="tree")
    task = BackgroundTask(
        id="task-1",
        user_id="u",
        parent_session_id="parent",
        child_session_id="child",
        launch_turn_id="launch",
        child_turn_id="child-turn",
        context=BackgroundContext(
            envelope=envelope,
            child_envelope=envelope,
            cost_context=TrialCostContext(user_id="u", trial_id=None),
            llm_auth_provider="platform",
            credential_pins={"github": CredentialPin(id="account-a")},
            child_scope=BackgroundChildScope(expert_id="teammate"),
        ),
    )
    child = task_metadata(task, "child", envelope)
    followup = task_metadata(task, "followup", envelope)
    assert child["credential_pins"] == {}
    assert followup["credential_pins"]["github"]["id"] == "account-a"


def test_completion_wake_names_the_background_task():
    from backend.copilot.background_delivery import continuation_message
    from backend.copilot.background_task import BackgroundTask

    task = BackgroundTask.model_construct(
        id="task-a",
        child_session_id="child-1",
        outcome="completed",
    )
    message = continuation_message(task)
    assert 'background_task_id="task-a"' in message
    assert 'sub_session_id="child-1"' in message


@pytest.mark.asyncio
async def test_a_resumed_thread_survives_a_failed_background_launch():
    from backend.copilot import background_subtasks
    from backend.copilot.context import set_current_turn_id, set_execution_context
    from backend.copilot.tool_call_context import tool_call_context
    from backend.copilot.trial_cost_context import TrialCostContext

    parent = MagicMock(
        session_id="parent",
        expert_id="expert-a",
        organization_id=None,
        team_id=None,
    )
    parent.metadata.llm_auth_provider = "platform"
    parent.metadata.llm_credential_id = None
    child = MagicMock(
        session_id="kept-thread",
        user_id="alice",
        expert_id="expert-b",
        organization_id=None,
        team_id=None,
    )
    deleted = AsyncMock()
    store = MagicMock(
        get_background_task=AsyncMock(return_value=None),
        create_background_task=AsyncMock(side_effect=RuntimeError("insert failed")),
    )
    set_execution_context(
        "alice",
        parent,
        envelope=TurnEnvelope(tree_id="tree", depth=0),
    )
    set_current_turn_id("tree")

    with (
        patch.object(
            background_subtasks, "is_feature_enabled", AsyncMock(return_value=True)
        ),
        patch.object(
            background_subtasks, "count_inflight_turns", AsyncMock(return_value=0)
        ),
        patch.object(background_subtasks, "admit_turn", AsyncMock()),
        patch.object(background_subtasks, "release_turn", AsyncMock()),
        patch.object(
            background_subtasks,
            "capture_org_cost_context",
            AsyncMock(return_value=TrialCostContext(user_id="alice", trial_id=None)),
        ),
        patch.object(
            background_subtasks,
            "_inherited_credential_pins",
            AsyncMock(return_value={}),
        ),
        patch.object(background_subtasks, "is_turn_impersonated", return_value=False),
        patch.object(background_subtasks, "delete_chat_session", deleted),
        patch.object(background_subtasks, "background_task_db", lambda: store),
        patch.object(
            background_subtasks,
            "_get_session_lock",
            MagicMock(return_value=AsyncMock()),
        ),
        tool_call_context("launch"),
    ):
        background_subtasks._get_session_lock.return_value.__aenter__ = AsyncMock(
            return_value=True
        )
        background_subtasks._get_session_lock.return_value.__aexit__ = AsyncMock(
            return_value=False
        )
        with pytest.raises(RuntimeError, match="insert failed"):
            await background_subtasks.start_background_subtask(
                "alice",
                parent,
                "Find the answer",
                open_delegated_child=AsyncMock(return_value=child),
                discard_child_on_failure=False,
            )

    deleted.assert_not_awaited()
