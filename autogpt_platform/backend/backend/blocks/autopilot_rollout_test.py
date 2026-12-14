"""The organization rollout's start gate stops work that starts with nobody
watching: a schedule firing, a trigger's run, a scheduled Otto turn or a
follow-up. A turn the AutoPilot block starts belongs to a run already under
way, which finishes as a request already past the gate does, so it never
asks: in a team org switched off for its user, it still completes."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.blocks.autopilot import AutoPilotBlock
from backend.copilot.sdk.session_waiter import SessionResult
from backend.data.execution import ExecutionContext

# Every read of the rollout a start could make, the gate's and a request's.
_ROLLOUT_READS = (
    "backend.api.org_rollout.background_start_refusal",
    "backend.api.org_rollout.org_collaboration_answer",
    "backend.api.org_rollout.org_collaboration_enabled",
    "backend.api.features.orgs.rollout.org_collaboration_answer",
    "backend.api.features.orgs.rollout.org_collaboration_enabled",
)


@pytest.fixture
def rollout_asked(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Organizations off for everyone, and any read of the rollout fails the
    turn that made it."""
    asked = AsyncMock(
        side_effect=AssertionError("a turn inside a running run asked the rollout")
    )
    for read in _ROLLOUT_READS:
        monkeypatch.setattr(read, asked)
    return asked


async def test_a_block_turn_in_a_switched_off_orgs_running_run_completes(
    rollout_asked: AsyncMock, monkeypatch: pytest.MonkeyPatch
):
    """The run's user is still a member there; only the rollout says no. The
    block opens its session, its turn runs through the copilot queue, and
    the block answers, the rollout never read."""
    monkeypatch.setattr(
        "backend.blocks.autopilot.credit_db",
        lambda: SimpleNamespace(has_live_resource_access=AsyncMock(return_value=True)),
    )
    turn = AsyncMock(
        return_value=("completed", SessionResult(response_text="On track for Friday"))
    )
    monkeypatch.setattr(
        "backend.copilot.sdk.session_waiter.run_copilot_turn_via_queue", turn
    )
    block = AutoPilotBlock()
    block.create_session = AsyncMock(return_value="session-in-the-org")
    context = ExecutionContext(
        user_id="member-1",
        graph_id="graph-1",
        graph_exec_id="run-1",
        graph_version=1,
        node_id="node-1",
        node_exec_id="node-run-1",
        organization_id="team-org",
        team_id="team",
    )

    outputs = {
        name: value
        async for name, value in block.run(
            block.Input(prompt="How is the launch going?", max_recursion_depth=3),
            execution_context=context,
        )
    }

    assert {
        "response": outputs.get("response"),
        "error": outputs.get("error"),
        "session": outputs.get("session_id"),
    } == {
        "response": "On track for Friday",
        "error": None,
        "session": "session-in-the-org",
    }
    turn.assert_awaited_once()
    rollout_asked.assert_not_awaited()
