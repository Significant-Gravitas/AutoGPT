"""The organization rollout's start gate stops work that starts with nobody
watching: a schedule firing, a trigger's run, a scheduled Otto turn or a
follow-up. A turn the AutoPilot block starts belongs to a run already under
way, which finishes as a request already past the gate does, so it never
asks: in a team org switched off for its user, it still completes."""

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api import org_rollout
from backend.api.features.orgs import rollout
from backend.blocks.autopilot import AutoPilotBlock
from backend.copilot.sdk.session_waiter import SessionResult
from backend.data.execution import ExecutionContext
from backend.util import feature_flag


@pytest.fixture
def rollout_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Organizations off for everyone, and every read the start gate makes
    failing the turn that made it, recorded. Patched where the gate's own
    functions look each one up when they run, so a caller that imported the
    gate by name is caught as well."""
    reads: list[str] = []

    def tripwire(what: str):
        def read(*_args, **_kwargs):
            reads.append(what)
            raise AssertionError(f"a turn inside a running run read {what}")

        return read

    monkeypatch.setattr(org_rollout, "orgs_db", tripwire("the personal scope"))
    monkeypatch.setattr(
        rollout, "has_org_access", AsyncMock(side_effect=tripwire("the grants"))
    )
    monkeypatch.setattr(
        feature_flag,
        "_evaluate_flag_value",
        AsyncMock(side_effect=tripwire("the flag")),
    )
    return reads


async def test_a_block_turn_in_a_switched_off_orgs_running_run_completes(
    rollout_reads: list[str], monkeypatch: pytest.MonkeyPatch
):
    """The run's user is still a member there; only the rollout says no. The
    block opens its session, and its turn goes through the delegated-turn
    waiter as any turn does, up to the queue; the block answers, the
    rollout never read."""
    user_id = f"member-{uuid.uuid4().hex[:8]}"
    allowed = SimpleNamespace(has_live_resource_access=AsyncMock(return_value=True))
    monkeypatch.setattr("backend.blocks.autopilot.credit_db", lambda: allowed)
    monkeypatch.setattr("backend.copilot.sdk.session_waiter.credit_db", lambda: allowed)
    # A turn that fails is queued for recovery; here it ends the test at once,
    # so a gate's refusal fails it rather than waiting on recovery's calls.
    monkeypatch.setattr(
        "backend.blocks.autopilot._enqueue_for_recovery", AsyncMock(return_value=None)
    )
    session = MagicMock(organization_id="team-org", team_id="team")
    session.metadata.llm_auth_provider = "platform"
    session.metadata.llm_credential_id = None
    session.metadata.delegated_by_session_id = None
    scheduled = AsyncMock()
    answered = AsyncMock(
        return_value=("completed", SessionResult(response_text="On track for Friday"))
    )
    block = AutoPilotBlock()
    block.create_session = AsyncMock(return_value="session-in-the-org")
    context = ExecutionContext(
        user_id=user_id,
        graph_id="graph-1",
        graph_exec_id="run-1",
        graph_version=1,
        node_id="node-1",
        node_exec_id="node-run-1",
        organization_id="team-org",
        team_id="team",
    )

    with (
        patch(
            "backend.copilot.sdk.session_waiter.get_chat_session",
            new=AsyncMock(return_value=session),
        ),
        patch(
            "backend.copilot.sdk.session_waiter.chat_db",
            return_value=MagicMock(
                get_chat_session_status=AsyncMock(return_value="idle")
            ),
        ),
        patch(
            "backend.copilot.sdk.session_waiter.is_turn_in_flight",
            new=AsyncMock(return_value=False),
        ),
        patch("backend.copilot.sdk.session_waiter.schedule_turn", new=scheduled),
        patch(
            "backend.copilot.sdk.session_waiter.wait_for_session_result",
            new=answered,
        ),
    ):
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
        "scheduled": scheduled.await_count,
        "rollout read": rollout_reads,
    } == {
        "response": "On track for Friday",
        "error": None,
        "scheduled": 1,
        "rollout read": [],
    }
