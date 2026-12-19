"""A chat set to an LLM endpoint runs on baseline, or on the SDK engine for Local PC."""

import pytest

from backend.copilot.executor.processor_onboarding_interview_test import (  # noqa: F401  (autouse fixture: no real trial lookup)
    no_trial_attribution,
)
from backend.copilot.executor.processor_onboarding_interview_test import (
    _answered,
    _interview,
    _Turn,
)
from backend.copilot.model import LocalExecutionTargetMetadata


def _chat_on_endpoint(endpoint_id: str | None, local: bool = False):
    session = _interview(*_answered(2))
    if local:
        session.metadata.execution_target = LocalExecutionTargetMetadata(
            machine_id="m",
            directory_ref="d",
            allowed_root="/tmp",
            root_fingerprint="0" * 64,
            root_grant="g",
        )
    session.metadata.kind = "normal"
    session.metadata.llm_endpoint_id = endpoint_id
    session.metadata.llm_endpoint_model = "llama3.1" if endpoint_id else None
    turn = _Turn(session)
    turn.refusal.return_value = None
    return turn


@pytest.mark.asyncio
async def test_a_chat_on_an_endpoint_runs_on_baseline_whatever_the_engine_flags_say():
    turn = _chat_on_endpoint("ollama")

    await turn.run()

    turn.baseline.assert_called_once()
    turn.sdk.assert_not_called()
    turn.use_sdk.assert_not_called()


@pytest.mark.asyncio
async def test_a_chat_without_an_endpoint_still_follows_the_engine_flags():
    turn = _chat_on_endpoint(None)

    await turn.run()

    turn.use_sdk.assert_called_once()
    turn.sdk.assert_called_once()
    turn.baseline.assert_not_called()


@pytest.mark.asyncio
async def test_a_local_pc_chat_on_an_endpoint_runs_on_the_sdk_engine():
    turn = _chat_on_endpoint("ollama", local=True)

    await turn.run()

    turn.sdk.assert_called_once()
    turn.baseline.assert_not_called()
