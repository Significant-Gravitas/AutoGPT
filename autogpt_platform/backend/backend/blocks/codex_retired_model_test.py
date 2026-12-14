from unittest.mock import patch

import pytest

from backend.blocks.codex import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    CodeGenerationBlock,
    CodexCallResult,
    CodexModel,
    CodexReasoningEffort,
)
from backend.copilot.tools.helpers import _pre_run_charge
from backend.data.execution import ExecutionContext
from backend.data.graph import Node
from backend.executor.utils import block_usage_cost, validate_exec
from backend.integrations.credentials_store import openai_credentials

# OpenAI shut gpt-5.1-codex down on 2026-07-23 and shuts gpt-5.3-codex down on
# 2027-04-01; both left the Codex block's list for gpt-6.2-sol.
RETIRED = ["gpt-5.1-codex", "gpt-5.3-codex"]

PLATFORM_OPENAI_KEY = {
    "provider": openai_credentials.provider,
    "id": openai_credentials.id,
    "type": openai_credentials.type,
    "title": openai_credentials.title,
}


def saved_inputs(model: str, credentials: dict = TEST_CREDENTIALS_INPUT) -> dict:
    """A Codex node's stored inputs, as the executor passes them in."""
    return {
        "prompt": "Write a function that reverses a list.",
        "model": model,
        "credentials": credentials,
    }


@pytest.mark.parametrize("retired", RETIRED)
def test_the_codex_block_no_longer_offers_a_retired_model(retired: str):
    schema = CodeGenerationBlock.Input.jsonschema()["properties"]["model"]

    assert retired not in {model.value for model in CodexModel}
    assert retired not in schema["enum"]
    assert schema["default"] == "gpt-6.2-sol"


@pytest.mark.asyncio
@pytest.mark.parametrize("retired", RETIRED)
async def test_a_node_saved_on_a_retired_model_validates_and_runs_on_gpt_6_2_sol(
    retired: str,
):
    """The block's JSON schema no longer lists the saved value, so the input
    check reads it as gpt-6.2-sol, on a copy, and the ``model`` field
    resolves it the same way. A model the block never offered is still
    refused."""
    data = saved_inputs(retired)
    block = CodeGenerationBlock()
    models: list[CodexModel] = []

    async def call_codex(*, model: CodexModel, **_kwargs) -> CodexCallResult:
        models.append(model)
        return CodexCallResult(response="done", reasoning="", response_id="r-1")

    with patch.object(block, "call_codex", call_codex):
        outputs = [
            output
            async for output in block.execute(
                data,
                execution_context=ExecutionContext(user_id="user"),
                credentials=TEST_CREDENTIALS,
            )
        ]

    assert CodeGenerationBlock.Input.validate_data(data) is None
    assert data["model"] == retired
    assert models == [CodexModel.GPT6_2_SOL]
    assert ("response", "done") in outputs
    assert CodeGenerationBlock.Input.validate_data(saved_inputs("gpt-6.1-sol"))


@pytest.mark.parametrize("retired", RETIRED)
def test_a_node_saved_on_a_retired_model_is_billed_as_gpt_6_2_sol(retired: str):
    """The executor queues the node's input coerced through its schema, so
    the charge matches gpt-6.2-sol's cost entry, not none at all."""
    block = CodeGenerationBlock()
    node = Node(
        block_id=block.id,
        input_default=saved_inputs(retired, credentials=PLATFORM_OPENAI_KEY),
    )

    queued, error = validate_exec(node, {}, resolve_input=False)

    assert queued is not None, error
    assert queued["model"] == CodexModel.GPT6_2_SOL
    _, cost_filter = block_usage_cost(block, queued)
    assert cost_filter["model"] == CodexModel.GPT6_2_SOL


@pytest.mark.parametrize("retired", RETIRED)
def test_a_raw_saved_retired_model_is_priced_as_gpt_6_2_sol(retired: str):
    """The gate's run estimate (``graph_cost_credits``) and the expert spend
    check (``check_spend_approval``) price a node's input before its schema
    reads the value, so the retired value needs a cost entry of its own, or
    the run is priced at nothing and skips the spend check."""
    block = CodeGenerationBlock()
    raw = saved_inputs(retired, credentials=PLATFORM_OPENAI_KEY)
    current = saved_inputs("gpt-6.2-sol", credentials=PLATFORM_OPENAI_KEY)

    cost, cost_filter = block_usage_cost(block, raw)

    # Pricing coerces the input as the run does, so this is the model that runs.
    assert cost_filter["model"] == CodexModel.GPT6_2_SOL
    assert cost == block_usage_cost(block, current)[0]
    assert _pre_run_charge(block, raw)[0] == _pre_run_charge(block, current)[0] > 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, effort, sent",
    [
        # gpt-6.2-sol refuses "none": it is sent its least effort.
        (CodexModel.GPT6_2_SOL, CodexReasoningEffort.NONE, {"effort": "low"}),
        (CodexModel.GPT6_2_SOL, CodexReasoningEffort.HIGH, {"effort": "high"}),
        # Elsewhere "none" leaves the reasoning config out, as before.
        (CodexModel.GPT5_6_SOL, CodexReasoningEffort.NONE, None),
    ],
)
async def test_the_reasoning_effort_sent_to_openai(
    model: CodexModel, effort: CodexReasoningEffort, sent: dict | None
):
    requests: list[dict] = []

    class Responses:
        async def create(self, **kwargs):
            requests.append(kwargs)
            raise RuntimeError("stop after the request")

    class Client:
        def __init__(self, **_kwargs):
            self.responses = Responses()

    with patch("backend.blocks.codex.AsyncOpenAI", Client):
        with pytest.raises(RuntimeError, match="stop after the request"):
            await CodeGenerationBlock().call_codex(
                credentials=TEST_CREDENTIALS,
                model=model,
                prompt="Reverse a list.",
                system_prompt="",
                max_output_tokens=256,
                reasoning_effort=effort,
            )

    assert requests[0]["model"] == model.value
    assert requests[0].get("reasoning") == sent
