from unittest.mock import patch

import pytest
from pydantic import SecretStr

from backend.blocks.stagehand.blocks import (
    StagehandActBlock,
    StagehandExtractBlock,
    StagehandObserveBlock,
    StagehandRecommendedLLMModel,
)
from backend.data.execution import ExecutionContext
from backend.data.model import APIKeyCredentials

# Anthropic retires this model on 2026-11-30; it left Stagehand's list.
SONNET_4_5 = "claude-sonnet-4-5-20250929"

# Models Stagehand's list offered whose provider shuts them down, the model a
# node saved on each runs on, and the name Stagehand is sent.
RETIRED = [
    (
        SONNET_4_5,
        StagehandRecommendedLLMModel.CLAUDE_4_6_SONNET,
        "anthropic/claude-sonnet-4-6",
    ),
    # OpenAI shuts both down on 2027-01-14.
    (
        "gpt-4.1-2025-04-14",
        StagehandRecommendedLLMModel.GPT6_1_TERRA,
        "openai/gpt-6.1-terra",
    ),
    (
        "gpt-4.1-mini-2025-04-14",
        StagehandRecommendedLLMModel.GPT6_LUNA,
        "openai/gpt-6-luna",
    ),
]

STAGEHAND_CREDENTIALS = APIKeyCredentials(
    provider="stagehand", api_key=SecretStr("stagehand-key"), title="Stagehand"
)
ANTHROPIC_CREDENTIALS = APIKeyCredentials(
    provider="anthropic", api_key=SecretStr("anthropic-key"), title="Anthropic"
)
OPENAI_CREDENTIALS = APIKeyCredentials(
    provider="openai", api_key=SecretStr("openai-key"), title="OpenAI"
)


def model_credentials(model: str) -> APIKeyCredentials:
    return ANTHROPIC_CREDENTIALS if model.startswith("claude") else OPENAI_CREDENTIALS


def saved_inputs(block: type, model: str) -> dict:
    """A Stagehand node's stored inputs, as the executor passes them in."""
    data = {
        "stagehand_credentials": {
            "provider": "stagehand",
            "id": STAGEHAND_CREDENTIALS.id,
            "type": "api_key",
            "title": "Stagehand",
        },
        "browserbase_project_id": "project",
        "model": model,
        "model_credentials": {
            "provider": model_credentials(model).provider,
            "id": model_credentials(model).id,
            "type": "api_key",
            "title": model_credentials(model).title,
        },
        "url": "https://example.com",
    }
    if block is StagehandActBlock:
        return {**data, "action": ["click the first link"]}
    return {**data, "instruction": "find the first link"}


@pytest.mark.parametrize("retired", [retired for retired, _, _ in RETIRED])
@pytest.mark.parametrize(
    "block", [StagehandObserveBlock, StagehandActBlock, StagehandExtractBlock]
)
def test_a_node_saved_on_a_retired_model_passes_input_validation(
    block: type, retired: str
):
    """The executor checks a node's inputs against the JSON schema before the
    ``model`` field resolves them, and the schema no longer lists the retired
    model. The check reads the saved value as its replacement, on a copy."""
    data = saved_inputs(block, retired)

    assert block.Input.validate_data(data) is None
    assert data["model"] == retired


def test_a_model_stagehand_never_offered_is_still_refused():
    data = saved_inputs(StagehandObserveBlock, "gpt-5-2025-08-07")

    assert StagehandObserveBlock.Input.validate_data(data) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("retired, replacement, stagehand_name", RETIRED)
async def test_a_node_saved_on_a_retired_model_runs_on_its_replacement(
    retired: str,
    replacement: StagehandRecommendedLLMModel,
    stagehand_name: str,
):
    """Through the real execute path: input validation, then the input model,
    which resolves the saved value to its replacement."""
    block = StagehandObserveBlock()
    models: list[StagehandRecommendedLLMModel] = []

    async def run(input_data, **kwargs):
        models.append(input_data.model)
        yield "selector", "//a[1]"

    with patch.object(block, "run", run):
        outputs = [
            output
            async for output in block.execute(
                saved_inputs(StagehandObserveBlock, retired),
                execution_context=ExecutionContext(user_id="user"),
                stagehand_credentials=STAGEHAND_CREDENTIALS,
                model_credentials=model_credentials(retired),
            )
        ]

    assert outputs == [("selector", "//a[1]")]
    assert models == [replacement]
    assert models[0].provider_name == stagehand_name


@pytest.mark.parametrize("retired", [retired for retired, _, _ in RETIRED])
def test_the_model_list_no_longer_offers_a_retired_model(retired: str):
    assert retired not in {model.value for model in StagehandRecommendedLLMModel}
