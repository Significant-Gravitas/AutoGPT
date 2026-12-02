from datetime import date
from unittest.mock import patch

import pytest
from pydantic import SecretStr

from backend.blocks.stagehand.blocks import (
    _RETIRING_MODELS,
    StagehandActBlock,
    StagehandExtractBlock,
    StagehandObserveBlock,
    StagehandRecommendedLLMModel,
)
from backend.data.execution import ExecutionContext
from backend.data.llm_registry.catalog import get_catalog
from backend.data.model import APIKeyCredentials

# Anthropic retires this model on 2026-11-30; it left Stagehand's list.
SONNET_4_5 = "claude-sonnet-4-5-20250929"

# OpenAI shuts these down on 2027-01-14. Stagehand's list keeps them until
# then.
GPT_4_1 = "gpt-4.1-2025-04-14"
GPT_4_1_MINI = "gpt-4.1-mini-2025-04-14"
OPENAI_SHUTDOWN = date(2027, 1, 14)
THE_DAY_BEFORE = date(2027, 1, 13)

SAVED_ON_A_RETIRING_OR_RETIRED_MODEL = [SONNET_4_5, GPT_4_1, GPT_4_1_MINI]

# A node's saved model, the day it runs, the model it runs on, and the name
# Stagehand is sent.
RUNS = [
    (
        SONNET_4_5,
        THE_DAY_BEFORE,
        StagehandRecommendedLLMModel.CLAUDE_4_6_SONNET,
        "anthropic/claude-sonnet-4-6",
    ),
    (
        GPT_4_1,
        THE_DAY_BEFORE,
        StagehandRecommendedLLMModel.GPT41,
        "openai/gpt-4.1-2025-04-14",
    ),
    (
        GPT_4_1,
        OPENAI_SHUTDOWN,
        StagehandRecommendedLLMModel.GPT6_1_TERRA,
        "openai/gpt-6.1-terra",
    ),
    (
        GPT_4_1_MINI,
        THE_DAY_BEFORE,
        StagehandRecommendedLLMModel.GPT41_MINI,
        "openai/gpt-4.1-mini-2025-04-14",
    ),
    (
        GPT_4_1_MINI,
        OPENAI_SHUTDOWN,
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


@pytest.mark.parametrize("saved", SAVED_ON_A_RETIRING_OR_RETIRED_MODEL)
@pytest.mark.parametrize(
    "block", [StagehandObserveBlock, StagehandActBlock, StagehandExtractBlock]
)
def test_a_node_saved_on_a_retiring_or_retired_model_passes_input_validation(
    block: type, saved: str
):
    """The executor checks a node's inputs against the JSON schema before the
    ``model`` field resolves them. The schema no longer lists Sonnet 4.5, so
    the check reads it as its replacement, on a copy."""
    data = saved_inputs(block, saved)

    assert block.Input.validate_data(data) is None
    assert data["model"] == saved


def test_a_model_stagehand_never_offered_is_still_refused():
    data = saved_inputs(StagehandObserveBlock, "gpt-5-2025-08-07")

    assert StagehandObserveBlock.Input.validate_data(data) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("saved, today, runs_on, stagehand_name", RUNS)
async def test_a_node_saved_on_a_retiring_or_retired_model_runs_on_the_right_model(
    saved: str,
    today: date,
    runs_on: StagehandRecommendedLLMModel,
    stagehand_name: str,
):
    """Through the real execute path: input validation, then the input model.
    A retired model runs on its replacement at once; a GPT-4.1 model runs as
    saved until OpenAI shuts it down, and on its replacement from that day."""
    block = StagehandObserveBlock()
    models: list[StagehandRecommendedLLMModel] = []

    async def run(input_data, **kwargs):
        models.append(input_data.model)
        yield "selector", "//a[1]"

    with (
        patch.object(block, "run", run),
        patch("backend.blocks.stagehand.blocks._today", return_value=today),
    ):
        outputs = [
            output
            async for output in block.execute(
                saved_inputs(StagehandObserveBlock, saved),
                execution_context=ExecutionContext(user_id="user"),
                stagehand_credentials=STAGEHAND_CREDENTIALS,
                model_credentials=model_credentials(saved),
            )
        ]

    assert outputs == [("selector", "//a[1]")]
    assert models == [runs_on]
    assert models[0].provider_name == stagehand_name


def offered_models() -> list[str]:
    return StagehandObserveBlock.Input.jsonschema()["properties"]["model"]["enum"]


def test_the_model_list_no_longer_offers_claude_sonnet_4_5():
    assert SONNET_4_5 not in offered_models()


@pytest.mark.parametrize("retiring", [GPT_4_1, GPT_4_1_MINI])
def test_the_model_list_keeps_gpt_4_1_until_openai_shuts_it_down(retiring: str):
    """Otto's workflow fixer swaps a model the list lacks for the block's
    default, a Claude model the node's OpenAI key can't run."""
    assert retiring in offered_models()


@pytest.mark.parametrize(
    "retiring, shutdown_at",
    [
        (model.value, shutdown_at)
        for model, (_, shutdown_at) in _RETIRING_MODELS.items()
    ],
)
def test_the_switch_date_is_the_catalog_shutdown_date(retiring: str, shutdown_at: date):
    """Once the catalog records the model's shutdown date, it is the day
    Stagehand switches the model too."""
    entry = next(m for m in get_catalog().models if m.slug == retiring)

    assert entry.shutdown_at in (None, shutdown_at)


@pytest.mark.parametrize("retiring", [GPT_4_1, GPT_4_1_MINI])
def test_otto_keeps_a_stagehand_node_on_gpt_4_1_when_it_edits_the_workflow(
    retiring: str,
):
    """The fixer runs on every workflow Otto writes or edits."""
    from backend.copilot.tools.agent_generator.fixer import AgentFixer

    block = StagehandObserveBlock().get_info().model_dump()
    agent = {
        "nodes": [
            {
                "id": "stagehand",
                "block_id": block["id"],
                "input_default": {"model": retiring},
            }
        ]
    }

    fixed = AgentFixer().fix_ai_model_parameter(agent, [block])

    assert fixed["nodes"][0]["input_default"]["model"] == retiring
