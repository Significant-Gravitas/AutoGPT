import json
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

# Anthropic retired this model on 2026-11-30, and OpenAI shuts the GPT-4.1
# models down on 2027-01-14. All three left Stagehand's list.
SONNET_4_5 = "claude-sonnet-4-5-20250929"
GPT_4_1 = "gpt-4.1-2025-04-14"
GPT_4_1_MINI = "gpt-4.1-mini-2025-04-14"

# A node's saved model, the model it runs on, and the name Stagehand is sent.
RUNS = [
    (
        SONNET_4_5,
        StagehandRecommendedLLMModel.CLAUDE_4_6_SONNET,
        "anthropic/claude-sonnet-4-6",
    ),
    (GPT_4_1, StagehandRecommendedLLMModel.GPT6_1_TERRA, "openai/gpt-6.1-terra"),
    (GPT_4_1_MINI, StagehandRecommendedLLMModel.GPT6_LUNA, "openai/gpt-6-luna"),
]
RETIRED = [saved for saved, _, _ in RUNS]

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


@pytest.mark.parametrize("saved", RETIRED)
@pytest.mark.parametrize(
    "block", [StagehandObserveBlock, StagehandActBlock, StagehandExtractBlock]
)
def test_a_node_saved_on_a_retired_model_passes_input_validation(
    block: type, saved: str
):
    """The executor checks a node's inputs against the JSON schema before the
    ``model`` field resolves them. The schema no longer lists a retired
    model, so the check reads it as its replacement, on a copy."""
    data = saved_inputs(block, saved)

    assert block.Input.validate_data(data) is None
    assert data["model"] == saved


def test_a_model_stagehand_never_offered_is_still_refused():
    data = saved_inputs(StagehandObserveBlock, "gpt-5-2025-08-07")

    assert StagehandObserveBlock.Input.validate_data(data) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("saved, runs_on, stagehand_name", RUNS)
async def test_a_node_saved_on_a_retired_model_runs_on_its_replacement(
    saved: str,
    runs_on: StagehandRecommendedLLMModel,
    stagehand_name: str,
):
    """Through the real execute path: input validation, then the input model.
    A GPT-4.1 node runs on a GPT-6 model at once, with its OpenAI key."""
    block = StagehandObserveBlock()
    models: list[StagehandRecommendedLLMModel] = []

    async def run(input_data, **kwargs):
        models.append(input_data.model)
        yield "selector", "//a[1]"

    with patch.object(block, "run", run):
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


@pytest.mark.parametrize("retired", RETIRED)
def test_the_model_list_no_longer_offers_a_retired_model(retired: str):
    assert retired not in offered_models()


@pytest.mark.parametrize(
    "retired, replacement",
    [
        (GPT_4_1, StagehandRecommendedLLMModel.GPT6_1_TERRA.value),
        (GPT_4_1_MINI, StagehandRecommendedLLMModel.GPT6_LUNA.value),
        (f"openai/{GPT_4_1}", StagehandRecommendedLLMModel.GPT6_1_TERRA.value),
        (f"openai/{GPT_4_1_MINI}", StagehandRecommendedLLMModel.GPT6_LUNA.value),
    ],
)
def test_otto_moves_a_stagehand_node_off_gpt_4_1_to_its_openai_replacement(
    retired: str, replacement: str
):
    """The fixer runs on every workflow Otto writes or edits. A model the
    list lacks would otherwise get the block's default, a Claude model the
    node's OpenAI key can't run. Otto may write the provider-prefixed
    spelling too."""
    from backend.copilot.tools.agent_generator.fixer import AgentFixer

    block = StagehandObserveBlock().get_info().model_dump()
    agent = {
        "nodes": [
            {
                "id": "stagehand",
                "block_id": block["id"],
                "input_default": {"model": retired},
            }
        ]
    }

    fixed = AgentFixer().fix_ai_model_parameter(
        agent, [block], saved_models={"stagehand": retired.removeprefix("openai/")}
    )

    assert fixed["nodes"][0]["input_default"]["model"] == replacement


def test_otto_respells_a_prefixed_current_stagehand_model_without_a_move():
    """``openai/gpt-6.1-terra`` is the offered model in another spelling, not
    a retired one, so Otto is told of no switched-off model."""
    from backend.copilot.tools.agent_generator.fixer import AgentFixer

    block = StagehandObserveBlock().get_info().model_dump()
    agent = {
        "nodes": [
            {
                "id": "stagehand",
                "block_id": block["id"],
                "input_default": {"model": "openai/gpt-6.1-terra"},
            }
        ]
    }
    fixer = AgentFixer()

    fixed = fixer.fix_ai_model_parameter(agent, [block])

    assert fixed["nodes"][0]["input_default"]["model"] == "gpt-6.1-terra"
    assert fixer.retired_models_replaced == []


def stored_node(model: str):
    """A Stagehand node's database row, as the builder's workflow read loads it."""
    from prisma.models import AgentNode

    return AgentNode(
        id="node",
        agentBlockId=StagehandObserveBlock().id,
        agentGraphId="graph",
        agentGraphVersion=1,
        constantInput=json.dumps(saved_inputs(StagehandObserveBlock, model)),  # type: ignore[arg-type]
        metadata=json.dumps({}),  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("saved, runs_on, _", RUNS)
def test_the_builder_shows_and_saves_a_retired_node_as_its_replacement(
    saved: str, runs_on: StagehandRecommendedLLMModel, _: str
):
    """A workflow read for the builder carries the model the node runs, so
    the picker shows it, not the block default, and a save keeps it. The
    stored row is left as it is."""
    from backend.data.graph import NodeModel

    row = stored_node(saved)

    node = NodeModel.from_db(row)

    assert node.input_default["model"] == runs_on.value
    assert (
        node.input_default["model_credentials"]
        == saved_inputs(StagehandObserveBlock, saved)["model_credentials"]
    )
    assert row.constantInput["model"] == saved  # type: ignore[index]


@pytest.mark.parametrize("model", ["claude-sonnet-4-6", "gpt-6-luna", "gpt-5"])
def test_the_builder_reads_any_other_stagehand_value_as_stored(model: str):
    """A current model, and a value the list never offered, are left for the
    input check to accept or refuse."""
    from backend.data.graph import NodeModel

    assert NodeModel.from_db(stored_node(model)).input_default["model"] == model
