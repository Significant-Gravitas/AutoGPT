"""Replicate deprecated FLUX.1 Pro for FLUX 1.1 Pro: the block no longer offers
it, and a node saved on it runs on the replacement, at the same price."""

import json
from unittest.mock import AsyncMock

import pytest
from prisma.models import AgentNode

from backend.blocks.replicate import flux_advanced
from backend.blocks.replicate._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.replicate._helper import FinishedPrediction
from backend.blocks.replicate.flux_advanced import ReplicateFluxAdvancedModelBlock
from backend.data.execution import ExecutionContext
from backend.data.graph import Node, NodeModel
from backend.executor.utils import block_usage_cost, validate_exec
from backend.integrations.credentials_store import replicate_credentials
from backend.util.type import convert

RETIRED = "Flux Pro"
REPLACEMENT = "Flux Pro 1.1"
IMAGE_URL = "https://replicate.com/output/image.webp"
PLATFORM_KEY = {
    "provider": replicate_credentials.provider,
    "id": replicate_credentials.id,
    "type": replicate_credentials.type,
    "title": replicate_credentials.title,
}


def saved_inputs(model: str, credentials: dict = TEST_CREDENTIALS_INPUT) -> dict:
    """A Flux node's stored inputs, as the executor passes them in."""
    return {
        "prompt": "a lake at sunrise",
        "replicate_model_name": model,
        "credentials": credentials,
    }


def test_the_block_no_longer_offers_flux_pro():
    properties = ReplicateFluxAdvancedModelBlock.Input.jsonschema()["properties"]

    assert properties["replicate_model_name"]["enum"] == ["Flux Schnell", REPLACEMENT]


@pytest.mark.asyncio
async def test_a_node_saved_on_flux_pro_validates_and_runs_on_flux_pro_1_1(
    monkeypatch,
):
    run_prediction = AsyncMock(
        return_value=FinishedPrediction(id="prediction", output=IMAGE_URL)
    )
    monkeypatch.setattr(flux_advanced, "run_prediction", run_prediction)
    monkeypatch.setattr(flux_advanced, "save_output_files", AsyncMock(return_value=[]))
    data = saved_inputs(RETIRED)

    outputs = [
        output
        async for output in ReplicateFluxAdvancedModelBlock().execute(
            data,
            execution_context=ExecutionContext(user_id="user"),
            credentials=TEST_CREDENTIALS,
        )
    ]

    assert outputs == [("result", IMAGE_URL)]
    assert run_prediction.await_args.args[1] == "black-forest-labs/flux-1.1-pro"
    assert data["replicate_model_name"] == RETIRED


def test_a_model_the_block_never_offered_is_still_refused():
    assert ReplicateFluxAdvancedModelBlock.Input.validate_data(saved_inputs("Flux Max"))


def test_a_node_saved_on_flux_pro_costs_what_it_did():
    block = ReplicateFluxAdvancedModelBlock()
    saved = saved_inputs(RETIRED, credentials=PLATFORM_KEY)

    queued, error = validate_exec(
        Node(block_id=block.id, input_default=saved), {}, resolve_input=False
    )

    assert queued is not None, error
    assert queued["replicate_model_name"] == REPLACEMENT
    assert block_usage_cost(block, saved)[0] == 10
    assert block_usage_cost(block, queued)[0] == 10


@pytest.mark.parametrize(
    "stored, shown",
    [
        (RETIRED, REPLACEMENT),
        ("Flux Schnell", "Flux Schnell"),
        ("Flux Max", "Flux Max"),
    ],
)
def test_the_builder_shows_a_saved_node_on_the_model_it_runs(stored: str, shown: str):
    row = AgentNode.model_validate(
        {
            "id": "node",
            "agentBlockId": ReplicateFluxAdvancedModelBlock().id,
            "agentGraphId": "graph",
            "agentGraphVersion": 1,
            "constantInput": json.dumps(saved_inputs(stored)),
            "metadata": json.dumps({}),
        }
    )

    node = NodeModel.from_db(row)

    assert node.input_default["replicate_model_name"] == shown
    assert convert(row.constantInput, dict)["replicate_model_name"] == stored
