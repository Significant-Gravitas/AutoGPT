"""ElevenLabs deprecated its Turbo models: the narration block no longer offers
them, and a node saved on one runs on the Flash model ElevenLabs names, at the
same price."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.models import AgentNode

from backend.blocks.elevenlabs._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.video.narration import VideoNarrationBlock
from backend.data.execution import ExecutionContext
from backend.data.graph import Node, NodeModel
from backend.executor.billing import usage_hold
from backend.executor.utils import block_usage_cost, validate_exec
from backend.integrations.credentials_store import elevenlabs_credentials
from backend.util.type import convert

# Each retired model, what it runs on, and the credits 1,000 characters of
# script cost on it before it left the list.
RUNS = [
    ("eleven_turbo_v2_5", "eleven_flash_v2_5", 13),
    ("eleven_turbo_v2", "eleven_flash_v2", 26),
]
SCRIPT = "x" * 1_000
PLATFORM_KEY = {
    "provider": elevenlabs_credentials.provider,
    "id": elevenlabs_credentials.id,
    "type": elevenlabs_credentials.type,
    "title": elevenlabs_credentials.title,
}


def saved_inputs(model: str, credentials: dict = TEST_CREDENTIALS_INPUT) -> dict:
    """A narration node's stored inputs, as the executor passes them in."""
    return {
        "video_in": "v.mp4",
        "script": SCRIPT,
        "model_id": model,
        "credentials": credentials,
    }


async def narrate(block: VideoNarrationBlock, inputs: dict, tmp_path) -> MagicMock:
    """Run the block on *inputs*; gives the mock of ElevenLabs' convert call."""
    with (
        patch(
            "backend.blocks.video.narration.get_exec_file_path",
            side_effect=lambda _run, path: str(tmp_path / path),
        ),
        patch.multiple(
            VideoNarrationBlock,
            _store_input_video=AsyncMock(side_effect=lambda _ctx, file: file),
            _check_input_video=AsyncMock(),
            _add_narration_to_video=AsyncMock(),
            _store_output_video=AsyncMock(side_effect=lambda _ctx, file: file),
            # A run in a workflow is checked for a review, in the database.
            is_block_exec_need_review=AsyncMock(
                side_effect=lambda data, **_: (False, data)
            ),
        ),
        patch("backend.blocks.video.narration.ElevenLabs") as elevenlabs,
    ):
        convert = elevenlabs.return_value.text_to_speech.convert
        convert.return_value = [b"mp3"]
        async for _ in block.execute(
            inputs,
            credentials=TEST_CREDENTIALS,
            execution_context=ExecutionContext(
                user_id="user", graph_exec_id="run", node_exec_id="node"
            ),
            node_exec_id="node",
        ):
            pass
    return convert


def test_the_block_no_longer_offers_the_turbo_models():
    model = VideoNarrationBlock.Input.jsonschema()["properties"]["model_id"]

    assert model["enum"] == [
        "eleven_multilingual_v2",
        "eleven_flash_v2_5",
        "eleven_flash_v2",
    ]
    assert model["default"] == "eleven_multilingual_v2"


@pytest.mark.asyncio
@pytest.mark.parametrize("saved, runs_on, credits", RUNS)
async def test_a_node_saved_on_a_turbo_model_runs_on_flash_at_the_same_price(
    saved: str, runs_on: str, credits: int, tmp_path
):
    block = VideoNarrationBlock()
    inputs = saved_inputs(saved, credentials=PLATFORM_KEY)

    queued, error = validate_exec(
        Node(block_id=block.id, input_default=inputs), {}, resolve_input=False
    )

    assert queued is not None, error
    assert queued["model_id"] == runs_on
    assert usage_hold(block, inputs) == usage_hold(block, queued) == credits

    convert = await narrate(block, inputs, tmp_path)

    sent = convert.call_args.kwargs["model_id"]
    assert (type(sent), sent) == (str, runs_on)
    charged, _ = block_usage_cost(block, inputs, stats=block.execution_stats)
    assert charged == credits
    assert inputs["model_id"] == saved


def test_a_model_the_block_never_offered_is_still_refused():
    assert VideoNarrationBlock.Input.validate_data(saved_inputs("eleven_turbo_v3"))


@pytest.mark.parametrize(
    "stored, shown",
    [
        *[(saved, runs_on) for saved, runs_on, _ in RUNS],
        ("eleven_multilingual_v2", "eleven_multilingual_v2"),
        ("eleven_turbo_v3", "eleven_turbo_v3"),
    ],
)
def test_the_builder_shows_a_saved_node_on_the_model_it_runs(stored: str, shown: str):
    row = AgentNode.model_validate(
        {
            "id": "node",
            "agentBlockId": VideoNarrationBlock().id,
            "agentGraphId": "graph",
            "agentGraphVersion": 1,
            "constantInput": json.dumps(saved_inputs(stored)),
            "metadata": json.dumps({}),
        }
    )

    node = NodeModel.from_db(row)

    assert node.input_default["model_id"] == shown
    assert convert(row.constantInput, dict)["model_id"] == stored
