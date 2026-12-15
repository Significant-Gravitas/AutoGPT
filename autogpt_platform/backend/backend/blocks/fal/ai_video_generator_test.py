from unittest.mock import patch

import pytest

from backend.blocks.fal._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.fal.ai_video_generator import AIVideoGeneratorBlock, FalModel
from backend.data.execution import ExecutionContext
from backend.data.graph import Node
from backend.executor.utils import validate_exec
from backend.util.file import remove_staged_copies_on_exit

# FAL removed both; its queue answers 404 for each.
MOCHI = "fal-ai/mochi-v1"
LUMA_DREAM_MACHINE = "fal-ai/luma-dream-machine"
LTX_2_5_FAST = "lightricks/ltx-2.5/text-to-video/fast"

EXECUTION_IDS = {
    "user_id": "user",
    "graph_id": "graph",
    "graph_version": 1,
    "graph_exec_id": "graph-exec",
    "node_id": "node",
    "node_exec_id": "node-exec",
}


def test_the_block_offers_only_models_fal_serves():
    schema = AIVideoGeneratorBlock.Input.jsonschema()["properties"]["model"]

    assert {MOCHI, LUMA_DREAM_MACHINE}.isdisjoint(schema["enum"])
    assert schema["default"] == LTX_2_5_FAST
    assert AIVideoGeneratorBlock.Input.validate_data(saved_inputs("fal-ai/not-a-model"))


@pytest.mark.parametrize("saved_model", [MOCHI, LUMA_DREAM_MACHINE])
@pytest.mark.asyncio
async def test_a_node_saved_on_a_retired_model_runs_on_ltx_2_5_fast(saved_model: str):
    """The executor's input check accepts the saved value, and the block asks
    FAL for a 6 s 1080p LTX-2.5 Fast clip; the stored data keeps its value."""
    data = saved_inputs(saved_model)
    block = AIVideoGeneratorBlock()
    fal = _FakeFalQueue()

    queued, error = validate_exec(
        Node(block_id=block.id, input_default=data), {}, resolve_input=False
    )
    with (
        remove_staged_copies_on_exit(),
        patch("backend.blocks.fal.ai_video_generator.Requests", return_value=fal),
    ):
        outputs = [
            output
            async for output in block.execute(
                data,
                **EXECUTION_IDS,
                execution_context=ExecutionContext(**EXECUTION_IDS),
                credentials=TEST_CREDENTIALS,
            )
        ]

    assert queued is not None, error
    assert queued["model"] == FalModel.LTX_2_5_FAST
    assert fal.submitted == [
        (
            f"https://queue.fal.run/{LTX_2_5_FAST}",
            {"prompt": data["prompt"], "duration": 6, "resolution": "1080p"},
        )
    ]
    assert [name for name, _ in outputs] == ["video_url"]
    assert data["model"] == saved_model


def saved_inputs(model: str) -> dict:
    """A video node's stored inputs, as the executor passes them in."""
    return {
        "prompt": "A paper boat drifting down a rainy street.",
        "model": model,
        "credentials": TEST_CREDENTIALS_INPUT,
    }


class _FakeFalQueue:
    """FAL's queue: records each submission and has it done at the first poll."""

    def __init__(self):
        self.submitted: list[tuple[str, dict]] = []

    async def post(self, url: str, headers: dict, json: dict) -> "_Answer":
        self.submitted.append((url, json))
        return _Answer(
            {
                "request_id": "request",
                "status_url": "https://queue.fal.test/status",
                "response_url": "https://queue.fal.test/result",
            }
        )

    async def get(self, url: str, headers: dict) -> "_Answer":
        if url.startswith("https://queue.fal.test/status"):
            return _Answer({"status": "COMPLETED"})
        return _Answer({"video": {"url": "data:video/mp4;base64,AAAA"}})


class _Answer:
    def __init__(self, body: dict):
        self._body = body

    def json(self) -> dict:
        return self._body
