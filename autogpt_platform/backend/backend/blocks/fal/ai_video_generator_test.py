import asyncio
import json
import logging
from unittest.mock import patch

import pytest
from prisma.models import AgentNode

from backend.blocks.fal._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.fal.ai_video_generator import (
    DURATION_MOVED,
    AIVideoGeneratorBlock,
    FalModel,
)
from backend.data.execution import ExecutionContext
from backend.data.graph import Node, NodeModel
from backend.executor.billing import usage_hold
from backend.executor.utils import block_usage_cost, validate_exec
from backend.integrations.credentials_store import fal_credentials
from backend.util.exceptions import BlockExecutionError
from backend.util.file import remove_staged_copies_on_exit

# FAL removed both; its queue answers 404 for each.
MOCHI = "fal-ai/mochi-v1"
LUMA_DREAM_MACHINE = "fal-ai/luma-dream-machine"
LTX_2_5_FAST = "lightricks/ltx-2.5/text-to-video/fast"
VEO3 = "fal-ai/veo3"

# The platform's own fal key, the one runs are billed on.
PLATFORM_FAL = {
    "id": fal_credentials.id,
    "provider": fal_credentials.provider,
    "type": fal_credentials.type,
}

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
    outputs = await run_block(block, data, fal)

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


@pytest.mark.parametrize(
    "stored, shown, length",
    [
        ({"model": MOCHI}, LTX_2_5_FAST, 6),
        ({"model": LUMA_DREAM_MACHINE}, LTX_2_5_FAST, 6),
        ({"model": LTX_2_5_FAST}, LTX_2_5_FAST, 6),
        ({"model": VEO3}, VEO3, 8),
        ({"model": VEO3, "duration": 4}, VEO3, 4),
    ],
)
def test_the_builder_shows_a_saved_node_on_the_model_and_length_it_runs(
    stored: dict, shown: str, length: int
):
    """A Veo 3 node saved without a length keeps the 8 s FAL made it; any other
    without one shows the field's default, as the builder's form fills it in."""
    default = AIVideoGeneratorBlock.Input.jsonschema()["properties"]["duration"]
    saved = NodeModel.from_db(saved_row({**saved_inputs(MOCHI), **stored}))

    assert saved.input_default["model"] == shown
    assert saved.input_default.get("duration", default["default"]) == length


@pytest.mark.parametrize(
    "model, duration, sent, moved, credits",
    [
        pytest.param(
            LTX_2_5_FAST,
            12,
            {"duration": 12, "resolution": "1080p"},
            False,
            234,
            id="ltx-12",
        ),
        pytest.param(
            LTX_2_5_FAST,
            7,
            {"duration": 6, "resolution": "1080p"},
            True,
            117,
            id="ltx-7-tie",
        ),
        pytest.param(
            LTX_2_5_FAST,
            30,
            {"duration": 20, "resolution": "1080p"},
            True,
            390,
            id="ltx-30",
        ),
        pytest.param(
            LTX_2_5_FAST,
            None,
            {"duration": 6, "resolution": "1080p"},
            False,
            117,
            id="ltx-saved-without",
        ),
        pytest.param(
            VEO3,
            None,
            {"duration": "8s", "generate_audio": True},
            False,
            900,
            id="veo3-saved-without",
        ),
        pytest.param(
            VEO3, 6, {"duration": "6s", "generate_audio": True}, False, 675, id="veo3-6"
        ),
        pytest.param(
            VEO3, 4, {"duration": "4s", "generate_audio": True}, False, 450, id="veo3-4"
        ),
        pytest.param(
            VEO3,
            12,
            {"duration": "8s", "generate_audio": True},
            True,
            900,
            id="veo3-12",
        ),
    ],
)
@pytest.mark.asyncio
async def test_the_block_asks_fal_for_the_nearest_length_the_model_makes(
    model: str,
    duration: int | None,
    sent: dict,
    moved: bool,
    credits: int,
    caplog: pytest.LogCaptureFixture,
):
    """A node saved without a length asks for 6 s, or 8 s on Veo 3 as before; a
    length the model can't make runs at its nearest one, each such move reaches
    Sentry, and the run is held and charged fal's price for the clip sent, at 150
    credits per dollar."""
    saved = saved_inputs(model)
    if duration is not None:
        saved["duration"] = duration
    block = AIVideoGeneratorBlock()
    data, error = validate_exec(
        NodeModel.from_db(saved_row(saved)), {}, resolve_input=False
    )
    assert data is not None, error
    fal = _FakeFalQueue()

    with caplog.at_level(logging.ERROR, logger="backend.blocks.fal.ai_video_generator"):
        outputs = await run_block(block, data, fal)

    assert fal.submitted == [
        (f"https://queue.fal.run/{model}", {"prompt": saved["prompt"], **sent})
    ]
    assert [name for name, _ in outputs] == ["video_url"]
    logged = [r for r in caplog.records if r.getMessage() == DURATION_MOVED]
    assert [(r.levelname, r.json_fields["asked_seconds"]) for r in logged] == (
        [("ERROR", duration)] if moved else []
    )
    assert usage_hold(block, {**data, "credentials": PLATFORM_FAL}) == credits
    assert charged(block, data) == credits


@pytest.mark.asyncio
async def test_a_workflow_that_links_in_veo3_without_a_length_keeps_8_seconds():
    """The model can arrive through a link, so no saved value names Veo 3: the run
    is held for the 8 s clip it is charged for."""
    saved = {k: v for k, v in saved_inputs(VEO3).items() if k != "model"}
    block = AIVideoGeneratorBlock()
    data, error = validate_exec(
        NodeModel.from_db(saved_row(saved)), {"model": VEO3}, resolve_input=False
    )
    assert data is not None, error
    fal = _FakeFalQueue()

    await run_block(block, data, fal)

    assert [body["duration"] for _, body in fal.submitted] == ["8s"]
    assert usage_hold(block, {**data, "credentials": PLATFORM_FAL}) == 900
    assert charged(block, data) == 900


@pytest.mark.parametrize(
    "then, error, credits",
    [
        ("poll fails", "503 from the queue", 117),
        ("refused", "503 from the queue", 0),
        ("fails", "Video generation failed", 0),
    ],
)
@pytest.mark.asyncio
async def test_a_run_pays_for_the_clip_once_fal_has_the_job(
    then: str, error: str, credits: int
):
    """fal bills a clip it has accepted, whether or not the run gets it back, but
    not one its job failed to make."""
    block = AIVideoGeneratorBlock()
    data = saved_inputs(LTX_2_5_FAST)

    with pytest.raises(BlockExecutionError, match=error):
        await run_block(block, data, _FakeFalQueue(then))

    assert charged(block, data) == credits


@pytest.mark.asyncio
async def test_a_run_stopped_while_fal_makes_the_clip_still_pays_for_it():
    block = AIVideoGeneratorBlock()
    data = saved_inputs(LTX_2_5_FAST)
    fal = _FakeFalQueue("poll hangs")

    run = asyncio.create_task(run_block(block, data, fal))
    await asyncio.wait_for(fal.polled.wait(), timeout=10)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert charged(block, data) == 117


def saved_inputs(model: str) -> dict:
    """A video node's stored inputs, as the executor passes them in."""
    return {
        "prompt": "A paper boat drifting down a rainy street.",
        "model": model,
        "credentials": TEST_CREDENTIALS_INPUT,
    }


def saved_row(inputs: dict) -> AgentNode:
    """A video node as the database stores it, for ``NodeModel.from_db`` to read."""
    return AgentNode.model_validate(
        {
            "id": "node",
            "agentBlockId": AIVideoGeneratorBlock().id,
            "agentGraphId": "graph",
            "agentGraphVersion": 1,
            "constantInput": json.dumps(inputs),
            "metadata": json.dumps({}),
        }
    )


def charged(block: AIVideoGeneratorBlock, data: dict) -> int:
    """Credits the block's last run on *data* costs on the platform's fal key."""
    cost, _ = block_usage_cost(
        block, {**data, "credentials": PLATFORM_FAL}, stats=block.execution_stats
    )
    return cost


async def run_block(block: AIVideoGeneratorBlock, data: dict, fal: "_FakeFalQueue"):
    """The block's outputs for *data*, with *fal* standing in for FAL's queue."""
    with (
        remove_staged_copies_on_exit(),
        patch("backend.blocks.fal.ai_video_generator.Requests", return_value=fal),
    ):
        return [
            output
            async for output in block.execute(
                data,
                **EXECUTION_IDS,
                execution_context=ExecutionContext(**EXECUTION_IDS),
                credentials=TEST_CREDENTIALS,
            )
        ]


class _FakeFalQueue:
    """FAL's queue: records each submission and, by default, has it done at the
    first poll; *then* names another outcome."""

    def __init__(self, then: str = "done"):
        self.submitted: list[tuple[str, dict]] = []
        self.then = then
        self.polled = asyncio.Event()

    async def post(self, url: str, headers: dict, json: dict) -> "_Answer":
        self.submitted.append((url, json))
        if self.then == "refused":
            raise RuntimeError("503 from the queue at submit")
        return _Answer(
            {
                "request_id": "request",
                "status_url": "https://queue.fal.test/status",
                "response_url": "https://queue.fal.test/result",
            }
        )

    async def get(self, url: str, headers: dict) -> "_Answer":
        if url.startswith("https://queue.fal.test/status"):
            self.polled.set()
            if self.then == "poll fails":
                raise RuntimeError("503 from the queue at the first poll")
            if self.then == "poll hangs":
                await asyncio.Event().wait()
            if self.then == "fails":
                return _Answer({"status": "FAILED", "error": "model crashed"})
            return _Answer({"status": "COMPLETED"})
        return _Answer({"video": {"url": "data:video/mp4;base64,AAAA"}})


class _Answer:
    def __init__(self, body: dict):
        self._body = body

    def json(self) -> dict:
        return self._body
