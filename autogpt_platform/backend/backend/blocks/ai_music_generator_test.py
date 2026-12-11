"""The AI Music Generator against a fake Replicate API.

A run makes one prediction, whatever happens to it, and gives the track from
the user's workspace.
"""

from unittest.mock import AsyncMock

import httpx
import pytest

from backend.api.features.store.exceptions import VirusDetectedError
from backend.blocks import ai_music_generator
from backend.blocks.ai_music_generator import (
    MUSICGEN_VERSION,
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    AIMusicGeneratorBlock,
)
from backend.blocks.replicate._helper import ReplicatePredictionError
from backend.blocks.replicate.replicate_official_models_test import (  # noqa: F401
    FakeReplicateAPI,
    fake_api,
)
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockExecutionError, BlockUnknownError

TRACK_URL = "https://replicate.delivery/yhqm/abc/out.wav"
SAVED_TRACK = "workspace://file-1#audio/x-wav"
CONTEXT = ExecutionContext(user_id="user-1", graph_exec_id="exec-1")


@pytest.fixture
def store(monkeypatch) -> AsyncMock:
    store = AsyncMock(return_value=SAVED_TRACK)
    monkeypatch.setattr(ai_music_generator, "store_media_file", store)
    return store


async def _run(**inputs) -> list[tuple]:
    block = AIMusicGeneratorBlock()
    return [
        output
        async for output in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, "prompt": "a soft piano", **inputs},
            credentials=TEST_CREDENTIALS,
            execution_context=CONTEXT,
            user_id="user-1",
            node_id="node-1",
            node_exec_id="node-exec-1",
            graph_exec_id="exec-1",
            graph_id="graph-1",
            graph_version=1,
        )
    ]


def _creates(fake: FakeReplicateAPI) -> int:
    return sum(
        method == "POST" and path.endswith("/predictions")
        for method, path in fake.requests
    )


@pytest.mark.asyncio
async def test_run_gives_the_saved_track_from_one_prediction(
    fake_api, store  # noqa: F811
):
    fake = fake_api(output=TRACK_URL)

    outputs = await _run(duration=8, output_format="wav")

    assert outputs == [("result", SAVED_TRACK)]
    assert _creates(fake) == 1
    assert fake.requests[0] == ("POST", "/v1/predictions")
    assert fake.bodies[0]["version"] == MUSICGEN_VERSION
    assert fake.bodies[0]["input"]["prompt"] == "a soft piano"
    assert fake.bodies[0]["input"]["duration"] == 8
    assert fake.bodies[0]["input"]["output_format"] == "wav"
    assert fake.cancels == 0
    store.assert_awaited_once_with(
        file=TRACK_URL,
        execution_context=CONTEXT,
        return_format="for_block_output",
    )


@pytest.mark.asyncio
async def test_failed_prediction_is_not_made_again(fake_api, store):  # noqa: F811
    fake = fake_api(statuses=("starting", "failed"), error="out of memory")

    with pytest.raises(BlockExecutionError, match="failed: out of memory") as e:
        await _run()

    assert isinstance(e.value.__cause__, ReplicatePredictionError)
    assert _creates(fake) == 1
    store.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, error",
    [
        (401, BlockExecutionError),
        (422, BlockExecutionError),
        (429, BlockExecutionError),
        (402, BlockUnknownError),
        (503, BlockUnknownError),
    ],
)
async def test_refused_prediction_is_not_asked_for_again(
    fake_api, store, status, error  # noqa: F811
):
    fake = fake_api(create_error=httpx.Response(status, json={"detail": "no"}))

    with pytest.raises(error, match=f"Replicate API error {status}: no"):
        await _run()

    assert _creates(fake) == 1
    store.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [None, [], "", {"audio": TRACK_URL}])
async def test_prediction_without_a_track_is_not_made_again(
    fake_api, store, output  # noqa: F811
):
    fake = fake_api(output=output)

    with pytest.raises(BlockUnknownError, match="no audio file"):
        await _run()

    assert _creates(fake) == 1
    store.assert_not_awaited()


@pytest.mark.asyncio
async def test_track_that_cannot_be_saved_is_given_as_replicates_link(
    fake_api, store  # noqa: F811
):
    fake = fake_api(output=TRACK_URL)
    store.side_effect = RuntimeError("storage is down")

    assert await _run() == [("result", TRACK_URL)]
    assert _creates(fake) == 1


@pytest.mark.asyncio
async def test_track_the_virus_scanner_flags_fails_the_run(
    fake_api, store  # noqa: F811
):
    fake = fake_api(output=TRACK_URL)
    store.side_effect = VirusDetectedError("Eicar-Test-Signature")

    with pytest.raises(ValueError, match="Eicar-Test-Signature"):
        await _run()

    assert _creates(fake) == 1
