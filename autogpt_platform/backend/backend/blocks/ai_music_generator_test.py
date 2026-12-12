"""The AI Music Generator against a fake Replicate API.

A run makes one prediction on the model picked, whatever happens to it, and
gives the track from the user's workspace. A node saved on a MusicGen version
runs on Lyria 3.5, at its price.
"""

import base64
import json
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from prisma.models import AgentNode

from backend.api.features.store.exceptions import VirusDetectedError
from backend.blocks import ai_music_generator
from backend.blocks.ai_music_generator import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    AIMusicGeneratorBlock,
    cut_to_length,
    ffmpeg_exe,
)
from backend.blocks.replicate._helper import ReplicatePredictionError
from backend.blocks.replicate.replicate_official_models_test import (  # noqa: F401
    FakeReplicateAPI,
    fake_api,
)
from backend.data.execution import ExecutionContext
from backend.data.graph import Node, NodeModel
from backend.executor.utils import block_usage_cost, validate_exec
from backend.integrations.credentials_store import replicate_credentials
from backend.util import file as file_util
from backend.util.exceptions import BlockExecutionError, BlockUnknownError

LYRIA = "Google Lyria 3.5"
STABLE_AUDIO = "Stable Audio 2.5"
TRACK_URL = "https://replicate.delivery/yhqm/abc/out.mp3"
LOCAL_TRACK = "dir-1/out.mp3"
SAVED_TRACK = "workspace://file-1#audio/mpeg"
CONTEXT = ExecutionContext(user_id="user-1", graph_exec_id="exec-1")
PLATFORM_KEY = {
    "provider": replicate_credentials.provider,
    "id": replicate_credentials.id,
    "type": replicate_credentials.type,
    "title": replicate_credentials.title,
}
# What a block saved on MusicGen holds.
MUSICGEN_NODE = {
    "prompt": "a soft piano",
    "music_gen_model_version": "stereo-large",
    "duration": 8,
    "temperature": 1.0,
    "top_k": 250,
    "top_p": 0.0,
    "classifier_free_guidance": 3,
    "output_format": "wav",
    "normalization_strategy": "loudness",
}


@pytest.fixture
def store(monkeypatch) -> AsyncMock:
    async def stored(file, execution_context, return_format):
        return LOCAL_TRACK if return_format == "for_local_processing" else SAVED_TRACK

    store = AsyncMock(side_effect=stored)
    monkeypatch.setattr(ai_music_generator, "store_media_file", store)
    return store


@pytest.fixture
def cut(monkeypatch) -> AsyncMock:
    cut = AsyncMock()
    monkeypatch.setattr(ai_music_generator, "cut_to_length", cut)
    monkeypatch.setattr(
        ai_music_generator,
        "get_exec_file_path",
        lambda exec_id, path: f"/exec/{exec_id}/{path}",
    )
    return cut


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


def _creates(fake: FakeReplicateAPI) -> list[str]:
    return [
        path
        for method, path in fake.requests
        if method == "POST" and path.endswith("/predictions")
    ]


def test_the_block_offers_lyria_and_stable_audio():
    properties = AIMusicGeneratorBlock.Input.jsonschema()["properties"]

    assert properties["music_gen_model_version"]["enum"] == [LYRIA, STABLE_AUDIO]
    assert properties["music_gen_model_version"]["default"] == LYRIA


@pytest.mark.asyncio
async def test_lyria_run_gives_the_saved_track_cut_to_length_from_one_prediction(
    fake_api, store, cut  # noqa: F811
):
    fake = fake_api(output=TRACK_URL)

    outputs = await _run(duration=45, output_format="wav")

    assert outputs == [("result", SAVED_TRACK)]
    assert _creates(fake) == ["/v1/models/google/lyria-3.5/predictions"]
    assert fake.bodies[0]["input"] == {
        "prompt": "a soft piano\n\nMake the track 45 seconds long. "
        "Instrumental only, no vocals.",
        "output_format": "wav",
    }
    assert fake.cancels == 0
    cut.assert_awaited_once_with(f"/exec/exec-1/{LOCAL_TRACK}", 45)
    assert [call.kwargs for call in store.await_args_list] == [
        {
            "file": TRACK_URL,
            "execution_context": CONTEXT,
            "return_format": "for_local_processing",
        },
        {
            "file": LOCAL_TRACK,
            "execution_context": CONTEXT,
            "return_format": "for_block_output",
        },
    ]


@pytest.mark.asyncio
async def test_lyria_sings_when_vocals_are_on(fake_api, store, cut):  # noqa: F811
    fake = fake_api(output=TRACK_URL)

    await _run(vocals=True)

    assert fake.bodies[0]["input"]["prompt"] == (
        "a soft piano\n\nMake the track 30 seconds long."
    )


@pytest.mark.asyncio
async def test_stable_audio_run_gives_the_track_at_its_exact_length(
    fake_api, store, cut  # noqa: F811
):
    fake = fake_api(output=TRACK_URL)

    outputs = await _run(
        music_gen_model_version=STABLE_AUDIO, duration=20, output_format="wav"
    )

    assert outputs == [("result", SAVED_TRACK)]
    assert _creates(fake) == ["/v1/models/stability-ai/stable-audio-2.5/predictions"]
    assert fake.bodies[0]["input"] == {"prompt": "a soft piano", "duration": 20}
    cut.assert_not_awaited()
    store.assert_awaited_once_with(
        file=TRACK_URL,
        execution_context=CONTEXT,
        return_format="for_block_output",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asked, sent", [(600, 180), (0, 1), (-5, 1)])
async def test_duration_is_kept_to_what_the_models_make(
    fake_api, store, cut, asked, sent  # noqa: F811
):
    fake = fake_api(output=TRACK_URL)

    await _run(music_gen_model_version=STABLE_AUDIO, duration=asked)

    assert fake.bodies[0]["input"]["duration"] == sent


@pytest.mark.asyncio
async def test_a_node_saved_on_musicgen_runs_on_lyria(
    fake_api, store, cut  # noqa: F811
):
    fake = fake_api(output=TRACK_URL)

    outputs = await _run(**MUSICGEN_NODE)

    assert outputs == [("result", SAVED_TRACK)]
    assert _creates(fake) == ["/v1/models/google/lyria-3.5/predictions"]
    assert fake.bodies[0]["input"] == {
        "prompt": "a soft piano\n\nMake the track 8 seconds long. "
        "Instrumental only, no vocals.",
        "output_format": "wav",
    }
    cut.assert_awaited_once_with(f"/exec/exec-1/{LOCAL_TRACK}", 8)


@pytest.mark.parametrize(
    "model, credits",
    [(LYRIA, 12), (STABLE_AUDIO, 30), ("stereo-large", 12), ("melody-large", 12)],
)
def test_each_model_is_priced_on_the_platform_key(model: str, credits: int):
    block = AIMusicGeneratorBlock()
    saved = {
        **MUSICGEN_NODE,
        "music_gen_model_version": model,
        "credentials": PLATFORM_KEY,
    }

    queued, error = validate_exec(
        Node(block_id=block.id, input_default=saved), {}, resolve_input=False
    )

    assert queued is not None, error
    assert block_usage_cost(block, saved)[0] == credits
    assert block_usage_cost(block, queued)[0] == credits


def test_the_users_own_key_is_not_charged():
    saved = {**MUSICGEN_NODE, "credentials": TEST_CREDENTIALS_INPUT}

    assert block_usage_cost(AIMusicGeneratorBlock(), saved)[0] == 0


def test_a_model_the_block_never_offered_is_still_refused():
    assert AIMusicGeneratorBlock.Input.validate_data(
        {**MUSICGEN_NODE, "music_gen_model_version": "suno-v5"}
    )


@pytest.mark.parametrize(
    "stored, shown",
    [("stereo-large", LYRIA), ("large", LYRIA), (STABLE_AUDIO, STABLE_AUDIO)],
)
def test_the_builder_shows_a_saved_node_on_the_model_it_runs(stored: str, shown: str):
    row = AgentNode.model_validate(
        {
            "id": "node",
            "agentBlockId": AIMusicGeneratorBlock().id,
            "agentGraphId": "graph",
            "agentGraphVersion": 1,
            "constantInput": json.dumps(
                {**MUSICGEN_NODE, "music_gen_model_version": stored}
            ),
            "metadata": json.dumps({}),
        }
    )

    assert NodeModel.from_db(row).input_default["music_gen_model_version"] == shown


@pytest.mark.asyncio
async def test_failed_prediction_is_not_made_again(fake_api, store, cut):  # noqa: F811
    fake = fake_api(statuses=("starting", "failed"), error="out of memory")

    with pytest.raises(BlockExecutionError, match="failed: out of memory") as e:
        await _run()

    assert isinstance(e.value.__cause__, ReplicatePredictionError)
    assert len(_creates(fake)) == 1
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
    fake_api, store, cut, status, error  # noqa: F811
):
    fake = fake_api(create_error=httpx.Response(status, json={"detail": "no"}))

    with pytest.raises(error, match=f"Replicate API error {status}: no"):
        await _run()

    assert len(_creates(fake)) == 1
    store.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("output", [None, [], "", {"audio": TRACK_URL}])
async def test_prediction_without_a_track_is_not_made_again(
    fake_api, store, cut, output  # noqa: F811
):
    fake = fake_api(output=output)

    with pytest.raises(BlockUnknownError, match="no audio file"):
        await _run()

    assert len(_creates(fake)) == 1
    store.assert_not_awaited()


@pytest.mark.asyncio
async def test_track_that_cannot_be_cut_is_saved_whole(
    fake_api, store, cut  # noqa: F811
):
    fake_api(output=TRACK_URL)
    cut.side_effect = RuntimeError("ffmpeg could not cut the track")

    assert await _run() == [("result", SAVED_TRACK)]
    assert store.await_args.kwargs["file"] == LOCAL_TRACK


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [LYRIA, STABLE_AUDIO])
async def test_track_that_cannot_be_saved_is_given_as_replicates_link(
    fake_api, store, cut, model  # noqa: F811
):
    fake = fake_api(output=TRACK_URL)
    store.side_effect = RuntimeError("storage is down")

    assert await _run(music_gen_model_version=model) == [("result", TRACK_URL)]
    assert len(_creates(fake)) == 1


@pytest.mark.asyncio
async def test_track_the_virus_scanner_flags_fails_the_run(
    fake_api, store, cut  # noqa: F811
):
    fake = fake_api(output=TRACK_URL)
    store.side_effect = VirusDetectedError("Eicar-Test-Signature")

    with pytest.raises(ValueError, match="Eicar-Test-Signature"):
        await _run()

    assert len(_creates(fake)) == 1


# --- cutting a track to length, with the real ffmpeg -------------------------


def _tone(path: Path, seconds: float) -> Path:
    subprocess.run(
        [
            ffmpeg_exe(),
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={seconds}",
            str(path),
        ],
        check=True,
        capture_output=True,
    )
    return path


@pytest.mark.asyncio
@pytest.mark.parametrize("extension", ["mp3", "wav"])
async def test_a_longer_track_is_cut_to_the_length_asked(
    tmp_path: Path, extension: str
):
    track = _tone(tmp_path / f"out.{extension}", 12)

    await cut_to_length(str(track), 5)

    length = await ai_music_generator._audio_length(str(track))
    assert length == pytest.approx(5, abs=0.1)
    assert [p.name for p in tmp_path.iterdir()] == [f"out.{extension}"]


@pytest.mark.asyncio
async def test_a_track_near_the_length_asked_is_left_whole(tmp_path: Path):
    track = _tone(tmp_path / "out.mp3", 5.5)
    before = track.read_bytes()

    await cut_to_length(str(track), 5)

    assert track.read_bytes() == before


@pytest.mark.asyncio
async def test_a_file_that_is_not_audio_is_not_cut(tmp_path: Path):
    track = tmp_path / "out.mp3"
    track.write_text("not audio")

    with pytest.raises(RuntimeError, match="length"):
        await cut_to_length(str(track), 5)

    assert track.read_text() == "not audio"


@pytest.mark.asyncio
async def test_a_lyria_track_is_saved_cut_to_length(tmp_path: Path, monkeypatch):
    """The real save, cut and save again, with only the download and the
    virus scan faked."""
    tone = _tone(tmp_path / "tone.mp3", 12).read_bytes()
    download = AsyncMock(return_value=MagicMock(content=tone, headers={}))
    monkeypatch.setattr(file_util, "Requests", lambda *a, **k: MagicMock(get=download))
    monkeypatch.setattr(file_util, "scan_content_safe", AsyncMock())
    monkeypatch.setattr(file_util, "TEMP_DIR", tmp_path / "temp")
    context = ExecutionContext(user_id="user-1", graph_exec_id="exec-cut")

    saved = await AIMusicGeneratorBlock()._save_track(TRACK_URL, context, cut_at=5)

    assert saved.startswith("data:audio/mpeg;base64,")
    track = tmp_path / "saved.mp3"
    track.write_bytes(base64.b64decode(saved.split(",", 1)[1]))
    length = await ai_music_generator._audio_length(str(track))
    assert length == pytest.approx(5, abs=0.1)
