"""The narration block checks its input video, then adds the narration to it,
in two edits that each work on a copy of their own, so each strips the
video's chapters from its copy before moviepy reads it."""

import asyncio
import subprocess
import time
from datetime import date
from pathlib import Path
from unittest.mock import AsyncMock, patch

import imageio_ffmpeg
import pytest
from moviepy.video.io.ffmpeg_reader import ffmpeg_parse_infos

from backend.blocks.elevenlabs import _voices
from backend.blocks.elevenlabs._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.video.narration import VideoNarrationBlock
from backend.data.execution import ExecutionContext


async def test_a_video_with_chapters_gets_its_narration(
    chaptered_video: Path, ffmpeg_on_path: None, tmp_path: Path
):
    with pytest.raises(OSError):
        ffmpeg_parse_infos(str(chaptered_video))
    block = VideoNarrationBlock()

    with (
        patch(
            "backend.blocks.video.narration.get_exec_file_path",
            side_effect=lambda _graph_exec_id, path: str(tmp_path / path),
        ),
        patch.object(
            VideoNarrationBlock,
            "_store_input_video",
            new=AsyncMock(side_effect=lambda _ctx, file: file),
        ),
        patch.object(
            VideoNarrationBlock,
            "_store_output_video",
            new=AsyncMock(side_effect=lambda _ctx, file: file),
        ),
        patch("backend.blocks.video.narration.ElevenLabs") as elevenlabs,
    ):
        elevenlabs.return_value.text_to_speech.convert.return_value = [
            _spoken_script(tmp_path)
        ]
        outputs = {
            name: value
            async for name, value in block.run(
                VideoNarrationBlock.Input.model_validate(
                    {
                        "credentials": TEST_CREDENTIALS_INPUT,
                        "video_in": chaptered_video.name,
                        "script": "Hello",
                    }
                ),
                credentials=TEST_CREDENTIALS,
                execution_context=ExecutionContext(
                    user_id="user-1", graph_exec_id="run-1", node_exec_id="node-1"
                ),
                node_exec_id="node-1",
            )
        }

    narrated = ffmpeg_parse_infos(str(tmp_path / outputs["video_out"]))
    assert narrated["video_found"]
    assert narrated["audio_found"]


RACHEL = "21m00Tcm4TlvDq8ikWAM"
SARAH, TALIA = "EXAVITQu4vr4xnSDxMaL", "OZ0L6eISlOejga3XjDFt"
CALLUM, LIBRARY_CALLUM = "N2lVS1w4EtoT3dr4eOWO", "5OSluWlAJntR1KG2pWaB"


@pytest.mark.parametrize(
    "today, voice_id, sent",
    [
        pytest.param(date(2026, 12, 30), SARAH, SARAH, id="a day before it expires"),
        pytest.param(date(2026, 12, 31), SARAH, TALIA, id="the day it expires"),
        pytest.param(date(2027, 6, 1), SARAH, TALIA, id="after it expires"),
        pytest.param(
            date(2026, 12, 31), CALLUM, LIBRARY_CALLUM, id="Callum, the day it expires"
        ),
        pytest.param(date(2027, 6, 1), RACHEL, RACHEL, id="the default voice"),
        pytest.param(
            date(2027, 6, 1), "my-clone", "my-clone", id="a voice of one's own"
        ),
    ],
)
def test_an_expired_default_voice_is_sent_as_its_replacement(
    today: date, voice_id: str, sent: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(_voices, "_today", lambda: today)

    with patch("backend.blocks.video.narration.ElevenLabs") as elevenlabs:
        convert = elevenlabs.return_value.text_to_speech.convert
        convert.return_value = [b"mp3"]
        VideoNarrationBlock()._generate_narration_audio(
            "key", "Hello", voice_id, "eleven_multilingual_v2"
        )

    assert convert.call_args.kwargs["voice_id"] == sent


def _spoken_script(tmp_path: Path) -> bytes:
    """An MP3 standing in for the narration ElevenLabs sends back."""
    path = tmp_path / "spoken.mp3"
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    return path.read_bytes()


async def test_slow_tts_does_not_block_the_event_loop(tmp_path: Path):
    """The synchronous ElevenLabs call must run off the executor loop, so
    sibling nodes keep running (and a timeout can fire) while TTS is in
    flight."""
    block = VideoNarrationBlock()

    def slow_convert(**_kwargs):
        time.sleep(0.5)
        return [b"mp3"]

    gaps: list[float] = []

    async def ticker():
        last = time.monotonic()
        while True:
            await asyncio.sleep(0.02)
            now = time.monotonic()
            gaps.append(now - last)
            last = now

    with (
        patch(
            "backend.blocks.video.narration.get_exec_file_path",
            side_effect=lambda _graph_exec_id, path: str(tmp_path / path),
        ),
        patch.object(
            VideoNarrationBlock,
            "_store_input_video",
            new=AsyncMock(side_effect=lambda _ctx, file: file),
        ),
        patch.object(
            VideoNarrationBlock,
            "_store_output_video",
            new=AsyncMock(side_effect=lambda _ctx, file: file),
        ),
        patch.object(
            VideoNarrationBlock, "_check_input_video", new=AsyncMock()
        ),
        patch.object(
            VideoNarrationBlock, "_add_narration_to_video", new=AsyncMock()
        ),
        patch("backend.blocks.video.narration.ElevenLabs") as elevenlabs,
    ):
        elevenlabs.return_value.text_to_speech.convert.side_effect = slow_convert
        tick = asyncio.create_task(ticker())
        try:
            outputs = {
                name: value
                async for name, value in block.run(
                    VideoNarrationBlock.Input.model_validate(
                        {
                            "credentials": TEST_CREDENTIALS_INPUT,
                            "video_in": "in.mp4",
                            "script": "Hello",
                        }
                    ),
                    credentials=TEST_CREDENTIALS,
                    execution_context=ExecutionContext(
                        user_id="user-1", graph_exec_id="run-1", node_exec_id="node-1"
                    ),
                    node_exec_id="node-1",
                )
            }
        finally:
            tick.cancel()

    assert outputs["audio_file"].endswith("_narration.mp3")
    # Directly on the loop the 0.5s TTS would show up as a ~0.5s tick gap.
    assert gaps and max(gaps) < 0.25
