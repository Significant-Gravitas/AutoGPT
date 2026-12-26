"""VideoNarrationBlock - Generate AI voice narration and add to video."""

import asyncio
import os
from enum import Enum
from typing import Literal

from backend.blocks._base import (
    DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks.elevenlabs._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    ElevenLabsCredentials,
    ElevenLabsCredentialsInput,
)
from backend.blocks.elevenlabs._voices import serving_voice_id
from backend.blocks.video._render import add_narration_to_video, check_input_video
from backend.blocks.video._utils import VideoMediaStorage, extract_source_name, run_edit
from backend.data.block import BlockInput
from backend.data.execution import ExecutionContext
from backend.data.model import CredentialsField, NodeExecutionStats, SchemaField
from backend.util.exceptions import BlockExecutionError
from backend.util.file import MediaFileType, get_exec_file_path


class NarrationModel(str, Enum):
    """The ElevenLabs models the narration block offers."""

    @classmethod
    def _missing_(cls, value: object) -> "NarrationModel | None":
        """A node saved on a model this list no longer offers runs on its
        replacement (``RETIRED_NARRATION_MODELS``)."""
        return _replacement_for(value)

    MULTILINGUAL_V2 = "eleven_multilingual_v2"
    FLASH_V2_5 = "eleven_flash_v2_5"
    FLASH_V2 = "eleven_flash_v2"


# Models this block offered that ElevenLabs has deprecated, and what a node
# saved on one runs on: the equivalent ElevenLabs names
# (elevenlabs.io/docs/overview/models).
RETIRED_NARRATION_MODELS: dict[str, NarrationModel] = {
    "eleven_turbo_v2_5": NarrationModel.FLASH_V2_5,
    "eleven_turbo_v2": NarrationModel.FLASH_V2,
}


def _replacement_for(value: object) -> NarrationModel | None:
    """The current model a saved retired value runs as; None for any other."""
    return RETIRED_NARRATION_MODELS.get(value) if isinstance(value, str) else None


class VideoNarrationBlock(VideoMediaStorage, Block):
    """Generate AI narration and add to video."""

    direct_run_timeout_seconds = DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS

    class Input(BlockSchemaInput):
        credentials: ElevenLabsCredentialsInput = CredentialsField(
            description="ElevenLabs API key for voice synthesis"
        )
        video_in: MediaFileType = SchemaField(
            description="Input video (URL, data URI, or local path)"
        )
        script: str = SchemaField(description="Narration script text")
        voice_id: str = SchemaField(
            description="ElevenLabs voice ID",
            default="21m00Tcm4TlvDq8ikWAM",  # Rachel
        )
        model_id: NarrationModel = SchemaField(
            title="Model Id",
            description="ElevenLabs TTS model",
            default=NarrationModel.MULTILINGUAL_V2,
        )
        mix_mode: Literal["replace", "mix", "ducking"] = SchemaField(
            description="How to combine with original audio. 'ducking' applies stronger attenuation than 'mix'.",
            default="ducking",
        )
        narration_volume: float = SchemaField(
            description="Narration volume (0.0 to 2.0)",
            default=1.0,
            ge=0.0,
            le=2.0,
            advanced=True,
        )
        original_volume: float = SchemaField(
            description="Original audio volume when mixing (0.0 to 1.0)",
            default=0.3,
            ge=0.0,
            le=1.0,
            advanced=True,
        )

        @classmethod
        def validate_data(
            cls,
            data: BlockInput,
            exclude_fields: set[str] | None = None,
        ) -> str | None:
            """Check a node saved on a retired model as its replacement: the
            JSON schema lists only the current models, so it would refuse the
            saved value before the ``model_id`` field resolves it.
            Works on a copy, so the caller's data keeps the saved value."""
            replacement = _replacement_for(data.get("model_id"))
            if replacement is not None:
                data = {**data, "model_id": replacement.value}
            return super().validate_data(data, exclude_fields=exclude_fields)

    class Output(BlockSchemaOutput):
        video_out: MediaFileType = SchemaField(
            description="Video with narration (path or data URI)"
        )
        audio_file: MediaFileType = SchemaField(
            description="Generated audio file (path or data URI)"
        )

    def __init__(self):
        super().__init__(
            id="3d036b53-859c-4b17-9826-ca340f736e0e",
            description="Generate AI narration and add to video",
            categories={BlockCategory.MULTIMEDIA, BlockCategory.AI},
            input_schema=self.Input,
            output_schema=self.Output,
            test_input={
                "video_in": "/tmp/test.mp4",
                "script": "Hello world",
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[("video_out", str), ("audio_file", str)],
            test_mock={
                "_check_input_video": lambda *args: None,
                "_generate_narration_audio": lambda *args: b"mock audio content",
                "_add_narration_to_video": lambda *args: None,
                "_store_input_video": lambda *args, **kwargs: "test.mp4",
                "_store_output_video": lambda *args, **kwargs: "narrated_test.mp4",
            },
            effect=BlockEffect.WORKSPACE,
        )

    # Models that consume 0.5 credits per character (v2.5 tier). All other
    # models default to 1.0 credit per character.
    _HALF_RATE_MODELS = {"eleven_flash_v2_5", "eleven_turbo_v2_5"}
    # ElevenLabs Starter plan: $5 / 30K credits = $0.000167 / credit.
    _USD_PER_CREDIT = 0.000167

    def max_usage(self, input_data: BlockInput) -> NodeExecutionStats | None:
        return self._script_cost(
            input_data.get("script") or "", input_data.get("model_id") or ""
        )

    def _record_script_cost(self, script: str, model_id: str) -> None:
        """Emit provider_cost (USD) for the narration run so the COST_USD
        resolver can bill real ElevenLabs spend."""
        self.merge_stats(self._script_cost(script, model_id))

    def _script_cost(self, script: str, model_id: str) -> NodeExecutionStats:
        """Flash/Turbo v2.5 bill at half the char rate of Multilingual/Turbo v2."""
        credits_per_char = 0.5 if model_id in self._HALF_RATE_MODELS else 1.0
        return NodeExecutionStats(
            provider_cost=len(script) * self._USD_PER_CREDIT * credits_per_char,
            provider_cost_type="cost_usd",
        )

    async def _check_input_video(self, video_abspath: str) -> None:
        """Strip chapters and check the frame size, before any narration is paid for."""
        await run_edit(self, check_input_video, [video_abspath])

    def _generate_narration_audio(
        self, api_key: str, script: str, voice_id: str, model_id: str
    ) -> bytes:
        """Generate narration audio via ElevenLabs API."""
        from elevenlabs import ElevenLabs

        client = ElevenLabs(api_key=api_key)
        audio_generator = client.text_to_speech.convert(
            voice_id=serving_voice_id(voice_id),
            text=script,
            model_id=model_id,
        )
        # The SDK returns a generator, collect all chunks
        return b"".join(audio_generator)

    async def _add_narration_to_video(
        self,
        video_abspath: str,
        audio_abspath: str,
        output_abspath: str,
        mix_mode: str,
        narration_volume: float,
        original_volume: float,
    ) -> None:
        """Add narration audio to video. Extracted for testability."""
        await run_edit(
            self,
            add_narration_to_video,
            [video_abspath, audio_abspath],
            output_abspath,
            mix_mode,
            narration_volume,
            original_volume,
        )

    async def run(
        self,
        input_data: Input,
        *,
        credentials: ElevenLabsCredentials,
        execution_context: ExecutionContext,
        node_exec_id: str,
        **kwargs,
    ) -> BlockOutput:
        try:
            assert execution_context.graph_exec_id is not None

            # Store the input video locally
            local_video_path = await self._store_input_video(
                execution_context, input_data.video_in
            )
            video_abspath = get_exec_file_path(
                execution_context.graph_exec_id, local_video_path
            )

            await self._check_input_video(video_abspath)

            # Generate narration audio via ElevenLabs. The SDK client is
            # synchronous and streams the response, so run it in a worker
            # thread: calling it directly would block the executor's shared
            # event loop (stalling sibling nodes and delaying the block's
            # time limit / stop handling) until ElevenLabs answers.
            audio_content = await asyncio.to_thread(
                self._generate_narration_audio,
                credentials.api_key.get_secret_value(),
                input_data.script,
                input_data.voice_id,
                input_data.model_id.value,
            )

            self._record_script_cost(input_data.script, input_data.model_id.value)

            # Save audio to exec file path
            audio_filename = MediaFileType(f"{node_exec_id}_narration.mp3")
            audio_abspath = get_exec_file_path(
                execution_context.graph_exec_id, audio_filename
            )
            os.makedirs(os.path.dirname(audio_abspath), exist_ok=True)
            with open(audio_abspath, "wb") as f:
                f.write(audio_content)

            # Add narration to video
            source = extract_source_name(local_video_path)
            output_filename = MediaFileType(f"{node_exec_id}_narrated_{source}.mp4")
            output_abspath = get_exec_file_path(
                execution_context.graph_exec_id, output_filename
            )

            await self._add_narration_to_video(
                video_abspath,
                audio_abspath,
                output_abspath,
                input_data.mix_mode,
                input_data.narration_volume,
                input_data.original_volume,
            )

            # Return as workspace path or data URI based on context
            video_out = await self._store_output_video(
                execution_context, output_filename
            )
            audio_out = await self._store_output_video(
                execution_context, audio_filename
            )

            yield "video_out", video_out
            yield "audio_file", audio_out

        except Exception as e:
            raise BlockExecutionError(
                message=f"Failed to add narration: {e}",
                block_name=self.name,
                block_id=str(self.id),
            ) from e
