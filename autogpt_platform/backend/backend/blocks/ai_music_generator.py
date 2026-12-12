import asyncio
import logging
import os
import re
import shutil
from enum import Enum
from typing import Literal

from pydantic import SecretStr

from backend.api.features.store.exceptions import VirusDetectedError
from backend.blocks._base import (
    DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks.replicate._helper import (
    ReplicateAPIError,
    ReplicatePredictionError,
    run_prediction,
)
from backend.data.block import BlockInput
from backend.data.execution import ExecutionContext
from backend.data.model import (
    APIKeyCredentials,
    CredentialsField,
    CredentialsMetaInput,
    SchemaField,
)
from backend.integrations.providers import ProviderName
from backend.util.exceptions import BlockExecutionError
from backend.util.file import get_exec_file_path, store_media_file
from backend.util.type import MediaFileType

logger = logging.getLogger(__name__)

TEST_CREDENTIALS = APIKeyCredentials(
    id="01234567-89ab-cdef-0123-456789abcdef",
    provider="replicate",
    api_key=SecretStr("mock-replicate-api-key"),
    title="Mock Replicate API key",
    expires_at=None,
)
TEST_CREDENTIALS_INPUT = {
    "provider": TEST_CREDENTIALS.provider,
    "id": TEST_CREDENTIALS.id,
    "type": TEST_CREDENTIALS.type,
    "title": TEST_CREDENTIALS.type,
}

# What Replicate answers for a rejected key, bad inputs or a rate limit: the
# user's to fix. Anything else, such as our own key out of credit, is ours.
_USER_ERRORS = (401, 403, 422, 429)

# Longest track either model makes: Lyria 3.5 about 3 minutes, Stable Audio
# 2.5 up to 190 seconds.
MAX_DURATION_SECONDS = 180

# Lyria takes the length from the prompt and often runs past it (30 seconds
# asked gave about 60 on dev), so a longer track is cut there, fading out over
# its last seconds.
_FADE_OUT_SECONDS = 3.0
# A track this little past the length asked is kept whole.
_LENGTH_TOLERANCE_SECONDS = 1.0


class MusicModel(str, Enum):
    @classmethod
    def _missing_(cls, value: object) -> "MusicModel | None":
        """A node saved on a MusicGen version, which this block no longer
        offers, runs on Lyria 3.5 (``RETIRED_MUSIC_MODELS``)."""
        return RETIRED_MUSIC_MODELS.get(value) if isinstance(value, str) else None

    LYRIA_3_5 = "Google Lyria 3.5"
    STABLE_AUDIO_2_5 = "Stable Audio 2.5"

    @property
    def replicate_name(self) -> str:
        return {
            MusicModel.LYRIA_3_5: "google/lyria-3.5",
            MusicModel.STABLE_AUDIO_2_5: "stability-ai/stable-audio-2.5",
        }[self]


# The MusicGen versions this block offered, and what a node saved on one runs
# on.
RETIRED_MUSIC_MODELS: dict[str, MusicModel] = {
    "stereo-large": MusicModel.LYRIA_3_5,
    "melody-large": MusicModel.LYRIA_3_5,
    "large": MusicModel.LYRIA_3_5,
}


class AudioFormat(str, Enum):
    WAV = "wav"
    MP3 = "mp3"


# Only MusicGen read this; kept so saved blocks still validate.
class NormalizationStrategy(str, Enum):
    LOUDNESS = "loudness"
    CLIP = "clip"
    PEAK = "peak"
    RMS = "rms"


_NOT_USED = "Not used: only the retired MusicGen model read this setting."


class AIMusicGeneratorBlock(Block):
    direct_run_timeout_seconds = DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput[
            Literal[ProviderName.REPLICATE], Literal["api_key"]
        ] = CredentialsField(
            description="The Replicate integration can be used with "
            "any API key with sufficient permissions for the blocks it is used on.",
        )
        prompt: str = SchemaField(
            description=(
                "A description of the music: genre, mood, instruments and "
                "tempo. For Google Lyria 3.5 it can also hold lyrics."
            ),
            placeholder="e.g., 'An upbeat electronic dance track with heavy bass'",
            title="Prompt",
        )
        # Named for the MusicGen version it once picked, so saved blocks keep
        # their setting; a MusicGen value reads as Lyria 3.5.
        music_gen_model_version: MusicModel = SchemaField(
            description=(
                "Google Lyria 3.5 makes songs, with or without vocals, and "
                "takes the duration as a target. Stable Audio 2.5 makes "
                "instrumentals and sound effects at the exact duration, as MP3."
            ),
            default=MusicModel.LYRIA_3_5,
            title="Model",
            advanced=False,
        )
        duration: int = SchemaField(
            description=(
                f"Length of the track in seconds, up to {MAX_DURATION_SECONDS}. "
                "A Google Lyria 3.5 track that runs longer fades out there."
            ),
            default=30,
            title="Duration",
            advanced=False,
        )
        vocals: bool = SchemaField(
            description=(
                "Let Google Lyria 3.5 sing. Off, it makes an instrumental. "
                "Stable Audio 2.5 makes instrumentals only."
            ),
            default=False,
            title="Vocals",
            advanced=False,
        )
        output_format: AudioFormat = SchemaField(
            description="File format of the track. Stable Audio 2.5 makes MP3 only.",
            default=AudioFormat.MP3,
            title="Output Format",
        )
        temperature: float = SchemaField(
            description=_NOT_USED, default=1.0, title="Temperature", hidden=True
        )
        top_k: int = SchemaField(
            description=_NOT_USED, default=250, title="Top K", hidden=True
        )
        top_p: float = SchemaField(
            description=_NOT_USED, default=0.0, title="Top P", hidden=True
        )
        classifier_free_guidance: int = SchemaField(
            description=_NOT_USED,
            default=3,
            title="Classifier Free Guidance",
            hidden=True,
        )
        normalization_strategy: NormalizationStrategy = SchemaField(
            description=_NOT_USED,
            default=NormalizationStrategy.LOUDNESS,
            title="Normalization Strategy",
            hidden=True,
        )

        @classmethod
        def validate_data(
            cls,
            data: BlockInput,
            exclude_fields: set[str] | None = None,
        ) -> str | None:
            """Check a node saved on a MusicGen version as Lyria 3.5: the JSON
            schema lists only the current models, so it would refuse the
            saved value before the field resolves it. Works on a copy, so the
            caller's data keeps the saved value."""
            saved = data.get("music_gen_model_version")
            if isinstance(saved, str) and saved in RETIRED_MUSIC_MODELS:
                data = {
                    **data,
                    "music_gen_model_version": RETIRED_MUSIC_MODELS[saved].value,
                }
            return super().validate_data(data, exclude_fields=exclude_fields)

    class Output(BlockSchemaOutput):
        result: MediaFileType = SchemaField(description="The generated audio file")

    def __init__(self):
        super().__init__(
            id="44f6c8ad-d75c-4ae1-8209-aad1c0326928",
            description=(
                "This block makes a music track from a description, with "
                "Google's Lyria or Stability AI's Stable Audio on Replicate."
            ),
            categories={BlockCategory.AI},
            input_schema=AIMusicGeneratorBlock.Input,
            output_schema=AIMusicGeneratorBlock.Output,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "prompt": "An upbeat electronic dance track with heavy bass",
                "music_gen_model_version": MusicModel.LYRIA_3_5,
                "duration": 30,
                "output_format": AudioFormat.MP3,
            },
            test_output=[("result", "workspace://track#audio/mpeg")],
            test_mock={
                "run_model": lambda *args, **kwargs: (
                    "https://replicate.delivery/track/out.mp3"
                ),
                "_save_track": lambda *args, **kwargs: "workspace://track#audio/mpeg",
            },
            test_credentials=TEST_CREDENTIALS,
            effect=BlockEffect.WORKSPACE,
        )

    async def run(
        self,
        input_data: Input,
        *,
        credentials: APIKeyCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        model = input_data.music_gen_model_version
        duration = min(max(input_data.duration, 1), MAX_DURATION_SECONDS)
        # Each prediction is billed, so a failed one isn't tried again.
        track_url = await self.run_model(
            api_key=credentials.api_key,
            model=model,
            model_inputs=model_inputs(
                model,
                prompt=input_data.prompt,
                duration=duration,
                vocals=input_data.vocals,
                output_format=input_data.output_format,
            ),
        )
        yield "result", await self._save_track(
            track_url,
            execution_context,
            cut_at=duration if model == MusicModel.LYRIA_3_5 else None,
        )

    async def _save_track(
        self,
        track_url: str,
        execution_context: ExecutionContext,
        cut_at: int | None = None,
    ) -> MediaFileType:
        """Save the track to the user's workspace: Replicate deletes its copy
        after 24 hours. Given `cut_at`, a track that runs longer is cut there
        first, with a fade-out. The track is paid for by now, so one that
        can't be cut is saved whole, and if it can't be saved the run still
        gives Replicate's link. Only a file the virus scanner flags fails it."""
        try:
            if cut_at is None:
                return await store_media_file(
                    file=MediaFileType(track_url),
                    execution_context=execution_context,
                    return_format="for_block_output",
                )
            local = await store_media_file(
                file=MediaFileType(track_url),
                execution_context=execution_context,
                return_format="for_local_processing",
            )
            assert execution_context.graph_exec_id is not None
            try:
                await cut_to_length(
                    get_exec_file_path(execution_context.graph_exec_id, local), cut_at
                )
            except Exception:
                logger.warning("Could not cut the track to length", exc_info=True)
            return await store_media_file(
                file=local,
                execution_context=execution_context,
                return_format="for_block_output",
            )
        except VirusDetectedError:
            raise
        except Exception:
            logger.warning("Could not save the generated track", exc_info=True)
            return MediaFileType(track_url)

    async def run_model(
        self, api_key: SecretStr, model: MusicModel, model_inputs: dict
    ) -> str:
        try:
            prediction = await run_prediction(
                api_key, model.replicate_name, model_inputs
            )
        except (ReplicateAPIError, ReplicatePredictionError) as e:
            if isinstance(e, ReplicateAPIError) and e.status not in _USER_ERRORS:
                raise
            raise BlockExecutionError(
                message=str(e), block_name=self.name, block_id=self.id
            ) from e
        output = prediction.output
        if not isinstance(output, str) or not output.startswith("https://"):
            raise RuntimeError("Replicate returned no audio file")
        return output


def model_inputs(
    model: MusicModel,
    *,
    prompt: str,
    duration: int,
    vocals: bool,
    output_format: AudioFormat,
) -> dict:
    """What the model on Replicate is sent for the block's settings."""
    if model == MusicModel.STABLE_AUDIO_2_5:
        return {"prompt": prompt, "duration": duration}
    # Lyria has no length or vocals input: it reads both from the prompt, and
    # sings unless told not to (in its prompt guide's words).
    asks = [f"Make the track {duration} seconds long."]
    if not vocals:
        asks.append("Instrumental only, no vocals.")
    return {
        "prompt": f"{prompt.strip()}\n\n{' '.join(asks)}",
        "output_format": output_format.value,
    }


async def cut_to_length(path: str, seconds: float) -> None:
    """Cut the audio file at `path`, in place, to `seconds`, fading out over
    its last few, if it runs more than a second longer; leave it as it is
    otherwise."""
    length = await _audio_length(path)
    if length is None:
        raise RuntimeError("Could not read the track's length")
    if length <= seconds + _LENGTH_TOLERANCE_SECONDS:
        return
    fade = min(_FADE_OUT_SECONDS, seconds / 4)
    stem, extension = os.path.splitext(path)
    cut = f"{stem}.cut{extension}"
    codec = (
        ["-c:a", "libmp3lame", "-b:a", "192k"]
        if extension.lower() == ".mp3"
        else ["-c:a", "pcm_s16le"]
    )
    code, stderr = await _ffmpeg(
        "-y",
        "-i",
        path,
        "-t",
        f"{seconds:.3f}",
        "-af",
        f"afade=t=out:st={seconds - fade:.3f}:d={fade:.3f}",
        *codec,
        cut,
    )
    if code != 0:
        if os.path.exists(cut):
            os.remove(cut)
        raise RuntimeError(f"ffmpeg could not cut the track: {stderr[-500:]}")
    os.replace(cut, path)


async def _audio_length(path: str) -> float | None:
    """The file's length in seconds, as ffmpeg reads it from the header."""
    _, stderr = await _ffmpeg("-i", path)
    match = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if match is None:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def ffmpeg_exe() -> str:
    """The ffmpeg moviepy ships (imageio-ffmpeg's), else the one on the PATH."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        if exe := shutil.which("ffmpeg"):
            return exe
        raise RuntimeError("ffmpeg is not installed")


async def _ffmpeg(*args: str) -> tuple[int | None, str]:
    """Run ffmpeg with `args`; its exit code and what it wrote to stderr. A
    cancelled run kills it."""
    process = await asyncio.create_subprocess_exec(
        ffmpeg_exe(),
        "-hide_banner",
        "-nostdin",
        *args,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        _, stderr = await process.communicate()
    except BaseException:
        if process.returncode is None:
            process.kill()
            await process.wait()
        raise
    return process.returncode, stderr.decode(errors="replace")
