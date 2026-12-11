import logging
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
from backend.data.execution import ExecutionContext
from backend.data.model import (
    APIKeyCredentials,
    CredentialsField,
    CredentialsMetaInput,
    SchemaField,
)
from backend.integrations.providers import ProviderName
from backend.util.exceptions import BlockExecutionError
from backend.util.file import store_media_file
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


MUSICGEN_MODEL = "meta/musicgen"
MUSICGEN_VERSION = "671ac645ce5e552cc63a54a2bbff63fcf798043055d2dac5fc9e36a837eedcfb"

# What Replicate answers for a rejected key, bad inputs or a rate limit: the
# user's to fix. Anything else, such as our own key out of credit, is ours.
_USER_ERRORS = (401, 403, 422, 429)


# Model version enum
class MusicGenModelVersion(str, Enum):
    STEREO_LARGE = "stereo-large"
    MELODY_LARGE = "melody-large"
    LARGE = "large"


# Audio format enum
class AudioFormat(str, Enum):
    WAV = "wav"
    MP3 = "mp3"


# Normalization strategy enum
class NormalizationStrategy(str, Enum):
    LOUDNESS = "loudness"
    CLIP = "clip"
    PEAK = "peak"
    RMS = "rms"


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
            description="A description of the music you want to generate",
            placeholder="e.g., 'An upbeat electronic dance track with heavy bass'",
            title="Prompt",
        )
        music_gen_model_version: MusicGenModelVersion = SchemaField(
            description="Model to use for generation",
            default=MusicGenModelVersion.STEREO_LARGE,
            title="Model Version",
        )
        duration: int = SchemaField(
            description="Duration of the generated audio in seconds",
            default=8,
            title="Duration",
        )
        temperature: float = SchemaField(
            description="Controls the 'conservativeness' of the sampling process. Higher temperature means more diversity",
            default=1.0,
            title="Temperature",
        )
        top_k: int = SchemaField(
            description="Reduces sampling to the k most likely tokens",
            default=250,
            title="Top K",
        )
        top_p: float = SchemaField(
            description="Reduces sampling to tokens with cumulative probability of p. When set to 0 (default), top_k sampling is used",
            default=0.0,
            title="Top P",
        )
        classifier_free_guidance: int = SchemaField(
            description="Increases the influence of inputs on the output. Higher values produce lower-variance outputs that adhere more closely to inputs",
            default=3,
            title="Classifier Free Guidance",
        )
        output_format: AudioFormat = SchemaField(
            description="Output format for generated audio",
            default=AudioFormat.WAV,
            title="Output Format",
        )
        normalization_strategy: NormalizationStrategy = SchemaField(
            description="Strategy for normalizing audio",
            default=NormalizationStrategy.LOUDNESS,
            title="Normalization Strategy",
        )

    class Output(BlockSchemaOutput):
        result: MediaFileType = SchemaField(description="The generated audio file")

    def __init__(self):
        super().__init__(
            id="44f6c8ad-d75c-4ae1-8209-aad1c0326928",
            description="This block generates music using Meta's MusicGen model on Replicate.",
            categories={BlockCategory.AI},
            input_schema=AIMusicGeneratorBlock.Input,
            output_schema=AIMusicGeneratorBlock.Output,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "prompt": "An upbeat electronic dance track with heavy bass",
                "music_gen_model_version": MusicGenModelVersion.STEREO_LARGE,
                "duration": 8,
                "temperature": 1.0,
                "top_k": 250,
                "top_p": 0.0,
                "classifier_free_guidance": 3,
                "output_format": AudioFormat.WAV,
                "normalization_strategy": NormalizationStrategy.LOUDNESS,
            },
            test_output=[("result", "workspace://track#audio/x-wav")],
            test_mock={
                "run_model": lambda *args, **kwargs: (
                    "https://replicate.delivery/track/out.wav"
                ),
                "_save_track": lambda *args, **kwargs: "workspace://track#audio/x-wav",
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
        # Each prediction is billed, so a failed one isn't tried again.
        track_url = await self.run_model(
            api_key=credentials.api_key,
            music_gen_model_version=input_data.music_gen_model_version,
            prompt=input_data.prompt,
            duration=input_data.duration,
            temperature=input_data.temperature,
            top_k=input_data.top_k,
            top_p=input_data.top_p,
            classifier_free_guidance=input_data.classifier_free_guidance,
            output_format=input_data.output_format,
            normalization_strategy=input_data.normalization_strategy,
        )
        yield "result", await self._save_track(track_url, execution_context)

    async def _save_track(
        self, track_url: str, execution_context: ExecutionContext
    ) -> MediaFileType:
        """Save the track to the user's workspace: Replicate deletes its copy
        after 24 hours. The track is paid for by now, so if it can't be saved
        the run still gives Replicate's link. Only a file the virus scanner
        flags fails it."""
        try:
            return await store_media_file(
                file=MediaFileType(track_url),
                execution_context=execution_context,
                return_format="for_block_output",
            )
        except VirusDetectedError:
            raise
        except Exception:
            logger.warning("Could not save the generated track", exc_info=True)
            return MediaFileType(track_url)

    async def run_model(
        self,
        api_key: SecretStr,
        music_gen_model_version: MusicGenModelVersion,
        prompt: str,
        duration: int,
        temperature: float,
        top_k: int,
        top_p: float,
        classifier_free_guidance: int,
        output_format: AudioFormat,
        normalization_strategy: NormalizationStrategy,
    ) -> str:
        model_inputs = {
            "prompt": prompt,
            "music_gen_model_version": music_gen_model_version,
            "duration": duration,
            "temperature": temperature,
            "top_k": top_k,
            "top_p": top_p,
            "classifier_free_guidance": classifier_free_guidance,
            "output_format": output_format,
            "normalization_strategy": normalization_strategy,
        }
        try:
            prediction = await run_prediction(
                api_key, MUSICGEN_MODEL, model_inputs, version=MUSICGEN_VERSION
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
