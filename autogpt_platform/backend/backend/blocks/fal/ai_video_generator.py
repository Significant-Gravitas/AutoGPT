import asyncio
import logging
from enum import Enum

from backend.blocks._base import (
    DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.blocks.fal._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    FalCredentials,
    FalCredentialsField,
    FalCredentialsInput,
)
from backend.data.block import BlockInput
from backend.data.execution import ExecutionContext
from backend.data.model import NodeExecutionStats, SchemaField
from backend.util.file import store_media_file
from backend.util.request import ClientResponseError, Requests
from backend.util.type import MediaFileType

logger = logging.getLogger(__name__)


class FalModel(str, Enum):
    @classmethod
    def _missing_(cls, value: object) -> "FalModel | None":
        """A node saved on a model FAL no longer serves runs on its replacement
        (``RETIRED_FAL_MODELS``)."""
        return _replacement_for(value)

    LTX_2_5_FAST = "lightricks/ltx-2.5/text-to-video/fast"
    VEO3 = "fal-ai/veo3"


# Models this block offered that FAL has removed (its queue answers 404 for
# both), and what a node saved on one runs on: the cheapest model it offers.
RETIRED_FAL_MODELS: dict[str, FalModel] = {
    "fal-ai/mochi-v1": FalModel.LTX_2_5_FAST,
    "fal-ai/luma-dream-machine": FalModel.LTX_2_5_FAST,
}

# The clip lengths, in seconds, each model takes (fal's API docs; LTX-2.5 Fast's
# at the 1080p and 25 fps this block asks for).
MODEL_DURATIONS: dict[FalModel, tuple[int, ...]] = {
    FalModel.LTX_2_5_FAST: (6, 8, 10, 12, 14, 16, 18, 20),
    FalModel.VEO3: (4, 6, 8),
}

# What FAL made a Veo 3 node saved before the block took a length: its own default.
VEO3_SAVED_DURATION = 8

# fal's price in cents per second of video, for what this block asks each model
# for: LTX-2.5 Fast at 1080p; Veo 3 with sound, the higher of the two figures its
# model page gives, as fal's pricing API needs a key.
MODEL_CENTS_PER_SECOND: dict[FalModel, int] = {
    FalModel.LTX_2_5_FAST: 13,
    FalModel.VEO3: 75,
}

# Logged at ERROR, so Sentry sees each length a model can't make.
DURATION_MOVED = "AI Video Generator ran a length the model makes, not the one asked"


class AIVideoGeneratorBlock(Block):
    direct_run_timeout_seconds = DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS

    class Input(BlockSchemaInput):
        prompt: str = SchemaField(
            description="Description of the video to generate.",
            placeholder="A dog running in a field.",
        )
        model: FalModel = SchemaField(
            title="FAL Model",
            default=FalModel.LTX_2_5_FAST,
            description="The FAL model to use for video generation.",
        )
        duration: int = SchemaField(
            title="Duration",
            default=6,
            description="Video length in seconds: 6 to 20 in steps of 2 on LTX-2.5 "
            "Fast, 4, 6 or 8 on Veo 3. Any other length runs at the nearest one.",
        )
        credentials: FalCredentialsInput = FalCredentialsField()

        @classmethod
        def read_saved_input(cls, data: BlockInput) -> BlockInput:
            """A Veo 3 node saved without a length shows the 8 s it runs."""
            if "duration" in data or data.get("model") != FalModel.VEO3:
                return data
            return {**data, "duration": VEO3_SAVED_DURATION}

        @classmethod
        def validate_data(
            cls,
            data: BlockInput,
            exclude_fields: set[str] | None = None,
        ) -> str | None:
            """Check a saved retired model as its replacement, on a copy: the JSON
            schema lists only current models, so it would refuse the saved value."""
            replacement = _replacement_for(data.get("model"))
            if replacement is not None:
                data = {**data, "model": replacement.value}
            return super().validate_data(data, exclude_fields=exclude_fields)

    class Output(BlockSchemaOutput):
        video_url: str = SchemaField(description="The URL of the generated video.")
        error: str = SchemaField(
            description="Error message if video generation failed."
        )
        logs: list[str] = SchemaField(
            description="Generation progress logs.",
        )

    def __init__(self):
        super().__init__(
            id="530cf046-2ce0-4854-ae2c-659db17c7a46",
            description="Generate videos using FAL AI models.",
            categories={BlockCategory.AI},
            input_schema=self.Input,
            output_schema=self.Output,
            test_input={
                "prompt": "A dog running in a field.",
                "model": FalModel.LTX_2_5_FAST,
                "credentials": TEST_CREDENTIALS_INPUT,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                # Output will be a workspace ref or data URI depending on context
                ("video_url", lambda x: x.startswith(("workspace://", "data:"))),
            ],
            test_mock={
                # Use data URI to avoid HTTP requests during tests
                "generate_video": lambda *args, **kwargs: "data:video/mp4;base64,AAAA"
            },
            effect=BlockEffect.WORKSPACE,
        )

    def _get_headers(self, api_key: str) -> dict[str, str]:
        """Get headers for FAL API Requests."""
        return {
            "Authorization": f"Key {api_key}",
            "Content-Type": "application/json",
        }

    async def generate_video(
        self, input_data: Input, credentials: FalCredentials
    ) -> str:
        """Generate video using the specified FAL model."""
        base_url = "https://queue.fal.run"
        api_key = credentials.api_key.get_secret_value()
        headers = self._get_headers(api_key)

        # Submit generation request
        submit_url = f"{base_url}/{input_data.model.value}"
        submit_data: dict[str, str | int | bool] = {"prompt": input_data.prompt}
        duration = _sent_duration(input_data.model, _asked_duration(input_data))
        if input_data.model == FalModel.LTX_2_5_FAST:
            submit_data |= {"duration": duration, "resolution": "1080p"}
        elif input_data.model == FalModel.VEO3:
            submit_data |= {"duration": f"{duration}s", "generate_audio": True}

        seen_logs = set()

        try:
            # Submit request to queue
            submit_response = await Requests().post(
                submit_url, headers=headers, json=submit_data
            )
            request_data = submit_response.json()

            # Get request_id and urls from initial response
            request_id = request_data.get("request_id")
            status_url = request_data.get("status_url")
            result_url = request_data.get("response_url")

            if not all([request_id, status_url, result_url]):
                raise ValueError("Missing required data in submission response")
            # fal bills the clip once it has the job, however the run ends.
            self.merge_stats(_clip_cost(input_data.model, duration))

            # Ensure status_url is a string
            if not isinstance(status_url, str):
                raise ValueError("Invalid status URL format")

            # Ensure result_url is a string
            if not isinstance(result_url, str):
                raise ValueError("Invalid result URL format")

            # Poll for status with exponential backoff
            max_attempts = 30
            attempt = 0
            base_wait_time = 5

            while attempt < max_attempts:
                status_response = await Requests().get(
                    f"{status_url}?logs=1", headers=headers
                )
                status_data = status_response.json()

                # Process new logs only
                logs = status_data.get("logs", [])
                if logs and isinstance(logs, list):
                    for log in logs:
                        if isinstance(log, dict):
                            # Create a unique key for this log entry
                            log_key = (
                                f"{log.get('timestamp', '')}-{log.get('message', '')}"
                            )
                            if log_key not in seen_logs:
                                seen_logs.add(log_key)
                                message = log.get("message", "")
                                if message:
                                    logger.debug(
                                        f"[FAL Generation] [{log.get('level', 'INFO')}] [{log.get('source', '')}] [{log.get('timestamp', '')}] {message}"
                                    )

                status = status_data.get("status")
                if status == "COMPLETED":
                    # Get the final result
                    result_response = await Requests().get(result_url, headers=headers)
                    result_data = result_response.json()

                    if "video" not in result_data or not isinstance(
                        result_data["video"], dict
                    ):
                        raise ValueError("Invalid response format - missing video data")

                    video_url = result_data["video"].get("url")
                    if not video_url or not isinstance(video_url, str):
                        raise ValueError("No valid video URL in response")

                    return video_url

                elif status == "FAILED":
                    # fal bills output, so a job that made none costs nothing.
                    self.merge_stats(_clip_cost(input_data.model, -duration))
                    error_msg = status_data.get("error", "No error details provided")
                    raise RuntimeError(f"Video generation failed: {error_msg}")
                elif status == "IN_QUEUE":
                    position = status_data.get("queue_position", "unknown")
                    logger.debug(
                        f"[FAL Generation] Status: In queue, position: {position}"
                    )
                elif status == "IN_PROGRESS":
                    logger.debug(
                        "[FAL Generation] Status: Request is being processed..."
                    )
                else:
                    logger.info(f"[FAL Generation] Status: Unknown status: {status}")

                wait_time = min(base_wait_time * (2**attempt), 60)  # Cap at 60 seconds
                await asyncio.sleep(wait_time)
                attempt += 1

            raise RuntimeError("Maximum polling attempts reached")

        except ClientResponseError as e:
            raise RuntimeError(f"API request failed: {str(e)}")

    async def run(
        self,
        input_data: Input,
        *,
        credentials: FalCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        try:
            video_url = await self.generate_video(input_data, credentials)
            # Store the generated video to the user's workspace for persistence
            stored_url = await store_media_file(
                file=MediaFileType(video_url),
                execution_context=execution_context,
                return_format="for_block_output",
            )
            yield "video_url", stored_url
        except Exception as e:
            error_message = str(e)
            yield "error", error_message

    def max_usage(self, input_data: BlockInput) -> NodeExecutionStats | None:
        model = FalModel(input_data["model"])
        return _clip_cost(model, _model_duration(model, int(input_data["duration"])))


def _replacement_for(value: object) -> FalModel | None:
    """The current model a saved retired value runs as; None for any other."""
    return RETIRED_FAL_MODELS.get(value) if isinstance(value, str) else None


def _asked_duration(input_data: "AIVideoGeneratorBlock.Input") -> int:
    """The length a run asks for: its own, else on Veo 3 the 8 s FAL made a node
    saved, or a model linked in, before the block took a length."""
    if "duration" in input_data.model_fields_set or input_data.model != FalModel.VEO3:
        return input_data.duration
    return VEO3_SAVED_DURATION


def _sent_duration(model: FalModel, asked: int) -> int:
    """The length the block asks *model* for; Sentry hears of each one it moves."""
    duration = _model_duration(model, asked)
    if duration != asked:
        logger.error(
            DURATION_MOVED,
            extra={
                "json_fields": {
                    "model": model.value,
                    "asked_seconds": asked,
                    "sent_seconds": duration,
                    "model_lengths": list(MODEL_DURATIONS[model]),
                }
            },
        )
    return duration


def _model_duration(model: FalModel, asked: int) -> int:
    """The length *model* makes nearest to *asked*, the shorter on a tie."""
    lengths = MODEL_DURATIONS[model]
    return min(lengths, key=lambda length: (abs(length - asked), length))


def _clip_cost(model: FalModel, seconds: int) -> NodeExecutionStats:
    """fal's price for a *seconds*-long clip from *model*."""
    return NodeExecutionStats(
        provider_cost=MODEL_CENTS_PER_SECOND[model] * seconds / 100,
        provider_cost_type="cost_usd",
    )
