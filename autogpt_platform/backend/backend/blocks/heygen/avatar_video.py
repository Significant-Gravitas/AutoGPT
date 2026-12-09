from asyncio import sleep
from typing import Any, Literal
from urllib.parse import quote
from uuid import uuid4

from pydantic import BaseModel, SecretStr, ValidationError

from backend.data.execution import ExecutionContext
from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    MediaFileType,
    Requests,
    SchemaField,
    store_media_file,
)
from backend.util.exceptions import BlockExecutionError
from backend.util.request import Response

from ._config import heygen

VIDEOS_URL = "https://api.heygen.com/v3/videos"


class HeyGenVideo(BaseModel):
    """The fields of HeyGen's ``GET /v3/videos/{video_id}`` the block reads."""

    id: str
    status: str
    video_url: str | None = None
    failure_code: str | None = None
    failure_message: str | None = None


class _VideoResponse(BaseModel):
    data: HeyGenVideo


class _CreatedVideo(BaseModel):
    video_id: str


class _CreateVideoResponse(BaseModel):
    data: _CreatedVideo


class _HeyGenError(BaseModel):
    code: str | None = None
    message: str | None = None
    param: str | None = None


class _ErrorResponse(BaseModel):
    error: _HeyGenError | None = None


class CreateHeyGenAvatarVideoBlock(Block):
    """Create a video of a HeyGen avatar speaking a script.

    Uses HeyGen's v3 API: ``POST /v3/videos`` with ``type: "avatar"``, then
    polls ``GET /v3/videos/{video_id}`` until the video is ready.
    """

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = heygen.credentials_field(
            description="Your HeyGen API key, from https://platform.heygen.com/api-keys."
            " HeyGen bills the videos to your HeyGen account.",
        )
        avatar_id: str = SchemaField(
            description="The ID of the HeyGen avatar look to use",
            placeholder="Angela-inTshirt-20220820",
        )
        script: str = SchemaField(
            description="The script the avatar will speak",
            placeholder="Welcome to AutoGPT",
            min_length=1,
        )
        voice_id: str | None = SchemaField(
            description="The HeyGen voice ID to use. Leave empty to use the "
            "avatar's default voice.",
            default=None,
        )
        title: str | None = SchemaField(
            description="A title for the video in your HeyGen account",
            default=None,
            advanced=True,
        )
        resolution: Literal["4k", "1080p", "720p"] = SchemaField(
            description="Output video resolution. 4k works only with some avatars.",
            default="1080p",
        )
        aspect_ratio: Literal["auto", "16:9", "9:16", "4:5", "5:4", "1:1"] = (
            SchemaField(
                description="Output video aspect ratio. Auto keeps the avatar's own.",
                default="auto",
            )
        )
        output_format: Literal["mp4", "webm"] = SchemaField(
            description="Output file format. webm gives a transparent background "
            "and needs an avatar that supports it.",
            default="mp4",
            advanced=True,
        )
        max_polling_attempts: int = SchemaField(
            description="How many times to check whether the video is ready "
            "before giving up",
            default=90,
            ge=5,
            le=360,
            advanced=True,
        )
        polling_interval: int = SchemaField(
            description="Seconds between checks on whether the video is ready",
            default=10,
            ge=5,
            le=60,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        video_url: str = SchemaField(description="The created video")

    def __init__(self):
        super().__init__(
            id="fa1f093e-e425-4a30-8bad-b00f758a33b8",
            description="Creates a video of a HeyGen avatar speaking your script.",
            categories={BlockCategory.AI, BlockCategory.MULTIMEDIA},
            input_schema=CreateHeyGenAvatarVideoBlock.Input,
            output_schema=CreateHeyGenAvatarVideoBlock.Output,
            effect=BlockEffect.EXTERNAL_JUDGED,
            test_input={
                "credentials": heygen.get_test_credentials().model_dump(),
                "avatar_id": "Angela-inTshirt-20220820",
                "script": "Welcome to AutoGPT",
                "voice_id": "1bd001e7e50f421d891986aad5158bc8",
                "max_polling_attempts": 5,
                "polling_interval": 5,
            },
            test_credentials=heygen.get_test_credentials(),
            test_output=[
                ("video_url", lambda x: x.startswith(("workspace://", "data:"))),
            ],
            test_mock={
                "create_video": lambda *args, **kwargs: "test-video-id",
                # A data URI keeps store_media_file off the network.
                "get_video": lambda *args, **kwargs: HeyGenVideo(
                    id="test-video-id",
                    status="completed",
                    video_url="data:video/mp4;base64,AAAA",
                ),
            },
        )

    async def create_video(
        self, api_key: SecretStr, payload: dict[str, Any], idempotency_key: str
    ) -> str:
        """Start rendering a video and return its HeyGen video ID."""
        # A retried POST carries the same Idempotency-Key, so HeyGen replays
        # the first response instead of rendering (and billing) a second video.
        response = await Requests(raise_for_status=False, retry_max_attempts=3).post(
            VIDEOS_URL,
            json=payload,
            headers={
                "accept": "application/json",
                "x-api-key": api_key.get_secret_value(),
                "Idempotency-Key": idempotency_key,
            },
        )
        if not response.ok:
            raise self._api_error("start the video", response)
        try:
            return _CreateVideoResponse.model_validate_json(
                response.content
            ).data.video_id
        except ValidationError:
            raise self._unreadable_response("starting the video")

    async def get_video(self, api_key: SecretStr, video_id: str) -> HeyGenVideo:
        """Fetch the video's current status from HeyGen."""
        response = await Requests(raise_for_status=False, retry_max_attempts=3).get(
            f"{VIDEOS_URL}/{quote(video_id, safe='')}",
            headers={
                "accept": "application/json",
                "x-api-key": api_key.get_secret_value(),
            },
        )
        if not response.ok:
            raise self._api_error("check on the video", response)
        try:
            return _VideoResponse.model_validate_json(response.content).data
        except ValidationError:
            raise self._unreadable_response("checking on the video")

    async def run(
        self,
        input_data: Input,
        *,
        credentials: APIKeyCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        payload: dict[str, Any] = {
            "type": "avatar",
            "avatar_id": input_data.avatar_id,
            "script": input_data.script,
            "resolution": input_data.resolution,
            "aspect_ratio": input_data.aspect_ratio,
            "output_format": input_data.output_format,
        }
        if input_data.voice_id:
            payload["voice_id"] = input_data.voice_id
        if input_data.title:
            payload["title"] = input_data.title

        video_id = await self.create_video(credentials.api_key, payload, str(uuid4()))

        for attempt in range(input_data.max_polling_attempts):
            if attempt:
                await sleep(input_data.polling_interval)
            video = await self.get_video(credentials.api_key, video_id)
            if video.status == "failed":
                reason = (
                    video.failure_message or video.failure_code or "no reason given"
                )
                raise BlockExecutionError(
                    f"HeyGen couldn't render video {video_id}: {reason}",
                    self.name,
                    self.id,
                )
            if video.status != "completed":
                continue
            if not video.video_url:
                raise BlockExecutionError(
                    f"HeyGen finished video {video_id} but sent no link to it.",
                    self.name,
                    self.id,
                )
            stored_url = await store_media_file(
                file=MediaFileType(video.video_url),
                execution_context=execution_context,
                return_format="for_block_output",
            )
            yield "video_url", stored_url
            return

        waited_minutes = round(
            (input_data.max_polling_attempts - 1) * input_data.polling_interval / 60
        )
        raise BlockExecutionError(
            f"HeyGen was still rendering video {video_id} after about "
            f"{waited_minutes} minutes. It may still finish: look for it in your "
            "HeyGen account, or raise max_polling_attempts or polling_interval.",
            self.name,
            self.id,
        )

    def _api_error(self, action: str, response: Response) -> BlockExecutionError:
        try:
            error = _ErrorResponse.model_validate_json(response.content).error
        except ValidationError:
            error = None
        if response.status == 401:
            message = (
                "HeyGen rejected the API key. Check that it's current, or "
                "connect a new one."
            )
        else:
            detail = (error and error.message) or response.reason or "no details"
            field = f" (field: {error.param})" if error and error.param else ""
            message = (
                f"HeyGen couldn't {action} (HTTP {response.status}): {detail}{field}"
            )
        return BlockExecutionError(message, self.name, self.id)

    def _unreadable_response(self, action: str) -> BlockExecutionError:
        return BlockExecutionError(
            f"HeyGen sent a response the block couldn't read while {action}.",
            self.name,
            self.id,
        )
