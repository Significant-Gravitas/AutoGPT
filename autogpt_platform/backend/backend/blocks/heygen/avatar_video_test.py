"""Tests for CreateHeyGenAvatarVideoBlock against a mocked HeyGen API.

The block's inline test (test_block.py) covers the happy path with its two
API methods mocked. These tests go one level lower: they fake ``Requests`` so
the real request building, response parsing and error mapping run, and drive
``run`` through HeyGen's statuses, failures and the polling timeout.
"""

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.blocks._base import BlockCostType
from backend.blocks.heygen._config import heygen
from backend.blocks.heygen.avatar_video import CreateHeyGenAvatarVideoBlock
from backend.data.model import APIKeyCredentials
from backend.integrations.credentials_store import DEFAULT_CREDENTIALS
from backend.sdk.cost_integration import get_block_costs
from backend.util.exceptions import BlockExecutionError

MODULE = "backend.blocks.heygen.avatar_video"
API_KEY = "fake-heygen-key"
CREDENTIALS = APIKeyCredentials(
    id="01234567-89ab-cdef-0123-456789abcdef",
    provider="heygen",
    api_key=SecretStr(API_KEY),
    title="HeyGen key",
)


class FakeResponse:
    def __init__(self, status: int, content: bytes, reason: str = "OK"):
        self.status = status
        self.reason = reason
        self.content = content

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300


class FakeHeyGen:
    """Stands in for ``Requests``: records each call, answers from queues."""

    def __init__(
        self,
        create: FakeResponse | None = None,
        polls: list[FakeResponse] | None = None,
    ):
        self.create = create or json_response(
            200, {"data": {"video_id": "vid-1", "status": "waiting"}}
        )
        self.polls = list(polls or [])
        self.client_kwargs: list[dict[str, Any]] = []
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.gets: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, **kwargs: Any) -> "FakeHeyGen":
        self.client_kwargs.append(kwargs)
        return self

    async def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.posts.append((url, kwargs))
        return self.create

    async def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.gets.append((url, kwargs))
        return self.polls.pop(0) if len(self.polls) > 1 else self.polls[0]


def json_response(status: int, body: Any, reason: str = "OK") -> FakeResponse:
    return FakeResponse(status, json.dumps(body).encode(), reason)


def video(status: str, **fields: Any) -> FakeResponse:
    return json_response(200, {"data": {"id": "vid-1", "status": status, **fields}})


def block_input(**overrides: Any) -> CreateHeyGenAvatarVideoBlock.Input:
    return CreateHeyGenAvatarVideoBlock.Input.model_validate(
        {
            "credentials": {
                "provider": "heygen",
                "id": CREDENTIALS.id,
                "type": "api_key",
                "title": CREDENTIALS.title,
            },
            "avatar_id": "avatar-1",
            "script": "Hello there",
            **overrides,
        }
    )


async def run_block(fake: FakeHeyGen, **overrides: Any):
    block = CreateHeyGenAvatarVideoBlock()
    store = AsyncMock(return_value="workspace://video.mp4")
    sleep = AsyncMock()
    with (
        patch(f"{MODULE}.Requests", fake),
        patch(f"{MODULE}.store_media_file", store),
        patch(f"{MODULE}.sleep", sleep),
    ):
        outputs = [
            output
            async for output in block.run(
                block_input(**overrides),
                credentials=CREDENTIALS,
                execution_context=MagicMock(),
            )
        ]
    return outputs, store, sleep


@pytest.mark.asyncio
async def test_renders_the_video_and_stores_it_once_heygen_finishes():
    fake = FakeHeyGen(
        polls=[
            video("pending"),
            video("processing"),
            video("completed", video_url="https://files.heygen.ai/video/vid-1.mp4"),
        ]
    )

    outputs, store, sleep = await run_block(fake)

    assert outputs == [("video_url", "workspace://video.mp4")]
    assert store.await_args.kwargs["file"] == "https://files.heygen.ai/video/vid-1.mp4"
    assert store.await_args.kwargs["return_format"] == "for_block_output"
    assert len(fake.gets) == 3
    assert [call.args for call in sleep.await_args_list] == [(10,), (10,)]


@pytest.mark.asyncio
async def test_sends_the_v3_avatar_request_with_the_users_key():
    fake = FakeHeyGen(polls=[video("completed", video_url="https://x/v.mp4")])

    await run_block(fake, voice_id="voice-1", title="Launch")

    [(url, kwargs)] = fake.posts
    assert url == "https://api.heygen.com/v3/videos"
    assert kwargs["json"] == {
        "type": "avatar",
        "avatar_id": "avatar-1",
        "script": "Hello there",
        "resolution": "1080p",
        "aspect_ratio": "auto",
        "output_format": "mp4",
        "voice_id": "voice-1",
        "title": "Launch",
    }
    assert kwargs["headers"]["x-api-key"] == API_KEY
    assert kwargs["headers"]["Idempotency-Key"]
    assert fake.gets[0][0] == "https://api.heygen.com/v3/videos/vid-1"
    assert fake.gets[0][1]["headers"]["x-api-key"] == API_KEY
    # Throttles and 5xx are retried; the Idempotency-Key makes a retried POST
    # replay the first video instead of creating a second one.
    assert all(
        kwargs == {"raise_for_status": False, "retry_max_attempts": 3}
        for kwargs in fake.client_kwargs
    )


@pytest.mark.asyncio
async def test_leaves_optional_fields_out_when_unset():
    fake = FakeHeyGen(polls=[video("completed", video_url="https://x/v.mp4")])

    await run_block(fake)

    payload = fake.posts[0][1]["json"]
    assert "voice_id" not in payload
    assert "title" not in payload


@pytest.mark.asyncio
async def test_a_failed_render_reports_heygens_reason():
    fake = FakeHeyGen(
        polls=[
            video(
                "failed",
                failure_code="rendering_failed",
                failure_message="Avatar rendering timed out",
            )
        ]
    )

    with pytest.raises(BlockExecutionError, match="Avatar rendering timed out"):
        await run_block(fake)


@pytest.mark.asyncio
async def test_gives_up_after_max_polling_attempts_and_names_the_video():
    fake = FakeHeyGen(polls=[video("processing")])

    with pytest.raises(BlockExecutionError, match="still rendering video vid-1"):
        await run_block(fake, max_polling_attempts=5, polling_interval=30)

    assert len(fake.gets) == 5


@pytest.mark.asyncio
async def test_a_completed_video_without_a_link_is_an_error():
    fake = FakeHeyGen(polls=[video("completed")])

    with pytest.raises(BlockExecutionError, match="sent no link"):
        await run_block(fake)


@pytest.mark.asyncio
async def test_a_rejected_key_asks_for_a_new_one_without_echoing_it():
    fake = FakeHeyGen(
        create=json_response(
            401,
            {
                "error": {
                    "code": "unauthorized",
                    "message": "Invalid or expired API key.",
                }
            },
            reason="Unauthorized",
        )
    )

    with pytest.raises(BlockExecutionError, match="rejected the API key") as error:
        await run_block(fake)

    assert API_KEY not in str(error.value)
    assert fake.gets == []


@pytest.mark.asyncio
async def test_a_refused_request_passes_on_heygens_message_and_field():
    fake = FakeHeyGen(
        create=json_response(
            400,
            {
                "error": {
                    "code": "invalid_parameter",
                    "message": "Avatar not found.",
                    "param": "avatar_id",
                }
            },
            reason="Bad Request",
        )
    )

    with pytest.raises(
        BlockExecutionError,
        match=r"HTTP 400\): Avatar not found\. \(field: avatar_id\)",
    ):
        await run_block(fake)


@pytest.mark.asyncio
async def test_an_error_page_without_json_falls_back_to_the_status():
    fake = FakeHeyGen(
        polls=[FakeResponse(502, b"<html>bad gateway</html>", "Bad Gateway")]
    )

    with pytest.raises(BlockExecutionError, match=r"HTTP 502\): Bad Gateway"):
        await run_block(fake)


@pytest.mark.asyncio
async def test_an_unexpected_success_body_is_a_handled_error():
    fake = FakeHeyGen(create=json_response(200, {"video_id": "top-level"}))

    with pytest.raises(BlockExecutionError, match="couldn't read"):
        await run_block(fake)


def test_heygen_offers_no_platform_key_and_costs_no_credits():
    assert heygen.supported_auth_types == {"api_key"}
    assert heygen.default_credentials == []
    assert not [cred for cred in DEFAULT_CREDENTIALS if cred.provider == "heygen"]
    [cost] = get_block_costs(CreateHeyGenAvatarVideoBlock)
    assert cost.cost_type == BlockCostType.RUN
    assert cost.cost_amount == 0
