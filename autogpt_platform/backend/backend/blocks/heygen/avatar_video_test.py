"""Tests for CreateHeyGenAvatarVideoBlock against a mocked HeyGen API.

The block's inline test (test_block.py) covers the happy path with its two
API methods mocked. These tests go one level lower: they fake ``Requests`` so
the real request building, response parsing and error mapping run, and drive
``run`` through HeyGen's statuses, failures and the polling timeout.
"""

import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from aiohttp import ClientConnectionError
from pydantic import SecretStr

from backend.blocks._base import BlockCostType
from backend.blocks.heygen._config import heygen
from backend.blocks.heygen.avatar_video import (
    MAX_POLLING_SECONDS,
    CreateHeyGenAvatarVideoBlock,
)
from backend.data.execution import ExecutionContext
from backend.data.model import APIKeyCredentials
from backend.integrations.credentials_store import DEFAULT_CREDENTIALS
from backend.sdk.cost_integration import get_block_costs
from backend.util.exceptions import BlockExecutionError
from backend.util.request import HTTPClientError, UnresolvableHostError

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


class FakeClock:
    """The block's ``monotonic``; the faked ``sleep`` and slow checks move it."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


class FakeHeyGen:
    """Stands in for ``Requests``: records each call, answers from queues."""

    def __init__(
        self,
        create: FakeResponse | None = None,
        polls: list[FakeResponse] | None = None,
        creates: list[FakeResponse] | None = None,
        unreachable_gets: int = 0,
        unresolvable_gets: int = 0,
        unanswered_posts: int = 0,
        check_seconds: float = 0,
    ):
        self.creates = list(
            creates
            or [
                create
                or json_response(
                    200, {"data": {"video_id": "vid-1", "status": "waiting"}}
                )
            ]
        )
        self.polls = list(polls or [])
        # The first this-many status checks fail to connect at all.
        self.unreachable_gets = unreachable_gets
        # Or, set by a test, time out.
        self.timed_out_gets = 0
        # Then this-many more fail the DNS lookup.
        self.unresolvable_gets = unresolvable_gets
        # The first this-many creates time out without an answer.
        self.unanswered_posts = unanswered_posts
        # How long each status check takes on the clock.
        self.check_seconds = check_seconds
        self.clock = FakeClock()
        self.client_kwargs: list[dict[str, Any]] = []
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.gets: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, **kwargs: Any) -> "FakeHeyGen":
        self.client_kwargs.append(kwargs)
        return self

    async def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.posts.append((url, kwargs))
        if len(self.posts) <= self.unanswered_posts:
            raise TimeoutError()
        return self.creates.pop(0) if len(self.creates) > 1 else self.creates[0]

    async def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.gets.append((url, kwargs))
        self.clock.now += self.check_seconds
        if len(self.gets) <= self.timed_out_gets:
            raise TimeoutError()
        if len(self.gets) <= self.unreachable_gets:
            raise ClientConnectionError("connection reset")
        if len(self.gets) <= self.unreachable_gets + self.unresolvable_gets:
            raise UnresolvableHostError("Unable to resolve IP address for hostname")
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


async def run_block(
    fake: FakeHeyGen,
    store: AsyncMock | None = None,
    context: ExecutionContext | None = None,
    **overrides: Any,
):
    block = CreateHeyGenAvatarVideoBlock()
    store = store or AsyncMock(return_value="workspace://video.mp4")
    sleep = AsyncMock(side_effect=fake.clock.sleep)
    with (
        patch(f"{MODULE}.Requests", fake),
        patch(f"{MODULE}.store_media_file", store),
        patch(f"{MODULE}.sleep", sleep),
        patch(f"{MODULE}.monotonic", fake.clock),
    ):
        outputs = [
            output
            async for output in block.run(
                block_input(**overrides),
                credentials=CREDENTIALS,
                execution_context=context or ExecutionContext(),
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
async def test_4k_asks_for_the_engine_that_renders_it():
    fake = FakeHeyGen(polls=[video("completed", video_url="https://x/v.mp4")])

    await run_block(fake, resolution="4k")

    payload = fake.posts[0][1]["json"]
    assert payload["resolution"] == "4k"
    assert payload["engine"] == {"type": "avatar_iii"}


@pytest.mark.asyncio
async def test_leaves_optional_fields_out_when_unset():
    fake = FakeHeyGen(polls=[video("completed", video_url="https://x/v.mp4")])

    await run_block(fake)

    payload = fake.posts[0][1]["json"]
    assert "voice_id" not in payload
    assert "title" not in payload
    assert "engine" not in payload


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

    with pytest.raises(BlockExecutionError, match="finished video vid-1"):
        await run_block(fake, max_polling_attempts=5, polling_interval=30)

    assert len(fake.gets) == 5


@pytest.mark.asyncio
async def test_polling_stops_within_the_block_time_limit():
    fake = FakeHeyGen(polls=[video("processing")])

    with pytest.raises(BlockExecutionError, match="after about 23 minutes"):
        await run_block(fake, max_polling_attempts=300, polling_interval=60)

    # 23 minutes at one check a minute, plus the first check.
    assert len(fake.gets) == 24
    assert (
        CreateHeyGenAvatarVideoBlock.direct_run_timeout_seconds
        > MAX_POLLING_SECONDS + 60
    )


@pytest.mark.asyncio
async def test_slow_status_checks_count_toward_the_time_limit():
    fake = FakeHeyGen(polls=[video("processing")], check_seconds=50)

    with pytest.raises(BlockExecutionError, match="after about 24 minutes"):
        await run_block(fake, max_polling_attempts=300, polling_interval=10)

    # Each round takes a minute (10 s wait + 50 s check), and no new round
    # starts after 23 minutes: the run ends at most one check past them.
    assert len(fake.gets) == 24
    assert fake.clock.now - 1000.0 <= MAX_POLLING_SECONDS + 50
    assert all(kwargs["timeout"].total == 30 for _, kwargs in fake.gets)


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
        create=FakeResponse(502, b"<html>bad gateway</html>", "Bad Gateway")
    )

    with pytest.raises(BlockExecutionError, match=r"HTTP 502\): Bad Gateway"):
        await run_block(fake)


@pytest.mark.asyncio
async def test_status_checks_ride_out_heygen_being_unreachable():
    fake = FakeHeyGen(
        unreachable_gets=1,
        unresolvable_gets=1,
        polls=[
            FakeResponse(503, b"", "Service Unavailable"),
            video("completed", video_url="https://x/v.mp4"),
        ],
    )

    outputs, _, _ = await run_block(fake)

    assert outputs == [("video_url", "workspace://video.mp4")]
    assert len(fake.gets) == 4


@pytest.mark.asyncio
async def test_a_refused_status_check_names_the_video():
    fake = FakeHeyGen(
        polls=[
            json_response(
                404,
                {"error": {"code": "not_found", "message": "Video not found."}},
                "Not Found",
            )
        ]
    )

    with pytest.raises(
        BlockExecutionError, match=r"check on video vid-1 \(HTTP 404\): Video not found"
    ):
        await run_block(fake)


@pytest.mark.asyncio
async def test_a_create_still_in_progress_is_asked_again_with_the_same_key():
    in_progress = json_response(
        409,
        {"error": {"code": "request_in_progress", "message": "Retry shortly."}},
        "Conflict",
    )
    fake = FakeHeyGen(
        creates=[
            in_progress,
            json_response(200, {"data": {"video_id": "vid-1", "status": "waiting"}}),
        ],
        polls=[video("completed", video_url="https://x/v.mp4")],
    )

    outputs, _, sleep = await run_block(fake)

    assert outputs == [("video_url", "workspace://video.mp4")]
    keys = {kwargs["headers"]["Idempotency-Key"] for _, kwargs in fake.posts}
    assert len(fake.posts) == 2 and len(keys) == 1
    assert sleep.await_args_list[0].args == (5,)


@pytest.mark.asyncio
async def test_an_unanswered_create_is_resent_with_the_same_key():
    fake = FakeHeyGen(
        unanswered_posts=2, polls=[video("completed", video_url="https://x/v.mp4")]
    )

    outputs, _, _ = await run_block(fake)

    assert outputs == [("video_url", "workspace://video.mp4")]
    keys = {kwargs["headers"]["Idempotency-Key"] for _, kwargs in fake.posts}
    assert len(fake.posts) == 3 and len(keys) == 1


@pytest.mark.asyncio
async def test_a_create_heygen_never_answers_says_to_check_before_rerunning():
    fake = FakeHeyGen(unanswered_posts=4)

    with pytest.raises(BlockExecutionError, match="check your HeyGen account"):
        await run_block(fake)

    assert len(fake.posts) == 4
    assert fake.gets == []


@pytest.mark.asyncio
async def test_a_create_still_in_progress_after_every_resend_says_to_check():
    in_progress = json_response(
        409,
        {"error": {"code": "request_in_progress", "message": "Retry shortly."}},
        "Conflict",
    )
    fake = FakeHeyGen(creates=[in_progress])

    with pytest.raises(BlockExecutionError, match="check your HeyGen account"):
        await run_block(fake)

    assert len(fake.posts) == 4
    assert fake.gets == []


@pytest.mark.asyncio
async def test_a_status_check_that_times_out_is_checked_again():
    fake = FakeHeyGen(polls=[video("completed", video_url="https://x/v.mp4")])
    fake.timed_out_gets = 1

    outputs, _, _ = await run_block(fake)

    assert outputs == [("video_url", "workspace://video.mp4")]
    assert len(fake.gets) == 2


@pytest.mark.asyncio
async def test_polling_that_never_reaches_heygen_says_it_may_be_down():
    fake = FakeHeyGen(unreachable_gets=10)

    with pytest.raises(
        BlockExecutionError, match="didn't answer any of 5 checks on video vid-1"
    ):
        await run_block(fake, max_polling_attempts=5, polling_interval=10)


@pytest.mark.asyncio
async def test_a_key_revoked_mid_render_names_the_video():
    fake = FakeHeyGen(
        polls=[json_response(401, {"error": {"code": "unauthorized"}}, "Unauthorized")]
    )

    with pytest.raises(
        BlockExecutionError, match="rejected the API key .*check on video vid-1"
    ):
        await run_block(fake)


@pytest.mark.asyncio
async def test_the_idempotency_key_is_the_node_run():
    fake = FakeHeyGen(polls=[video("completed", video_url="https://x/v.mp4")])

    await run_block(fake, context=ExecutionContext(node_exec_id="node-exec-1"))

    assert fake.posts[0][1]["headers"]["Idempotency-Key"] == "node-exec-1"


@pytest.mark.asyncio
async def test_a_video_whose_download_fails_names_the_video():
    fake = FakeHeyGen(polls=[video("completed", video_url="https://x/v.mp4")])
    store = AsyncMock(side_effect=HTTPClientError("HTTP 403 Error: Forbidden", 403))

    with pytest.raises(BlockExecutionError, match="video vid-1.*403"):
        await run_block(fake, store=store)


@pytest.mark.asyncio
async def test_a_video_that_cant_be_saved_names_the_video():
    fake = FakeHeyGen(polls=[video("completed", video_url="https://x/v.mp4")])
    store = AsyncMock(side_effect=ValueError("File too large"))

    with pytest.raises(BlockExecutionError, match="video vid-1.*File too large"):
        await run_block(fake, store=store)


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
