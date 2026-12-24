"""Replicate blocks against an API that answers like Replicate does today.

For official models Replicate answers a new prediction with
``"version": null``, which the replicate SDK 1.x can't parse: the prediction
started (and was billed) but the block failed. The blocks call Replicate over
plain HTTP through ``_helper.run_prediction``. A fake Replicate API,
mounted with an ``httpx.MockTransport`` under the real request code, answers
like the real one, and each block is run through its ``run``.
"""

import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.blocks import ai_image_customizer, ai_image_generator_block, flux_kontext
from backend.blocks.ai_image_customizer import AIImageCustomizerBlock
from backend.blocks.ai_image_generator_block import AIImageGeneratorBlock, ImageGenModel
from backend.blocks.flux_kontext import AIImageEditorBlock, ImageEditorModel
from backend.blocks.replicate import _helper
from backend.blocks.replicate._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.replicate._helper import (
    ReplicateAPIError,
    ReplicateModelNotRunnableError,
    ReplicatePredictionError,
    run_prediction,
)
from backend.blocks.replicate.flux_advanced import ReplicateFluxAdvancedModelBlock
from backend.blocks.replicate.replicate_block import ReplicateModelBlock
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockInputError

IMAGE_URL = "https://replicate.delivery/xezq/out-0.webp"
API_KEY = TEST_CREDENTIALS.api_key


class FakeReplicateAPI:
    """Answers the prediction endpoints like Replicate and records requests.

    A new prediction reports ``statuses[0]``; each poll moves one step along
    ``statuses`` (staying on the last). ``poll_errors`` are answered to the
    first polls, before any status: a response is sent, an exception (such
    as ``httpx.ReadError``) is raised as the transport would.
    """

    def __init__(
        self,
        *,
        statuses: tuple[str, ...] = ("starting", "processing", "succeeded"),
        output: object = (IMAGE_URL,),
        error: str | None = None,
        create_error: httpx.Response | None = None,
        poll_errors: tuple[httpx.Response | Exception, ...] = (),
    ):
        self.statuses = statuses
        self.output = list(output) if isinstance(output, tuple) else output
        self.error = error
        self.create_error = create_error
        self.poll_errors = list(poll_errors)
        self.polls = 0
        self.requests: list[tuple[str, str]] = []
        self.bodies: list[dict] = []

    def _prediction(self, status: str, version: str | None) -> dict:
        finished = status not in ("starting", "processing")
        return {
            "id": "pred-1",
            "model": "black-forest-labs/flux-schnell",
            # What Replicate sends for official models, and what broke the SDK.
            "version": version,
            "status": status,
            "input": {},
            "output": self.output if status == "succeeded" else None,
            "error": self.error if finished else None,
            "logs": "",
            "metrics": {"predict_time": 1.25} if finished else {},
            "urls": {},
        }

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.requests.append((request.method, path))
        self.bodies.append(json.loads(request.content) if request.content else {})
        if request.headers.get("Authorization") != "Bearer mock-replicate-api-key":
            return httpx.Response(401, json={"detail": "Unauthenticated"})

        if request.method == "POST" and path == "/v1/predictions/pred-1/cancel":
            return httpx.Response(200, json=self._prediction("canceled", None))
        if request.method == "POST" and path.endswith("/predictions"):
            if self.create_error is not None:
                return self.create_error
            version = self.bodies[-1].get("version")
            return httpx.Response(201, json=self._prediction(self.statuses[0], version))
        if request.method == "GET" and path == "/v1/predictions/pred-1":
            if self.poll_errors:
                answer = self.poll_errors.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return answer
            self.polls += 1
            status = self.statuses[min(self.polls, len(self.statuses) - 1)]
            return httpx.Response(200, json=self._prediction(status, None))
        return httpx.Response(404, json={"detail": "Not found."})

    @property
    def cancels(self) -> int:
        return self.requests.count(("POST", "/v1/predictions/pred-1/cancel"))


@pytest.fixture
def fake_api(monkeypatch):
    def install(**kwargs) -> FakeReplicateAPI:
        fake = FakeReplicateAPI(**kwargs)
        monkeypatch.setattr(
            _helper, "_transport", lambda: httpx.MockTransport(fake.handler)
        )
        return fake

    monkeypatch.setattr(_helper, "_POLL_SECONDS", 0)
    monkeypatch.setattr(_helper, "_RETRY_BACKOFF_SECONDS", 0)
    return install


# --- the shared helper -------------------------------------------------------


@pytest.mark.asyncio
async def test_official_model_with_null_version_completes(fake_api):
    fake = fake_api()

    prediction = await run_prediction(
        API_KEY, "black-forest-labs/flux-schnell", {"prompt": "a lake"}
    )

    assert prediction.output == [IMAGE_URL]
    assert prediction.metrics == {"predict_time": 1.25}
    assert fake.requests == [
        ("POST", "/v1/models/black-forest-labs/flux-schnell/predictions"),
        ("GET", "/v1/predictions/pred-1"),
        ("GET", "/v1/predictions/pred-1"),
    ]
    assert fake.bodies[0] == {"input": {"prompt": "a lake"}}
    assert fake.cancels == 0


@pytest.mark.asyncio
async def test_pinned_version_runs_through_predictions_endpoint(fake_api):
    fake = fake_api(statuses=("succeeded",))

    await run_prediction(API_KEY, "meta/musicgen", {"prompt": "x"}, version="abc123")

    assert fake.requests == [("POST", "/v1/predictions")]
    assert fake.bodies[0] == {"version": "abc123", "input": {"prompt": "x"}}


@pytest.mark.asyncio
async def test_failed_prediction_raises_with_its_error(fake_api):
    fake = fake_api(
        statuses=("starting", "failed"), error="Prompt was flagged as sensitive"
    )

    with pytest.raises(ReplicatePredictionError, match="flagged as sensitive"):
        await run_prediction(API_KEY, "black-forest-labs/flux-schnell", {})

    # It finished on Replicate's side, so there is nothing to cancel.
    assert fake.cancels == 0


@pytest.mark.asyncio
async def test_canceled_prediction_raises(fake_api):
    fake_api(statuses=("starting", "canceled"))

    with pytest.raises(ReplicatePredictionError, match="canceled"):
        await run_prediction(API_KEY, "black-forest-labs/flux-schnell", {})


@pytest.mark.asyncio
async def test_error_while_waiting_cancels_the_prediction(fake_api):
    fake = fake_api(poll_errors=(httpx.Response(401, json={"detail": "Bad token"}),))

    with pytest.raises(ReplicateAPIError, match="401: Bad token"):
        await run_prediction(API_KEY, "black-forest-labs/flux-schnell", {})

    assert fake.cancels == 1


@pytest.mark.asyncio
async def test_stopping_the_wait_cancels_the_prediction(fake_api):
    """A block timeout or a stopped run cancels the task while it polls."""
    fake = fake_api(statuses=("starting", "processing"))

    async with asyncio.timeout(5):
        task = asyncio.create_task(
            run_prediction(API_KEY, "black-forest-labs/flux-schnell", {})
        )
        while fake.polls == 0:
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert fake.cancels == 1


@pytest.mark.asyncio
async def test_cancel_is_sent_even_if_the_caller_is_cancelled_again(
    fake_api, monkeypatch
):
    fake = fake_api(statuses=("starting", "processing"))
    cancel_started = asyncio.Event()
    release_cancel = asyncio.Event()
    send_cancel = _helper._cancel

    async def slow_cancel(headers, prediction_id):
        cancel_started.set()
        await release_cancel.wait()
        await send_cancel(headers, prediction_id)

    monkeypatch.setattr(_helper, "_cancel", slow_cancel)
    async with asyncio.timeout(5):
        task = asyncio.create_task(
            run_prediction(API_KEY, "black-forest-labs/flux-schnell", {})
        )
        while fake.polls == 0:
            await asyncio.sleep(0)
        task.cancel()
        await cancel_started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        release_cancel.set()
        while _helper._pending_cancels:
            await asyncio.sleep(0)
    assert fake.cancels == 1


@pytest.mark.asyncio
async def test_pinned_version_does_not_check_the_model_name(fake_api):
    fake = fake_api(statuses=("succeeded",))

    await run_prediction(API_KEY, "not a name", {}, version="abc123")

    assert fake.requests == [("POST", "/v1/predictions")]


@pytest.mark.asyncio
async def test_long_error_bodies_are_shortened(fake_api):
    fake_api(create_error=httpx.Response(422, json={"detail": "x" * 5000}))

    with pytest.raises(ReplicateAPIError) as exc_info:
        await run_prediction(API_KEY, "black-forest-labs/flux-schnell", {})

    assert len(str(exc_info.value)) < 600


@pytest.mark.asyncio
async def test_rate_limited_poll_is_retried_after_retry_after(fake_api):
    fake = fake_api(
        poll_errors=(
            httpx.Response(429, headers={"Retry-After": "0"}, json={"detail": "slow"}),
            httpx.Response(503, headers={"Retry-After": "0"}, json={"detail": "busy"}),
        )
    )

    prediction = await run_prediction(API_KEY, "black-forest-labs/flux-schnell", {})

    assert prediction.output == [IMAGE_URL]
    assert fake.cancels == 0


@pytest.mark.asyncio
async def test_poll_connection_error_is_retried(fake_api):
    fake = fake_api(poll_errors=(httpx.ReadError("reset"), httpx.ConnectError("x")))

    prediction = await run_prediction(API_KEY, "black-forest-labs/flux-schnell", {})

    assert prediction.output == [IMAGE_URL]
    assert fake.cancels == 0


@pytest.mark.asyncio
async def test_poll_connection_errors_give_up_and_cancel(fake_api):
    fake = fake_api(
        statuses=("starting", "processing"),
        poll_errors=tuple(
            httpx.ReadError("reset") for _ in range(_helper._RETRY_MAX_ATTEMPTS)
        ),
    )

    with pytest.raises(httpx.ReadError):
        await run_prediction(API_KEY, "black-forest-labs/flux-schnell", {})

    assert fake.requests.count(("GET", "/v1/predictions/pred-1")) == (
        _helper._RETRY_MAX_ATTEMPTS
    )
    assert fake.cancels == 1


@pytest.mark.asyncio
async def test_failed_create_is_not_sent_again(fake_api):
    """A second create would start, and bill, a second prediction."""
    fake = fake_api(
        create_error=httpx.Response(
            503, headers={"Retry-After": "0"}, json={"detail": "busy"}
        )
    )

    with pytest.raises(ReplicateAPIError, match="503"):
        await run_prediction(API_KEY, "black-forest-labs/flux-schnell", {})

    assert fake.requests == [
        ("POST", "/v1/models/black-forest-labs/flux-schnell/predictions")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name", ["flux-schnell", "a/b/c", "owner/../predictions", "own er/model", ""]
)
async def test_malformed_model_name_sends_nothing(fake_api, name):
    fake = fake_api()

    with pytest.raises(ReplicateModelNotRunnableError, match="owner/model-name"):
        await run_prediction(API_KEY, name, {})

    assert fake.requests == []


# --- each block, through its run() ------------------------------------------


async def _outputs(block, input_data, **kwargs) -> dict:
    outputs = {}
    async for name, value in block.run(
        input_data, credentials=TEST_CREDENTIALS, **kwargs
    ):
        outputs[name] = value
    return outputs


def _context() -> ExecutionContext:
    return ExecutionContext(user_id="user-1", graph_exec_id="exec-1")


def _keep_url(monkeypatch, module) -> None:
    """Skip downloading the result into the workspace; pass the URL on."""

    async def store(file, **_):
        return file

    monkeypatch.setattr(module, "store_media_file", AsyncMock(side_effect=store))


@pytest.mark.asyncio
async def test_flux_advanced_block_runs_official_model(fake_api):
    fake = fake_api()
    block = ReplicateFluxAdvancedModelBlock()

    outputs = await _outputs(
        block,
        ReplicateFluxAdvancedModelBlock.Input(
            credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
            prompt="a lake at sunrise",
        ),
        execution_context=_context(),
    )

    assert outputs == {"result": IMAGE_URL}
    assert fake.requests[0] == (
        "POST",
        "/v1/models/black-forest-labs/flux-schnell/predictions",
    )


@pytest.mark.asyncio
async def test_image_generator_block_runs_official_model(fake_api, monkeypatch):
    fake = fake_api()
    _keep_url(monkeypatch, ai_image_generator_block)
    block = AIImageGeneratorBlock()

    outputs = await _outputs(
        block,
        AIImageGeneratorBlock.Input(
            credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
            prompt="a lake",
            model=ImageGenModel.FLUX,
        ),
        execution_context=_context(),
    )

    assert outputs == {"image_url": IMAGE_URL}
    assert fake.requests[0] == (
        "POST",
        "/v1/models/black-forest-labs/flux-1.1-pro/predictions",
    )


@pytest.mark.asyncio
async def test_image_editor_block_runs_official_model(fake_api, monkeypatch):
    fake = fake_api(output=IMAGE_URL)
    _keep_url(monkeypatch, flux_kontext)
    block = AIImageEditorBlock()

    outputs = await _outputs(
        block,
        AIImageEditorBlock.Input(
            credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
            prompt="add a hat",
            model=ImageEditorModel.FLUX_KONTEXT_PRO,
        ),
        execution_context=_context(),
    )

    assert outputs == {"output_image": IMAGE_URL}
    assert fake.requests[0] == (
        "POST",
        "/v1/models/black-forest-labs/flux-kontext-pro/predictions",
    )


@pytest.mark.asyncio
async def test_image_editor_block_reports_flagged_prompt(fake_api, monkeypatch):
    fake_api(statuses=("starting", "failed"), error="Input was flagged as sensitive")
    _keep_url(monkeypatch, flux_kontext)
    block = AIImageEditorBlock()

    with pytest.raises(Exception) as exc_info:
        await _outputs(
            block,
            AIImageEditorBlock.Input(
                credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
                prompt="add a hat",
            ),
            execution_context=_context(),
        )

    assert type(exc_info.value).__name__ == "ModerationError"


@pytest.mark.asyncio
async def test_image_customizer_block_runs_official_model(fake_api, monkeypatch):
    fake = fake_api(output=IMAGE_URL)
    _keep_url(monkeypatch, ai_image_customizer)
    block = AIImageCustomizerBlock()

    outputs = await _outputs(
        block,
        AIImageCustomizerBlock.Input(
            credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
            prompt="a lake",
        ),
        execution_context=_context(),
    )

    assert outputs == {"image_url": IMAGE_URL}
    assert fake.requests[0] == (
        "POST",
        "/v1/models/google/nano-banana-3/predictions",
    )


@pytest.mark.asyncio
async def test_replicate_model_block_runs_official_model(fake_api):
    fake = fake_api()
    block = ReplicateModelBlock()

    outputs = await _outputs(
        block,
        ReplicateModelBlock.Input(
            credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
            model_name="black-forest-labs/flux-schnell",
            model_inputs={"prompt": "a lake"},
        ),
        execution_context=_context(),
    )

    assert outputs == {
        "result": IMAGE_URL,
        "status": "succeeded",
        "model_name": "black-forest-labs/flux-schnell",
    }
    assert fake.cancels == 0


@pytest.mark.asyncio
async def test_replicate_model_block_maps_rejected_inputs_to_input_error(fake_api):
    fake_api(
        create_error=httpx.Response(
            422, json={"detail": "Input validation failed: prompt is required"}
        )
    )
    block = ReplicateModelBlock()

    with pytest.raises(BlockInputError, match="prompt is required"):
        await _outputs(
            block,
            ReplicateModelBlock.Input(
                credentials=TEST_CREDENTIALS_INPUT,  # type: ignore[arg-type]
                model_name="black-forest-labs/flux-schnell",
                model_inputs={},
            ),
            execution_context=_context(),
        )


@pytest.mark.parametrize(
    "retry_after, expected",
    [
        ("2", 2.0),
        ("3600", _helper._RETRY_MAX_WAIT_SECONDS),
        ("Fri, 31 Dec 2999 23:59:59 GMT", _helper._RETRY_MAX_WAIT_SECONDS),
        ("Thu, 01 Jan 1970 00:00:00 GMT", 0.0),
        (None, _helper._RETRY_BACKOFF_SECONDS * 4),
        ("soon", _helper._RETRY_BACKOFF_SECONDS * 4),
    ],
)
def test_retry_wait_follows_retry_after_and_is_capped(retry_after, expected):
    assert _helper._retry_wait(3, retry_after) == expected
