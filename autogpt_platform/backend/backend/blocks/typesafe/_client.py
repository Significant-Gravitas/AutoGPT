import base64
import json
import logging
import re
from time import perf_counter
from typing import Any
from uuid import uuid4

from pydantic import BaseModel
from typesafe_sdk import AsyncTypeSafeClient, Choice, Noul, RetryPolicy, Score
from typesafe_sdk._core.errors import (
    TypeSafeAPIConnectionError,
    TypeSafeAPIError,
    TypeSafeAPIResponseValidationError,
    extract_message,
)
from typesafe_sdk._core.json import serialize
from typesafe_sdk._core.response_types import SystemOneResponse
from typesafe_sdk.constants import DEFAULT_BASE_URL, DEFAULT_MODEL

from ._budget import PreparedState, prepare_state
from ._images import IMAGE_TOKENS, IMAGES_HEADER, JevImage
from ._wire import WireCapture, capture_wire

logger = logging.getLogger(__name__)
# Pins TypeSafe has answered "Unknown model" for; later calls skip straight to the alias.
_retired_models: set[str] = set()
_PINNED_VERSION = re.compile(r"jev-\d+\.\d+\.\d+")


class JevCallResult(BaseModel):
    answers: dict[str, dict[str, Any]]
    request: str
    response: str | None
    latency_ms: float
    input_tokens: int | None
    output_tokens: int | None
    request_id: str
    truncated: bool
    truncation_note: str
    error: str = ""
    # The Jev model the call ran on: the one named, or DEFAULT_MODEL once a
    # retired pin fell back; None when none was named and TypeSafe chose.
    model: str | None = None


async def call_jev(
    api_key: str,
    state: Any,
    questions: dict[str, Choice | Score | Noul],
    *,
    model: str | None = None,
    timeout: float | None = None,
    image: JevImage | None = None,
) -> JevCallResult:
    """A pinned ``model`` that TypeSafe has retired runs on ``jev-latest``
    instead, with one ERROR per process naming the pin to update. ``image`` goes beside
    the state; without one the request is the state alone, as it always was."""
    if model in _retired_models:
        model = DEFAULT_MODEL
    try:
        result = await _call_jev(api_key, state, questions, model, timeout, image)
    except _RetiredModel as retired:
        if retired.model not in _retired_models:
            _retired_models.add(retired.model)
            logger.error(
                f"TypeSafe no longer serves Jev model {retired.model}; calls pinned "
                f"to it now run on {DEFAULT_MODEL}. Pin a current Jev version."
            )
        model = DEFAULT_MODEL
        result = await _call_jev(api_key, state, questions, model, timeout, image)
    return result.model_copy(update={"model": model})


async def _call_jev(
    api_key: str,
    state: Any,
    questions: dict[str, Choice | Score | Noul],
    model: str | None,
    timeout: float | None,
    image: JevImage | None,
) -> JevCallResult:
    prepared = prepare_state(state, questions, reserve=IMAGE_TOKENS if image else 0)
    async with AsyncTypeSafeClient(
        api_key=api_key, base_url=DEFAULT_BASE_URL, retry=RetryPolicy(max_retries=0)
    ) as client:
        with capture_wire() as wire:
            started = perf_counter()
            try:
                result = await client.system_one(
                    questions=questions,
                    model=model,
                    timeout=timeout,
                    **_with_image(prepared.state, image),
                )
            except TypeSafeAPIResponseValidationError as error:
                return _failure(
                    wire,
                    prepared,
                    started,
                    f"Jev returned an invalid response (HTTP {error.status}).",
                    error.request_id or "",
                )
            except TypeSafeAPIError as error:
                if model and _is_retired(model, error):
                    raise _RetiredModel(model) from error
                return _failure(
                    wire,
                    prepared,
                    started,
                    f"Jev API request failed (HTTP {error.status}).",
                    error.request_id or "",
                )
            except TypeSafeAPIConnectionError:
                return _failure(
                    wire,
                    prepared,
                    started,
                    "Jev connection failed or timed out; no HTTP response was received.",
                )
            except UnicodeDecodeError:
                if wire.response is None:
                    raise
                return _failure(
                    wire,
                    prepared,
                    started,
                    "Jev returned an invalid response.",
                    wire.request_id,
                )
            return _success(result, wire, prepared, started)


def _with_image(state: str, image: JevImage | None) -> dict[str, Any]:
    """The state, and where there is an image the image beside it: a string in the state
    that names the asset the request declares."""
    if image is None:
        return {"state": state}
    reference = str(uuid4())
    return {
        "state": [state, reference],
        "extra_headers": {IMAGES_HEADER: "true"},
        "extra_body": {"assets": {reference: image.asset()}},
    }


class _RetiredModel(Exception):
    def __init__(self, model: str) -> None:
        super().__init__(model)
        self.model = model


def _is_retired(model: str, error: TypeSafeAPIError) -> bool:
    # A concrete version only: an alias such as jev-preview fails as before.
    return (
        _PINNED_VERSION.fullmatch(model) is not None
        and error.status == 400
        and extract_message(error.body) == f"Unknown model: {model}"
    )


def _success(
    result: SystemOneResponse,
    wire: WireCapture,
    prepared: PreparedState,
    started: float,
) -> JevCallResult:
    request_id = result.raw_http_response.headers.get("x-typesafe-request-id", "")
    errors = [
        message
        for missing, message in (
            (
                result.usage.input_tokens is None or result.usage.output_tokens is None,
                "Jev response did not report token usage.",
            ),
            (not request_id, "Jev response did not include a request ID."),
        )
        if missing
    ]
    return _result(
        wire,
        prepared,
        started,
        answers=json.loads(serialize(result.answers)),
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        request_id=request_id,
        error=" ".join(errors),
    )


def _failure(
    wire: WireCapture,
    prepared: PreparedState,
    started: float,
    error: str,
    request_id: str = "",
) -> JevCallResult:
    return _result(
        wire,
        prepared,
        started,
        answers={},
        input_tokens=None,
        output_tokens=None,
        request_id=request_id,
        error=error,
    )


def _result(
    wire: WireCapture,
    prepared: PreparedState,
    started: float,
    *,
    answers: dict[str, dict[str, Any]],
    input_tokens: int | None,
    output_tokens: int | None,
    request_id: str,
    error: str,
) -> JevCallResult:
    if wire.request is None or (wire.response is None and not error):
        raise RuntimeError(
            "Jev SDK wire capture failed; request transparency is unavailable."
        )
    response, encoded = _response_body(wire.response)
    if encoded:
        error = (
            f"{error} Response body is not valid UTF-8; "
            "response contains the exact bytes as a Base64 data URL."
        ).strip()
    return JevCallResult(
        answers=answers,
        request=wire.request.decode("utf-8"),
        response=response,
        latency_ms=(perf_counter() - started) * 1_000,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        request_id=request_id,
        truncated=prepared.truncated,
        truncation_note=prepared.truncation_note,
        error=error,
    )


def _response_body(body: bytes | None) -> tuple[str | None, bool]:
    if body is None:
        return None, False
    try:
        return body.decode("utf-8"), False
    except UnicodeDecodeError:
        encoded = base64.b64encode(body).decode("ascii")
        return f"data:application/octet-stream;base64,{encoded}", True
