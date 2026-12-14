import asyncio
import io
import logging
from collections.abc import Awaitable
from enum import Enum
from typing import Any, TypeGuard

import httpx
from fastapi import HTTPException
from PIL import Image
from prisma.models import AgentGraph

from backend.data.graph import GraphBaseMeta
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import incr_with_ttl
from backend.monitoring.instrumentation import record_rate_limit_hit
from backend.util.exceptions import MissingConfigError
from backend.util.request import Requests
from backend.util.settings import Settings

logger = logging.getLogger(__name__)
settings = Settings()
# Lazily loaded on first v1 thumbnail generation (importing ``replicate`` pulls
# in ``numpy`` across every backend service that imports ``library.db``). Kept
# as a module attribute so tests can monkeypatch ``image_gen.ReplicateClient``.
ReplicateClient: Any = None
# Per-user cap on agent thumbnails generated with the platform's provider key.
# Documented in docs/platform/rate-limits.md: update it with any change here.
DAILY_LIMIT = 25
# Replicate bills this model per output megapixel; thumbnails are 1 MP.
THUMBNAIL_MODEL = "black-forest-labs/flux-2-klein-9b"
THUMBNAIL_TIMEOUT_SECONDS = 120
REPLICATE_API = "https://api.replicate.com/v1"
# The generated file is about 0.3 MB; anything near this is not a thumbnail.
MAX_THUMBNAIL_BYTES = 10 * 1024 * 1024
_POLL_SECONDS = 0.5
_RUNNING_STATUSES = ("starting", "processing")
# GET requests (the polls) that meet one of these are sent again, after the
# wait Retry-After names or a backoff; the thumbnail deadline bounds the total.
_RETRY_STATUS_CODES = (429, 500, 502, 503, 504)
_RETRY_MAX_ATTEMPTS = 5
# A poll that loses its connection mid-answer, and a cancel that fails, are
# tried this many times in all; the deadline (10 s for a cancel) bounds them.
_POLL_ATTEMPTS = 3
_CANCEL_ATTEMPTS = 3
_CANCEL_BACKOFF_SECONDS = 0.5


class ImageSize(str, Enum):
    LANDSCAPE = "1024x768"


class ImageStyle(str, Enum):
    DIGITAL_ART = "digital art"


async def generate_agent_image(
    agent: GraphBaseMeta | AgentGraph, user_id: str
) -> io.BytesIO:
    """Generate a JPEG thumbnail, independent of the provider's image format.

    Each call counts against `user_id`'s daily allowance, and raises
    HTTPException 429 once it is used up, or 503 if it cannot be checked.
    Without a Replicate key it raises before counting.
    """
    if not settings.secrets.replicate_api_key:
        raise MissingConfigError("Thumbnail generation needs a Replicate API key")
    await _reserve_generation(user_id)
    if settings.config.use_agent_image_generation_v2:
        image = await _generate_agent_image_v2(graph=agent)
    else:
        image = await _generate_agent_image_v1(agent=agent)
    try:
        return await asyncio.to_thread(_as_jpeg, image)
    except Exception as exc:
        raise RuntimeError("The generated thumbnail is not a readable image") from exc


async def _reserve_generation(user_id: str) -> None:
    try:
        async with asyncio.timeout(3):
            redis = await get_redis_async()
            count = await incr_with_ttl(
                redis, f"agent-image-limit:{user_id}", 24 * 60 * 60
            )
    except Exception as exc:
        raise HTTPException(
            503, "Agent image generation is temporarily unavailable"
        ) from exc
    if count > DAILY_LIMIT:
        record_rate_limit_hit("agent_image_generation", user_id)
        raise HTTPException(
            429, f"Limit: {DAILY_LIMIT} generated agent images per day."
        )


def _as_jpeg(image: io.BytesIO) -> io.BytesIO:
    content = image.getvalue()
    with Image.open(io.BytesIO(content)) as generated:
        if generated.format == "JPEG":
            return io.BytesIO(content)
        rgba = generated.convert("RGBA")
        background = Image.new("RGB", generated.size, "white")
        background.paste(rgba, mask=rgba.getchannel("A"))
        output = io.BytesIO()
        background.save(output, format="JPEG", quality=90)
    output.seek(0)
    return output


async def _generate_agent_image_v2(graph: GraphBaseMeta | AgentGraph) -> io.BytesIO:
    """
    Generate an image for an agent with FLUX.2 Klein on Replicate.
    Returns:
        io.BytesIO: The image bytes in the provider's original format.
    """
    name = graph.name
    description = f"{name} ({graph.description})" if graph.description else name

    # FLUX.2 Klein can't spell, and its Replicate API takes no negative prompt,
    # so the prompt itself asks for a picture without any writing in it.
    prompt = (
        "Create a visually striking, purely visual and wordless retro-futuristic "
        "vector pop art illustration. The image clearly and literally depicts a "
        f"{description}, through simple physical objects, characters and symbols "
        f"associated with the primary function of a {name}. "
        "Ensure the imagery is concrete, intuitive, and immediately understandable, "
        "telling the story through pictures alone. Draw anything that would "
        "usually carry writing, such as screens, papers, charts or signs, as blank "
        "shapes, colour blocks or simple pictograms. "
        "Maintain vibrant, limited-palette colors, sharp vector lines, "
        "geometric shapes, flat illustration techniques, and solid colors "
        "without gradients or shading. Preserve a retro-futuristic aesthetic "
        "influenced by mid-century futurism and 1960s psychedelia, "
        "prioritizing clear visual storytelling and thematic clarity above all else. "
        "The image contains no text at all: no letters, words, numbers, labels, "
        "captions, logos or typography."
    )

    auth = {"Authorization": f"Bearer {settings.secrets.replicate_api_key}"}
    # Plain HTTP, not the replicate SDK: for official models Replicate answers
    # with "version": null, which replicate 1.x can't parse.
    from replicate.client import RetryTransport

    transport = RetryTransport(
        _thumbnail_transport(),
        max_attempts=_RETRY_MAX_ATTEMPTS,
        backoff_factor=0.5,
        retry_status_codes=_RETRY_STATUS_CODES,
    )
    async with httpx.AsyncClient(transport=transport, timeout=30) as http:
        prediction: dict | None = None
        try:
            async with _thumbnail_deadline():
                # A timeout while this call is still in flight leaves a
                # prediction we never learn the id of, so it can't be cancelled.
                # That costs one thumbnail (about $0.015) at most; we accept it.
                prediction = await _replicate_json(
                    http.post(
                        f"{REPLICATE_API}/models/{THUMBNAIL_MODEL}/predictions",
                        headers=auth,
                        json={
                            "input": {
                                "prompt": prompt,
                                "aspect_ratio": "16:9",
                                "output_megapixels": "1",
                                "output_format": "jpg",
                                "output_quality": 90,
                            }
                        },
                    )
                )
                while prediction.get("status") in _RUNNING_STATUSES:
                    await asyncio.sleep(_POLL_SECONDS)
                    prediction = await _poll(http, prediction["id"], auth)
                if prediction.get("status") != "succeeded":
                    raise RuntimeError(
                        f"{THUMBNAIL_MODEL} prediction {prediction.get('status')}: "
                        f"{prediction.get('error')}"
                    )
                output = prediction.get("output")
                if isinstance(output, list) and output:
                    output = output[0]
                if not _is_https_url(output):
                    raise RuntimeError(
                        f"Unexpected output from {THUMBNAIL_MODEL}: {output!r}"
                    )
                return io.BytesIO(await _download(output))
        finally:
            if prediction is not None and prediction.get("status") in _RUNNING_STATUSES:
                await _cancel_prediction(http, prediction["id"], auth)


async def _poll(
    http: httpx.AsyncClient, prediction_id: str, auth: dict[str, str]
) -> dict:
    for attempt in range(1, _POLL_ATTEMPTS + 1):
        try:
            return await _replicate_json(
                http.get(f"{REPLICATE_API}/predictions/{prediction_id}", headers=auth)
            )
        except (httpx.ReadError, httpx.RemoteProtocolError):
            if attempt == _POLL_ATTEMPTS:
                raise
            await asyncio.sleep(_POLL_SECONDS)
    raise AssertionError("unreachable")


async def _download(url: str) -> bytes:
    """Fetch the file from Replicate's storage provider; Requests checks the
    address. A failure is ours, not the caller's, so it is not a ValueError."""
    try:
        # The picture is already paid for, so a throttled download is retried.
        response = await Requests(
            max_response_bytes=MAX_THUMBNAIL_BYTES, retry_max_attempts=3
        ).get(url)
    except Exception as exc:
        raise RuntimeError(f"Could not download the {THUMBNAIL_MODEL} output") from exc
    return response.content


async def _replicate_json(request: Awaitable[httpx.Response]) -> dict:
    response = await request
    response.raise_for_status()
    try:
        body = response.json()
    except ValueError as exc:
        raise RuntimeError(f"Replicate sent no JSON ({response.status_code})") from exc
    if not isinstance(body, dict):
        raise RuntimeError(f"Unexpected answer from Replicate: {body!r}")
    return body


def _is_https_url(output: object) -> TypeGuard[str]:
    if not isinstance(output, str):
        return False
    try:
        return httpx.URL(output).scheme == "https"
    except httpx.InvalidURL:
        return False


def _thumbnail_transport() -> httpx.AsyncHTTPTransport:
    # Retries a failed connect; RetryTransport above it retries the answers.
    return httpx.AsyncHTTPTransport(retries=2)


def _thumbnail_deadline() -> asyncio.Timeout:
    return asyncio.timeout(THUMBNAIL_TIMEOUT_SECONDS)


async def _cancel_prediction(
    http: httpx.AsyncClient, prediction_id: str, auth: dict[str, str]
) -> None:
    """Stop a prediction nobody waits for any more, so it is not billed.

    A cancel is safe to repeat, so a throttled, failing or unreachable one is
    sent again; the shared transport retries only GETs, not this POST."""
    url = f"{REPLICATE_API}/predictions/{prediction_id}/cancel"
    try:
        async with asyncio.timeout(10):
            for attempt in range(1, _CANCEL_ATTEMPTS + 1):
                try:
                    response = await http.post(url, headers=auth)
                except httpx.TransportError:
                    if attempt == _CANCEL_ATTEMPTS:
                        raise
                    await asyncio.sleep(_CANCEL_BACKOFF_SECONDS * attempt)
                    continue
                if (
                    response.status_code in _RETRY_STATUS_CODES
                    and attempt < _CANCEL_ATTEMPTS
                ):
                    await asyncio.sleep(_retry_after(response, attempt))
                    continue
                response.raise_for_status()
                return
    except Exception:
        logger.warning(
            "Could not cancel thumbnail prediction %s", prediction_id, exc_info=True
        )


def _retry_after(response: httpx.Response, attempt: int) -> float:
    retry_after = response.headers.get("Retry-After", "").strip()
    if retry_after.isdigit():
        return float(retry_after)
    return _CANCEL_BACKOFF_SECONDS * attempt


async def _generate_agent_image_v1(agent: GraphBaseMeta | AgentGraph) -> io.BytesIO:
    """
    Generate an image for an agent using Flux model via Replicate API.

    Args:
        agent (GraphBaseMeta | AgentGraph): The agent to generate an image for

    Returns:
        io.BytesIO: The generated image as bytes
    """
    try:
        # Construct prompt from agent details
        prompt = (
            "Create a visually engaging app store thumbnail for the AI agent "
            "that highlights what it does in a clear and captivating way:\n"
            f"- **Name**: {agent.name}\n"
            f"- **Description**: {agent.description}\n"
            f"Focus on showcasing its core functionality with an appealing design."
        )

        # Set up Replicate client
        from replicate.exceptions import ReplicateError
        from replicate.helpers import FileOutput

        client_cls = ReplicateClient
        if client_cls is None:
            from replicate.client import Client as client_cls

        client = client_cls(api_token=settings.secrets.replicate_api_key)

        # Model parameters
        input_data = {
            "prompt": prompt,
            "width": 1024,
            "height": 768,
            "aspect_ratio": "4:3",
            "output_format": "jpg",
            "output_quality": 90,
            "num_inference_steps": 30,
            "guidance": 3.5,
            "negative_prompt": "blurry, low quality, distorted, deformed",
            "disable_safety_checker": True,
        }

        try:
            # Run model
            output = client.run("black-forest-labs/flux-1.1-pro", input=input_data)

            # Depending on the model output, extract the image URL or bytes
            # If the output is a list of FileOutput or URLs
            if isinstance(output, list) and output:
                if isinstance(output[0], FileOutput):
                    image_bytes = output[0].read()
                else:
                    # If it's a URL string, fetch the image bytes
                    result_url = output[0]
                    response = await Requests().get(result_url)
                    image_bytes = response.content
            elif isinstance(output, FileOutput):
                image_bytes = output.read()
            elif isinstance(output, str):
                # Output is a URL
                response = await Requests().get(output)
                image_bytes = response.content
            else:
                raise RuntimeError("Unexpected output format from the model.")

            return io.BytesIO(image_bytes)

        except ReplicateError as e:
            if e.status == 401:
                raise RuntimeError("Invalid Replicate API token") from e
            raise RuntimeError(f"Replicate API error: {str(e)}") from e

    except Exception as e:
        logger.exception("Failed to generate agent image")
        raise RuntimeError(f"Image generation failed: {str(e)}")
