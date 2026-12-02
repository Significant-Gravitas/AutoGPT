import asyncio
import io
import logging
from enum import Enum

import httpx
from fastapi import HTTPException
from PIL import Image
from prisma.models import AgentGraph
from replicate.client import Client as ReplicateClient
from replicate.exceptions import ReplicateError
from replicate.helpers import FileOutput, transform_output
from replicate.prediction import Prediction

from backend.data.graph import GraphBaseMeta
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import incr_with_ttl
from backend.monitoring.instrumentation import record_rate_limit_hit
from backend.util.exceptions import MissingConfigError
from backend.util.request import Requests
from backend.util.settings import Settings

logger = logging.getLogger(__name__)
settings = Settings()
# Per-user cap on agent thumbnails generated with the platform's provider key.
# Documented in docs/platform/rate-limits.md: update it with any change here.
DAILY_LIMIT = 25
# Replicate bills this model per output megapixel; thumbnails are 1 MP.
THUMBNAIL_MODEL = "black-forest-labs/flux-2-klein-4b"
THUMBNAIL_TIMEOUT_SECONDS = 120
_FINISHED_STATUSES = ("succeeded", "failed", "canceled")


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
    return await asyncio.to_thread(_as_jpeg, image)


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

    prompt = (
        "Create a visually striking retro-futuristic vector pop art illustration "
        f'prominently featuring "{name}" in bold typography. The image clearly and '
        f"literally depicts a {description}, along with recognizable objects directly "
        f"associated with the primary function of a {name}. "
        f"Ensure the imagery is concrete, intuitive, and immediately understandable, "
        f"clearly conveying the purpose of a {name}. "
        "Maintain vibrant, limited-palette colors, sharp vector lines, "
        "geometric shapes, flat illustration techniques, and solid colors "
        "without gradients or shading. Preserve a retro-futuristic aesthetic "
        "influenced by mid-century futurism and 1960s psychedelia, "
        "prioritizing clear visual storytelling and thematic clarity above all else."
    )

    transport = _thumbnail_transport()
    client = ReplicateClient(
        api_token=settings.secrets.replicate_api_key, transport=transport
    )
    prediction: Prediction | None = None
    try:
        async with _thumbnail_deadline():
            # A timeout while this call is still in flight leaves a prediction
            # we never learn the id of, so it can't be cancelled. That costs one
            # thumbnail (about $0.001) at most, which we accept.
            prediction = await client.predictions.async_create(
                model=THUMBNAIL_MODEL,
                input={
                    "prompt": prompt,
                    "aspect_ratio": "16:9",
                    "output_megapixels": "1",
                    "output_format": "jpg",
                    "output_quality": 90,
                },
            )
            await prediction.async_wait()
            if prediction.status != "succeeded":
                raise RuntimeError(
                    f"{THUMBNAIL_MODEL} prediction {prediction.status}: "
                    f"{prediction.error}"
                )
            output = transform_output(prediction.output, client)
            if isinstance(output, list) and output:
                output = output[0]
            if not isinstance(output, FileOutput):
                raise RuntimeError(
                    f"Unexpected output from {THUMBNAIL_MODEL}: {output!r}"
                )
            return io.BytesIO(await output.aread())
    finally:
        try:
            if prediction is not None and prediction.status not in _FINISHED_STATUSES:
                await _cancel_prediction(prediction)
        finally:
            await transport.aclose()


def _thumbnail_transport() -> httpx.AsyncHTTPTransport:
    """Our own transport, so the connection pool is closed after each thumbnail.

    It is async only: a sync call on its client (FileOutput.read) would fail.
    """
    return httpx.AsyncHTTPTransport()


def _thumbnail_deadline() -> asyncio.Timeout:
    return asyncio.timeout(THUMBNAIL_TIMEOUT_SECONDS)


async def _cancel_prediction(prediction: Prediction) -> None:
    """Stop a prediction nobody waits for any more, so it is not billed."""
    try:
        async with asyncio.timeout(10):
            await prediction.async_cancel()
    except Exception:
        logger.warning(
            "Could not cancel thumbnail prediction %s", prediction.id, exc_info=True
        )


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
        client = ReplicateClient(api_token=settings.secrets.replicate_api_key)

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
