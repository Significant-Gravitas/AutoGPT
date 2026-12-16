import asyncio
import hashlib
import io
import logging
import re
import unicodedata
from collections.abc import Awaitable
from enum import Enum
from typing import Any, TypeGuard

import httpx
from fastapi import HTTPException
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from prisma.models import AgentGraph

from backend.data.graph import GraphBaseMeta
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import incr_with_ttl
from backend.monitoring.instrumentation import record_rate_limit_hit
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

    Without the platform's key for the configured provider, the thumbnail is
    drawn locally. A call that uses the provider counts against `user_id`'s
    daily allowance, and raises HTTPException 429 once it is used up, or 503
    if it cannot be checked.
    """
    if settings.config.use_agent_image_generation_v2:
        if not settings.secrets.replicate_api_key:
            return generate_local_agent_image(agent)
        await _reserve_generation(user_id)
        image = await _generate_agent_image_v2(graph=agent)
    else:
        if not settings.secrets.replicate_api_key:
            return generate_local_agent_image(agent)
        await _reserve_generation(user_id)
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


def _normalized_graph_text(value: object, fallback: str, max_length: int) -> str:
    text = unicodedata.normalize("NFKC", value if isinstance(value, str) else "")
    text = " ".join(character if character.isprintable() else " " for character in text)
    text = re.sub(r"\s+", " ", text).strip()
    return (text or fallback)[:max_length]


def _display_text(value: str, fallback: str) -> str:
    text = "".join(character if character.isascii() else " " for character in value)
    text = re.sub(r"[^A-Za-z0-9 &+._'-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip() or fallback


def _font(
    size: int, bold: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(font_name, size)
    except OSError:
        return ImageFont.load_default()


def generate_local_agent_image(agent: GraphBaseMeta | AgentGraph) -> io.BytesIO:
    name = _normalized_graph_text(getattr(agent, "name", None), "AI Agent", 160)
    description = _normalized_graph_text(
        getattr(agent, "description", None), "Automation workspace", 600
    )
    digest = hashlib.sha512(f"{name}\0{description}".encode()).digest()

    width, height = 1024, 768
    hue_a = (digest[0] * 0.7 + 30, digest[1] * 0.45 + 20, digest[2] * 0.55 + 35)
    hue_b = (digest[3] * 0.35 + 8, digest[4] * 0.45 + 12, digest[5] * 0.6 + 25)
    background = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(background)
    for y in range(height):
        ratio = y / (height - 1)
        color = tuple(
            round(start * (1 - ratio) + end * ratio) for start, end in zip(hue_a, hue_b)
        )
        draw.line((0, y, width, y), fill=color)

    glow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    glow = ImageDraw.Draw(glow_layer)
    accent = (120 + digest[6] // 2, 90 + digest[7] // 2, 160 + digest[8] // 3)
    for index in range(4):
        radius = 130 + digest[9 + index] // 2
        x = (digest[13 + index] / 255) * width
        y = (digest[17 + index] / 255) * height
        glow.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=(*accent, 70 - index * 8),
        )
    glow_layer = glow_layer.filter(ImageFilter.GaussianBlur(70))
    image = Image.alpha_composite(background.convert("RGBA"), glow_layer)

    art_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    art = ImageDraw.Draw(art_layer)
    nodes: list[tuple[int, int]] = []
    for index in range(8):
        x = 90 + ((digest[21 + index] * 31 + index * 137) % 840)
        y = 90 + ((digest[29 + index] * 19 + index * 83) % 580)
        nodes.append((x, y))
    for index, start in enumerate(nodes):
        end = nodes[(index * 3 + 2) % len(nodes)]
        art.line((*start, *end), fill=(255, 255, 255, 42), width=3)
    for index, (x, y) in enumerate(nodes):
        radius = 8 + digest[37 + index] % 13
        art.ellipse(
            (x - radius, y - radius, x + radius, y + radius),
            fill=(255, 255, 255, 70),
            outline=(255, 255, 255, 145),
            width=2,
        )

    card = (96, 132, 928, 636)
    art.rounded_rectangle(card, radius=46, fill=(5, 8, 28, 190))
    art.rounded_rectangle(card, radius=46, outline=(255, 255, 255, 75), width=2)
    art.rounded_rectangle(
        (142, 180, 258, 296),
        radius=30,
        fill=(*accent, 230),
        outline=(255, 255, 255, 125),
        width=2,
    )

    display_name = _display_text(name, "AI Agent")
    initials = "".join(part[0] for part in display_name.split()[:2]).upper() or "AI"
    initials_font = _font(48, bold=True)
    initials_box = art.textbbox((0, 0), initials, font=initials_font)
    initials_width = initials_box[2] - initials_box[0]
    initials_height = initials_box[3] - initials_box[1]
    art.text(
        (200 - initials_width / 2, 238 - initials_height / 2 - initials_box[1]),
        initials,
        font=initials_font,
        fill=(255, 255, 255, 255),
    )

    title = display_name
    title_font = _font(58, bold=True)
    for font_size in (58, 52, 46, 40, 34, 28):
        candidate_font = _font(font_size, bold=True)
        if art.textlength(title, font=candidate_font) <= 570:
            title_font = candidate_font
            break
    while art.textlength(title, font=title_font) > 570 and len(title) > 4:
        title = f"{title[:-4].rstrip()}..."
    art.text((304, 190), title, font=title_font, fill=(255, 255, 255, 255))
    art.text(
        (306, 270),
        "AUTONOMOUS WORKFLOW",
        font=_font(20, bold=True),
        fill=(*accent, 255),
    )

    art.line((142, 350, 882, 350), fill=(255, 255, 255, 50), width=2)
    for index, label in enumerate(("PLAN", "ACT", "DELIVER")):
        x = 148 + index * 245
        art.rounded_rectangle(
            (x, 414, x + 196, 510),
            radius=22,
            fill=(255, 255, 255, 18),
            outline=(255, 255, 255, 50),
            width=2,
        )
        art.ellipse((x + 22, 442, x + 42, 462), fill=(*accent, 255))
        art.text((x + 58, 438), label, font=_font(22, bold=True), fill="white")

    art.text(
        (145, 574),
        "AUTOGPT MARKETPLACE",
        font=_font(18, bold=True),
        fill=(255, 255, 255, 145),
    )
    image = Image.alpha_composite(image, art_layer).convert("RGB")

    output = io.BytesIO()
    image.save(output, format="JPEG", quality=91, optimize=True, progressive=True)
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
