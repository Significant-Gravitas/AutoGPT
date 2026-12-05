"""Files an LLM block sends with its prompt: images and PDFs.

``load_attachments`` reads each file a block was given, checks what it is
from its bytes (never from its name or declared type) and shrinks large
images. ``user_message`` puts the prompt and the files into one user message
in the shape the model's provider takes. ``without_file_data`` is the copy of
a prompt a block shows as its output, without the files' bytes.

Which models take which files is a catalog fact
(``CatalogModel.supports_image_input`` / ``supports_pdf_input``);
``check_model_accepts`` refuses the others before anything is sent.
"""

import asyncio
import base64
import binascii
import io
import logging
import math
import posixpath
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote, urlparse

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict

from backend.data.llm_registry.llm_models import LLMModel
from backend.util.file import MediaFileType, parse_data_uri, store_media_file
from backend.util.llm.pdf_pages import page_count
from backend.util.prompt import PDF_PAGES_KEY

if TYPE_CHECKING:
    from backend.data.execution import ExecutionContext

# Kept under every provider's limits (3 Dec 2026): Anthropic takes 10 MB of
# base64 an image (5 MB on Bedrock), 8000 px a side, and only 3000 px a side
# once a request has more than 20 images; OpenAI fits images into 2048 px.
# 3.75 MB of bytes is 5 MB of base64. A larger image is scaled down to fit.
MAX_IMAGE_BYTES = 3_750_000
MAX_IMAGE_SIDE = 2000
# The most pixels decoded to scale an image down (a 40 MP RGBA image is
# 160 MB in memory). A JPEG is decoded at a fraction of its size first, so a
# 48 MP phone photo fits; a PNG or WebP that large is refused.
MAX_DECODE_PIXELS = 40_000_000
# Anthropic and OpenAI read up to 100 pages of a PDF.
MAX_PDF_PAGES = 100
MAX_FILES = 20
# Well under the providers' request limits (Anthropic: 128 MB), with base64
# adding a third.
MAX_TOTAL_FILE_BYTES = 20 * 1024 * 1024

_IMAGE_FORMATS = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "MPO": "image/jpeg",
    "GIF": "image/gif",
    "WEBP": "image/webp",
}
logger = logging.getLogger(__name__)

# Only these formats' parsers ever see a file's bytes (Pillow's JPEG parser
# opens an MPO itself).
_PIL_FORMATS = ["PNG", "JPEG", "GIF", "WEBP"]
# Colour modes every provider takes as they are. Others (CMYK, 16-bit and
# the rest) are converted to RGB first.
_PASS_THROUGH_MODES = frozenset({"RGB", "RGBA", "L", "LA", "P", "1"})
_PDF_MAGIC = b"%PDF-"
_EXIF_ORIENTATION = 0x0112
_JPEG_QUALITY = 85

UNSUPPORTED_FILE_MESSAGE = (
    "{name} is not a file the model can read. Send PNG, JPEG, GIF or WebP "
    "images, or PDF files."
)

AttachmentKind = Literal["image", "pdf"]


class FileRejected(ValueError):
    """A file refused with a message for the user."""


class LLMAttachment(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: AttachmentKind
    mime_type: str
    data_base64: str
    filename: str
    # A PDF's page count, for the token estimate; None until counted.
    pages: int | None = None

    @property
    def data_uri(self) -> str:
        return f"data:{self.mime_type};base64,{self.data_base64}"


def check_model_accepts(
    model: LLMModel, kinds: "set[AttachmentKind] | None" = None
) -> None:
    """Refuse files *model* can't read. With *kinds* unknown, refuse only a
    model that reads no files at all."""
    name = model.metadata.display_name
    if not model.supports_image_input and not model.supports_pdf_input:
        raise ValueError(
            f"{name} can't read files. Choose a model that can read images "
            "or PDF files, or remove the files."
        )
    if kinds is None:
        return
    if "image" in kinds and not model.supports_image_input:
        raise ValueError(
            f"{name} can't read images, only PDF files. Choose a model that "
            "can read images, or remove the images."
        )
    if "pdf" in kinds and not model.supports_pdf_input:
        raise ValueError(
            f"{name} can't read PDF files, only images. Choose a model that "
            "can read PDF files, or remove the PDF files."
        )


async def load_attachments(
    files: Sequence[MediaFileType],
    execution_context: "ExecutionContext",
) -> list[LLMAttachment]:
    """Read *files* (data URIs, URLs or workspace files) into attachments."""
    if len(files) > MAX_FILES:
        raise ValueError(
            f"Too many files: {len(files)}. A prompt can carry up to {MAX_FILES}."
        )
    attachments: list[LLMAttachment] = []
    total = 0
    for index, file in enumerate(files):
        data_uri = await store_media_file(
            file, execution_context, return_format="for_external_api"
        )
        name = _file_name(file, index)
        raw = _decode_data_uri(data_uri, name)
        attachment = await asyncio.to_thread(to_attachment, raw, name)
        if attachment.kind == "pdf":
            attachment = await _counted(raw, attachment)
        total += len(attachment.data_base64) * 3 // 4
        if total > MAX_TOTAL_FILE_BYTES:
            raise ValueError(
                "The files are too large to send together: keep them under "
                f"{MAX_TOTAL_FILE_BYTES // (1024 * 1024)} MB in total."
            )
        attachments.append(attachment)
    return attachments


async def _counted(raw: bytes, attachment: LLMAttachment) -> LLMAttachment:
    """*attachment* with its page count, which the token estimate reads, so a
    long PDF can't pass the window and price-step checks as a short one.
    Counted by pdfium in a child process, never inside the executor. A PDF
    over ``MAX_PDF_PAGES``, or one that can't be counted, is refused."""
    # Imported here: the block layer loads the sandbox only to read a PDF.
    from backend.api.features.workspace.preview_render import (
        PreviewTooLarge,
        RenderFailed,
        RenderUnavailable,
        render_in_child,
    )

    try:
        pages = int(await render_in_child(page_count, raw, 0))
    except RenderUnavailable as e:
        logger.error("PDF page counting is unavailable on this host")
        raise ValueError(
            "PDF files can't be read on this server right now. Try again "
            "later, or send the pages as images."
        ) from e
    except (RenderFailed, PreviewTooLarge, ValueError) as e:
        logger.warning(f"Could not count the pages of a PDF: {type(e).__name__}")
        raise ValueError(
            f"{attachment.filename} could not be read as a PDF. Check that it "
            "opens, or save it again as a PDF."
        ) from e
    if pages > MAX_PDF_PAGES:
        raise ValueError(
            f"{attachment.filename} has {pages} pages. Models read up to "
            f"{MAX_PDF_PAGES} pages of a PDF: split it, or send the pages needed."
        )
    return attachment.model_copy(update={"pages": pages})


def to_attachment(raw: bytes, name: str) -> LLMAttachment:
    """*raw* as an image or a PDF attachment, by its bytes."""
    if raw.startswith(_PDF_MAGIC):
        return LLMAttachment(
            kind="pdf",
            mime_type="application/pdf",
            data_base64=base64.b64encode(raw).decode("ascii"),
            filename=name if name.lower().endswith(".pdf") else f"{name}.pdf",
        )
    data, mime_type = _prepare_image(raw, name)
    return LLMAttachment(
        kind="image",
        mime_type=mime_type,
        data_base64=base64.b64encode(data).decode("ascii"),
        filename=name,
    )


def user_message(
    provider: str, text: str, attachments: Sequence[LLMAttachment]
) -> dict:
    """The user message carrying *text* and *attachments* for *provider*."""
    if provider == "anthropic":
        # Anthropic reads best with the files ahead of the question.
        parts: list[dict] = [_anthropic_part(a) for a in attachments]
        if text:
            parts.append({"type": "text", "text": text})
        return {"role": "user", "content": parts}
    if provider == "openai":
        # The Responses API's own part types.
        parts = [{"type": "input_text", "text": text}] if text else []
        parts += [_openai_responses_part(a) for a in attachments]
        return {"role": "user", "content": parts}
    if provider == "ollama":
        raise ValueError("Ollama models can't read files sent with the prompt.")
    # OpenRouter and the other OpenAI-compatible chat APIs.
    parts = [{"type": "text", "text": text}] if text else []
    parts += [_chat_completions_part(a) for a in attachments]
    return {"role": "user", "content": parts}


def without_file_data(prompt: list[dict]) -> list[dict]:
    """A copy of *prompt* with each message that carries files turned into
    plain text, a note in place of each file. Plain text can be shown, and
    sent again in a conversation history to a model of any provider."""
    copied: list[dict] = []
    for message in prompt:
        content = message.get("content")
        if not isinstance(content, list) or not any(
            _note_for(part) for part in content
        ):
            copied.append(message)
            continue
        lines = [_note_for(part) or _text_of(part) for part in content]
        copied.append({**message, "content": "\n".join(line for line in lines if line)})
    return copied


def _note_for(part: object) -> str | None:
    if not isinstance(part, dict):
        return None
    kind = part.get("type")
    if kind in ("image", "image_url", "input_image"):
        return "[image omitted]"
    if kind in ("document", "file", "input_file"):
        return "[PDF omitted]"
    return None


def _text_of(part: object) -> str:
    if isinstance(part, dict) and isinstance(part.get("text"), str):
        return part["text"]
    return ""


def _anthropic_part(attachment: LLMAttachment) -> dict:
    source = {
        "type": "base64",
        "media_type": attachment.mime_type,
        "data": attachment.data_base64,
    }
    if attachment.kind == "pdf":
        return _with_pages(
            {"type": "document", "source": source, "title": attachment.filename},
            attachment,
        )
    return {"type": "image", "source": source}


def _openai_responses_part(attachment: LLMAttachment) -> dict:
    if attachment.kind == "pdf":
        return _with_pages(
            {
                "type": "input_file",
                "filename": attachment.filename,
                "file_data": attachment.data_uri,
            },
            attachment,
        )
    return {"type": "input_image", "image_url": attachment.data_uri}


def _chat_completions_part(attachment: LLMAttachment) -> dict:
    if attachment.kind == "pdf":
        return _with_pages(
            {
                "type": "file",
                "file": {
                    "filename": attachment.filename,
                    "file_data": attachment.data_uri,
                },
            },
            attachment,
        )
    return {"type": "image_url", "image_url": {"url": attachment.data_uri}}


def _with_pages(part: dict, attachment: LLMAttachment) -> dict:
    """*part* with the PDF's page count for the token estimate; the key is
    taken off before the request leaves (``call_provider``)."""
    if attachment.pages is None:
        return part
    return {**part, PDF_PAGES_KEY: attachment.pages}


def _file_name(file: str, index: int) -> str:
    """A name for the file to show the model: a URL's own, or a numbered one."""
    if file.startswith(("http://", "https://")):
        name = posixpath.basename(unquote(urlparse(file).path))
        if name:
            return name[:200]
    return f"file-{index + 1}"


def _decode_data_uri(data_uri: str, name: str) -> bytes:
    parsed = parse_data_uri(data_uri)
    if parsed is None:
        raise ValueError(UNSUPPORTED_FILE_MESSAGE.format(name=name))
    try:
        return base64.b64decode(parsed[1], validate=True)
    except (binascii.Error, ValueError) as e:
        raise ValueError(UNSUPPORTED_FILE_MESSAGE.format(name=name)) from e


def _prepare_image(raw: bytes, name: str) -> tuple[bytes, str]:
    """*raw* as an image every provider takes: one frame, at most
    ``MAX_IMAGE_SIDE`` a side and ``MAX_IMAGE_BYTES`` long."""
    try:
        with Image.open(io.BytesIO(raw), formats=_PIL_FORMATS) as image:
            mime_type = _IMAGE_FORMATS.get(image.format or "")
            if mime_type is None:
                raise FileRejected(UNSUPPORTED_FILE_MESSAGE.format(name=name))
            animated = bool(getattr(image, "is_animated", False))
            # A photo turned by its EXIF tag is turned in its pixels instead:
            # not every provider reads the tag. Only a JPEG's tag is read
            # here: reading a PNG's decodes all its pixels first.
            turned = (
                image.format in ("JPEG", "MPO")
                and image.getexif().get(_EXIF_ORIENTATION, 1) != 1
            )
            if (
                not animated
                and not turned
                and image.format != "MPO"
                and image.mode in _PASS_THROUGH_MODES
                and max(image.size) <= MAX_IMAGE_SIDE
                and len(raw) <= MAX_IMAGE_BYTES
            ):
                # Reading the EXIF tag has read on, and verify() must start
                # from a freshly opened file.
                with Image.open(io.BytesIO(raw), formats=_PIL_FORMATS) as fresh:
                    fresh.verify()
                return raw, mime_type
            # A JPEG decodes straight at a fraction of its size (1/2 to 1/8),
            # so a large photo never needs its full pixels in memory.
            scale = min(MAX_IMAGE_SIDE / max(image.size), 1)
            image.draft(
                "RGB",
                (math.ceil(image.width * scale), math.ceil(image.height * scale)),
            )
            if image.width * image.height > MAX_DECODE_PIXELS:
                raise FileRejected(_too_many_pixels(name))
            image.seek(0)
            image.load()
            return _shrink(image, name)
    except FileRejected:
        raise
    except Image.DecompressionBombError as e:
        raise FileRejected(_too_many_pixels(name)) from e
    # Pillow raises ValueError for modes and data it can't convert.
    except (UnidentifiedImageError, OSError, SyntaxError, EOFError, ValueError) as e:
        raise FileRejected(UNSUPPORTED_FILE_MESSAGE.format(name=name)) from e


def _too_many_pixels(name: str) -> str:
    return (
        f"{name} is too large to read: scale it down to under "
        f"{MAX_DECODE_PIXELS // 1_000_000} megapixels."
    )


def _shrink(image: Image.Image, name: str) -> tuple[bytes, str]:
    """The first frame, scaled to fit ``MAX_IMAGE_SIDE`` in place: PNG when
    it has transparency and fits, JPEG otherwise."""
    if image.mode.startswith("I"):
        # 16- and 32-bit samples: converting clips them at 255, so scale the
        # 16-bit range into 8 bits first (a 16-bit PNG opens as "I;16"/"I").
        image = image.convert("I").point(lambda v: v * (1 / 256)).convert("L")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    # Turned after shrinking, so only the small copy is ever rotated.
    ImageOps.exif_transpose(image, in_place=True)
    has_alpha = image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    )
    frame = image.convert("RGBA" if has_alpha else "RGB")
    if has_alpha:
        png = io.BytesIO()
        frame.save(png, format="PNG", optimize=True)
        if png.tell() <= MAX_IMAGE_BYTES:
            return png.getvalue(), "image/png"
        background = Image.new("RGB", frame.size, (255, 255, 255))
        background.paste(frame, mask=frame)
        frame = background
    jpeg = io.BytesIO()
    frame.save(jpeg, format="JPEG", quality=_JPEG_QUALITY, optimize=True)
    if jpeg.tell() > MAX_IMAGE_BYTES:
        raise FileRejected(
            f"{name} is too large to send, even scaled down to "
            f"{MAX_IMAGE_SIDE} pixels a side."
        )
    return jpeg.getvalue(), "image/jpeg"
