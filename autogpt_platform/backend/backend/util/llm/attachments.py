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
import posixpath
from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote, urlparse

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict

from backend.data.llm_registry.llm_models import LLMModel
from backend.util.file import MediaFileType, parse_data_uri, store_media_file

if TYPE_CHECKING:
    from backend.data.execution import ExecutionContext

# Kept under every provider's limits (3 Dec 2026): Anthropic takes 10 MB of
# base64 an image (5 MB on Bedrock), 8000 px a side, and only 3000 px a side
# once a request has more than 20 images; OpenAI fits images into 2048 px.
# 3.75 MB of bytes is 5 MB of base64. A larger image is scaled down to fit.
MAX_IMAGE_BYTES = 3_750_000
MAX_IMAGE_SIDE = 2000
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
_PDF_MAGIC = b"%PDF-"
_JPEG_QUALITY = 85

UNSUPPORTED_FILE_MESSAGE = (
    "{name} is not a file the model can read. Send PNG, JPEG, GIF or WebP "
    "images, or PDF files."
)

AttachmentKind = Literal["image", "pdf"]


class LLMAttachment(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: AttachmentKind
    mime_type: str
    data_base64: str
    filename: str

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
        total += len(attachment.data_base64) * 3 // 4
        if total > MAX_TOTAL_FILE_BYTES:
            raise ValueError(
                "The files are too large to send together: keep them under "
                f"{MAX_TOTAL_FILE_BYTES // (1024 * 1024)} MB in total."
            )
        attachments.append(attachment)
    return attachments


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
    """A copy of *prompt* with each file part replaced by a short note, in the
    same provider's text part, so the copy can be shown and sent again."""
    copied: list[dict] = []
    for message in prompt:
        content = message.get("content")
        if not isinstance(content, list) or not any(
            _note_for(part) for part in content
        ):
            copied.append(message)
            continue
        copied.append(
            {**message, "content": [_note_for(part) or part for part in content]}
        )
    return copied


def _note_for(part: object) -> dict | None:
    if not isinstance(part, dict):
        return None
    kind = part.get("type")
    if kind in ("image", "image_url"):
        return {"type": "text", "text": "[image omitted]"}
    if kind in ("document", "file"):
        return {"type": "text", "text": "[PDF omitted]"}
    if kind == "input_image":
        return {"type": "input_text", "text": "[image omitted]"}
    if kind == "input_file":
        return {"type": "input_text", "text": "[PDF omitted]"}
    return None


def _anthropic_part(attachment: LLMAttachment) -> dict:
    source = {
        "type": "base64",
        "media_type": attachment.mime_type,
        "data": attachment.data_base64,
    }
    if attachment.kind == "pdf":
        return {"type": "document", "source": source, "title": attachment.filename}
    return {"type": "image", "source": source}


def _openai_responses_part(attachment: LLMAttachment) -> dict:
    if attachment.kind == "pdf":
        return {
            "type": "input_file",
            "filename": attachment.filename,
            "file_data": attachment.data_uri,
        }
    return {"type": "input_image", "image_url": attachment.data_uri}


def _chat_completions_part(attachment: LLMAttachment) -> dict:
    if attachment.kind == "pdf":
        return {
            "type": "file",
            "file": {"filename": attachment.filename, "file_data": attachment.data_uri},
        }
    return {"type": "image_url", "image_url": {"url": attachment.data_uri}}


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
        with Image.open(io.BytesIO(raw)) as image:
            mime_type = _IMAGE_FORMATS.get(image.format or "")
            if mime_type is None:
                raise ValueError(UNSUPPORTED_FILE_MESSAGE.format(name=name))
            limit = Image.MAX_IMAGE_PIXELS
            if limit is not None and image.width * image.height > limit:
                raise ValueError(f"{name} has too many pixels to read.")
            animated = bool(getattr(image, "is_animated", False))
            if (
                not animated
                and image.format != "MPO"
                and max(image.size) <= MAX_IMAGE_SIDE
                and len(raw) <= MAX_IMAGE_BYTES
            ):
                image.verify()
                return raw, mime_type
            image.seek(0)
            image.load()
            return _shrink(image, name)
    except Image.DecompressionBombError as e:
        raise ValueError(f"{name} has too many pixels to read.") from e
    except (UnidentifiedImageError, OSError, SyntaxError, EOFError) as e:
        raise ValueError(UNSUPPORTED_FILE_MESSAGE.format(name=name)) from e


def _shrink(image: Image.Image, name: str) -> tuple[bytes, str]:
    """The first frame, scaled to fit ``MAX_IMAGE_SIDE``: PNG when it has
    transparency and fits, JPEG otherwise."""
    frame = image.copy()
    frame.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    has_alpha = frame.mode in ("RGBA", "LA") or (
        frame.mode == "P" and "transparency" in frame.info
    )
    if has_alpha:
        png = io.BytesIO()
        frame.convert("RGBA").save(png, format="PNG", optimize=True)
        if png.tell() <= MAX_IMAGE_BYTES:
            return png.getvalue(), "image/png"
        background = Image.new("RGB", frame.size, (255, 255, 255))
        background.paste(frame.convert("RGBA"), mask=frame.convert("RGBA"))
        frame = background
    jpeg = io.BytesIO()
    frame.convert("RGB").save(jpeg, format="JPEG", quality=_JPEG_QUALITY, optimize=True)
    if jpeg.tell() > MAX_IMAGE_BYTES:
        raise ValueError(
            f"{name} is too large to send, even scaled down to "
            f"{MAX_IMAGE_SIDE} pixels a side."
        )
    return jpeg.getvalue(), "image/jpeg"
