import base64
import io
import os
import sys
from unittest.mock import AsyncMock, patch

import pytest
from PIL import Image

from backend.api.features.workspace import preview_render
from backend.api.features.workspace.preview_render import (
    RenderFailed,
    RenderUnavailable,
)
from backend.data.execution import ExecutionContext
from backend.data.llm_registry.llm_models import LLMModel
from backend.util.file import MediaFileType
from backend.util.llm import attachments
from backend.util.llm.attachments import (
    MAX_IMAGE_SIDE,
    MAX_PDF_PAGES,
    LLMAttachment,
    check_model_accepts,
    load_attachments,
    to_attachment,
    user_message,
    without_file_data,
)
from backend.util.llm.pdf_pages import page_count
from backend.util.prompt import estimate_file_tokens

# A one-page PDF, as small as a valid one gets.
PDF_BYTES = (
    b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n"
    b"2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n"
    b"3 0 obj<</Type/Page/Parent 2 0 R/MediaBox[0 0 10 10]>>endobj\n"
    b"trailer<</Root 1 0 R>>\n%%EOF"
)


def image_bytes(
    size: tuple[int, int], fmt: str = "PNG", mode: str = "RGB", **save: object
) -> bytes:
    out = io.BytesIO()
    Image.new(mode, size, "red" if mode in ("RGB", "CMYK") else (255, 0, 0, 128)).save(
        out, format=fmt, **save
    )
    return out.getvalue()


def decoded(attachment: LLMAttachment) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(attachment.data_base64)))


def data_uri(raw: bytes, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode()}"


# ---- reading a file's bytes ----------------------------------------------


def test_a_small_image_is_sent_as_it_is():
    raw = image_bytes((64, 48))

    attachment = to_attachment(raw, "cat.png")

    assert attachment.kind == "image"
    assert attachment.mime_type == "image/png"
    assert base64.b64decode(attachment.data_base64) == raw
    assert attachment.filename == "cat.png"


@pytest.mark.parametrize(
    "fmt, mime",
    [("JPEG", "image/jpeg"), ("WEBP", "image/webp"), ("GIF", "image/gif")],
)
def test_each_image_format_keeps_its_type(fmt: str, mime: str):
    attachment = to_attachment(image_bytes((20, 20), fmt), "x")

    assert attachment.mime_type == mime


def test_the_type_comes_from_the_bytes_not_the_name():
    attachment = to_attachment(image_bytes((20, 20), "JPEG"), "photo.png")

    assert attachment.mime_type == "image/jpeg"


def test_a_large_photo_is_scaled_down_to_fit():
    attachment = to_attachment(image_bytes((4000, 3000), "JPEG"), "big.jpg")

    image = decoded(attachment)
    assert image.size == (MAX_IMAGE_SIDE, 1500)
    assert attachment.mime_type == "image/jpeg"


def test_a_large_transparent_image_stays_png():
    raw = image_bytes((3000, 1000), "PNG", mode="RGBA")

    attachment = to_attachment(raw, "logo.png")

    image = decoded(attachment)
    assert attachment.mime_type == "image/png"
    assert image.mode == "RGBA"
    assert max(image.size) == MAX_IMAGE_SIDE


def noise_png(side: int) -> bytes:
    out = io.BytesIO()
    Image.frombytes("RGB", (side, side), os.urandom(side * side * 3)).save(
        out, format="PNG"
    )
    return out.getvalue()


def test_an_image_over_the_byte_limit_is_recompressed(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(attachments, "MAX_IMAGE_BYTES", 150_000)
    raw = noise_png(300)
    assert len(raw) > 150_000

    attachment = to_attachment(raw, "noise.png")

    assert len(base64.b64decode(attachment.data_base64)) <= 150_000
    assert attachment.mime_type == "image/jpeg"
    assert decoded(attachment).size == (300, 300)


def test_an_image_too_large_even_scaled_down_is_refused(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(attachments, "MAX_IMAGE_BYTES", 1_000)

    with pytest.raises(ValueError, match="too large to send"):
        to_attachment(noise_png(100), "noise.png")


def test_an_animated_gif_sends_its_first_frame():
    frames = [Image.new("RGB", (30, 30), color) for color in ("red", "blue")]
    out = io.BytesIO()
    frames[0].save(out, format="GIF", save_all=True, append_images=frames[1:])

    attachment = to_attachment(out.getvalue(), "loop.gif")

    image = decoded(attachment)
    assert not getattr(image, "is_animated", False)
    red, _, blue = image.convert("RGB").getpixel((0, 0))  # type: ignore[misc]
    assert red > 200 and blue < 50


def test_a_pdf_is_sent_as_a_pdf_named_pdf():
    attachment = to_attachment(PDF_BYTES, "file-1")

    assert attachment.kind == "pdf"
    assert attachment.mime_type == "application/pdf"
    assert attachment.filename == "file-1.pdf"
    assert base64.b64decode(attachment.data_base64) == PDF_BYTES


@pytest.mark.parametrize(
    "raw",
    [b"plain text, not a file", image_bytes((10, 10), "BMP"), b"\x89PNG\r\n\x1a\nbad"],
)
def test_other_files_are_refused_with_the_formats_to_use(raw: bytes):
    with pytest.raises(ValueError, match="Send PNG, JPEG, GIF or WebP images"):
        to_attachment(raw, "notes.txt")


def test_an_image_with_too_many_pixels_is_refused(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(attachments, "MAX_DECODE_PIXELS", 1_000_000)

    with pytest.raises(ValueError, match="scale it down to under 1 megapixels"):
        to_attachment(image_bytes((2500, 500)), "huge.png")


def test_a_large_jpeg_is_decoded_at_a_fraction_of_its_size(
    monkeypatch: pytest.MonkeyPatch,
):
    """A 4000x3000 JPEG (12 MP) decodes at half size, under a 4 MP budget."""
    monkeypatch.setattr(attachments, "MAX_DECODE_PIXELS", 4_000_000)

    attachment = to_attachment(image_bytes((4000, 3000), "JPEG"), "photo.jpg")

    assert decoded(attachment).size == (MAX_IMAGE_SIDE, 1500)


# ---- which models read which files ---------------------------------------


def test_a_model_that_reads_no_files_is_refused_before_reading_them():
    model = LLMModel.OPENAI_GPT_OSS_120B
    assert not model.supports_image_input and not model.supports_pdf_input

    with pytest.raises(ValueError, match="can't read files"):
        check_model_accepts(model)


def test_a_pdf_for_an_images_only_model_is_refused():
    model = LLMModel.META_LLAMA_4_SCOUT
    assert model.supports_image_input and not model.supports_pdf_input

    check_model_accepts(model)
    check_model_accepts(model, {"image"})
    with pytest.raises(ValueError, match="can't read PDF files, only images"):
        check_model_accepts(model, {"image", "pdf"})


def test_claude_and_gpt_read_images_and_pdfs():
    for model in (LLMModel.CLAUDE_4_6_SONNET, LLMModel.GPT5_4):
        check_model_accepts(model, {"image", "pdf"})


# ---- the message each provider gets --------------------------------------


IMAGE = LLMAttachment(
    kind="image", mime_type="image/png", data_base64="aW1n", filename="a.png"
)
PDF = LLMAttachment(
    kind="pdf", mime_type="application/pdf", data_base64="cGRm", filename="b.pdf"
)


def test_anthropic_gets_the_files_ahead_of_the_text():
    message = user_message("anthropic", "Describe them", [IMAGE, PDF])

    assert message == {
        "role": "user",
        "content": [
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": "aW1n"},
            },
            {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": "application/pdf",
                    "data": "cGRm",
                },
                "title": "b.pdf",
            },
            {"type": "text", "text": "Describe them"},
        ],
    }


def test_openai_gets_responses_api_parts():
    message = user_message("openai", "Describe them", [IMAGE, PDF])

    assert message["content"] == [
        {"type": "input_text", "text": "Describe them"},
        {"type": "input_image", "image_url": "data:image/png;base64,aW1n"},
        {
            "type": "input_file",
            "filename": "b.pdf",
            "file_data": "data:application/pdf;base64,cGRm",
        },
    ]


def test_openrouter_gets_chat_completions_parts():
    message = user_message("open_router", "Describe them", [IMAGE, PDF])

    assert message["content"] == [
        {"type": "text", "text": "Describe them"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aW1n"}},
        {
            "type": "file",
            "file": {
                "filename": "b.pdf",
                "file_data": "data:application/pdf;base64,cGRm",
            },
        },
    ]


@pytest.mark.parametrize("provider", ["anthropic", "openai", "open_router"])
def test_files_without_a_prompt_send_no_empty_text(provider: str):
    message = user_message(provider, "", [IMAGE])

    assert len(message["content"]) == 1
    assert "text" not in message["content"][0]


def test_ollama_gets_no_files():
    with pytest.raises(ValueError, match="Ollama"):
        user_message("ollama", "hi", [IMAGE])


@pytest.mark.parametrize("provider", ["anthropic", "openai", "open_router"])
def test_the_shown_prompt_is_plain_text_without_the_file_bytes(provider: str):
    prompt = [
        {"role": "system", "content": "Be brief."},
        user_message(provider, "Describe them", [IMAGE, PDF]),
    ]

    shown = without_file_data(prompt)

    assert shown[0] is prompt[0]
    assert shown[1]["role"] == "user"
    # Plain text, so another block can send it to a model of any provider.
    assert isinstance(shown[1]["content"], str)
    assert "aW1n" not in shown[1]["content"] and "cGRm" not in shown[1]["content"]
    assert "Describe them" in shown[1]["content"]
    assert "[image omitted]" in shown[1]["content"]
    assert "[PDF omitted]" in shown[1]["content"]
    # The prompt sent is left as it was.
    assert "aW1n" in str(prompt)


# ---- loading the files a block was given ---------------------------------


@pytest.fixture
def context() -> ExecutionContext:
    return ExecutionContext(user_id="user-1", graph_exec_id="exec-1")


async def test_files_load_with_names_from_their_urls(context: ExecutionContext):
    png = image_bytes((10, 10))
    stored = AsyncMock(
        side_effect=[data_uri(png, "image/png"), data_uri(PDF_BYTES, "x/y")]
    )

    with (
        patch.object(attachments, "store_media_file", stored),
        patch.object(preview_render, "render_in_child", AsyncMock(return_value=b"1")),
    ):
        loaded = await load_attachments(
            [
                MediaFileType("https://example.com/pics/my%20cat.png?x=1"),
                MediaFileType("data:application/pdf;base64,AAAA"),
            ],
            context,
        )

    assert [(a.kind, a.filename) for a in loaded] == [
        ("image", "my cat.png"),
        ("pdf", "file-2.pdf"),
    ]
    assert stored.await_args_list[0].kwargs["return_format"] == "for_external_api"


async def test_too_many_files_are_refused_before_any_is_read(
    context: ExecutionContext,
):
    stored = AsyncMock()

    with patch.object(attachments, "store_media_file", stored):
        with pytest.raises(ValueError, match="Too many files"):
            await load_attachments(
                [MediaFileType("data:,x")] * (attachments.MAX_FILES + 1), context
            )

    stored.assert_not_awaited()


async def test_files_too_large_together_are_refused(
    context: ExecutionContext, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(attachments, "MAX_TOTAL_FILE_BYTES", len(PDF_BYTES) + 10)
    stored = AsyncMock(return_value=data_uri(PDF_BYTES, "application/pdf"))

    with (
        patch.object(attachments, "store_media_file", stored),
        patch.object(preview_render, "render_in_child", AsyncMock(return_value=b"1")),
    ):
        with pytest.raises(ValueError, match="too large to send together"):
            await load_attachments([MediaFileType("a"), MediaFileType("b")], context)


async def test_a_pdf_page_count_reaches_the_token_estimate(context: ExecutionContext):
    stored = AsyncMock(return_value=data_uri(PDF_BYTES, "application/pdf"))
    counted = AsyncMock(return_value=b"40")

    with (
        patch.object(attachments, "store_media_file", stored),
        patch.object(preview_render, "render_in_child", counted),
    ):
        (pdf,) = await load_attachments([MediaFileType("doc")], context)

    assert pdf.pages == 40
    assert counted.await_args is not None
    assert counted.await_args.args[0] is page_count
    for provider in ("anthropic", "openai", "open_router"):
        part = user_message(provider, "", [pdf])
        assert estimate_file_tokens([part]) == 40 * 3000, provider


async def test_a_pdf_over_the_page_limit_is_refused(context: ExecutionContext):
    stored = AsyncMock(return_value=data_uri(PDF_BYTES, "application/pdf"))
    counted = AsyncMock(return_value=str(MAX_PDF_PAGES + 1).encode())

    with (
        patch.object(attachments, "store_media_file", stored),
        patch.object(preview_render, "render_in_child", counted),
    ):
        with pytest.raises(ValueError, match="has 101 pages"):
            await load_attachments([MediaFileType("doc")], context)


async def test_a_pdf_that_cant_be_counted_is_refused(context: ExecutionContext):
    """An uncounted PDF could pass the window and price-step checks as one
    page, so it isn't sent."""
    stored = AsyncMock(return_value=data_uri(PDF_BYTES, "application/pdf"))

    with (
        patch.object(attachments, "store_media_file", stored),
        patch.object(
            preview_render, "render_in_child", AsyncMock(side_effect=RenderFailed())
        ),
    ):
        with pytest.raises(ValueError, match="could not be read as a PDF"):
            await load_attachments([MediaFileType("doc")], context)


def test_a_photo_turned_by_exif_is_turned_in_its_pixels():
    """A landscape-shot JPEG tagged "rotate 90" reaches the model upright."""
    exif = Image.Exif()
    exif[0x0112] = 6
    raw = image_bytes((400, 300), "JPEG", exif=exif.tobytes())

    attachment = to_attachment(raw, "phone.jpg")

    image = decoded(attachment)
    assert image.size == (300, 400)
    assert image.getexif().get(0x0112, 1) == 1


def test_page_count_reads_a_multi_page_pdf():
    """The renderer the child process runs, run here directly."""
    out = io.BytesIO()
    pages = [Image.new("RGB", (50, 50), "white") for _ in range(3)]
    pages[0].save(out, format="PDF", save_all=True, append_images=pages[1:])

    assert page_count(out.getvalue(), 0) == b"3"


async def test_a_host_that_cant_count_pages_says_so(context: ExecutionContext):
    """The sandbox failing is the server's problem, not the user's file's."""
    stored = AsyncMock(return_value=data_uri(PDF_BYTES, "application/pdf"))

    with (
        patch.object(attachments, "store_media_file", stored),
        patch.object(
            preview_render,
            "render_in_child",
            AsyncMock(side_effect=RenderUnavailable()),
        ),
    ):
        with pytest.raises(ValueError, match="can't be read on this server"):
            await load_attachments([MediaFileType("doc")], context)


@pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the sandboxed child needs RLIMIT_AS, which macOS refuses",
)
async def test_the_sandboxed_child_counts_the_pages():
    out = io.BytesIO()
    pages = [Image.new("RGB", (50, 50), "white") for _ in range(3)]
    pages[0].save(out, format="PDF", save_all=True, append_images=pages[1:])

    counted = await preview_render.render_in_child(page_count, out.getvalue(), 0)

    assert counted == b"3"


def test_images_for_a_pdf_only_model_are_refused():
    model = LLMModel.CODESTRAL
    assert model.supports_pdf_input and not model.supports_image_input

    check_model_accepts(model, {"pdf"})
    with pytest.raises(ValueError, match="can't read images, only PDF files"):
        check_model_accepts(model, {"image"})


def test_an_image_format_outside_the_list_is_never_parsed():
    with pytest.raises(ValueError, match="Send PNG, JPEG, GIF or WebP"):
        to_attachment(image_bytes((10, 10), "TIFF"), "scan.tiff")


def test_a_small_cmyk_jpeg_is_sent_as_rgb():
    attachment = to_attachment(image_bytes((40, 40), "JPEG", mode="CMYK"), "print.jpg")

    assert decoded(attachment).mode == "RGB"
    assert attachment.mime_type == "image/jpeg"


def test_a_pillow_conversion_error_is_the_unsupported_file_message(
    monkeypatch: pytest.MonkeyPatch,
):
    def fails(*_: object, **__: object) -> tuple[bytes, str]:
        raise ValueError("conversion from La to L not supported")

    monkeypatch.setattr(attachments, "_shrink", fails)

    with pytest.raises(ValueError, match="Send PNG, JPEG, GIF or WebP"):
        to_attachment(image_bytes((3000, 10)), "odd.png")


def test_a_16_bit_png_keeps_its_contrast():
    row = (1000).to_bytes(2, "little") * 50 + (40000).to_bytes(2, "little") * 50
    image = Image.frombytes("I;16", (100, 100), row * 100)
    out = io.BytesIO()
    image.save(out, format="PNG")

    attachment = to_attachment(out.getvalue(), "scan.png")

    sent = decoded(attachment).convert("L")
    dark, light = sent.getpixel((10, 50)), sent.getpixel((90, 50))
    assert isinstance(dark, int) and isinstance(light, int)
    assert dark < 20 and light > 140


def test_a_png_over_the_pixel_budget_is_refused_before_decoding(
    monkeypatch: pytest.MonkeyPatch,
):
    from PIL import PngImagePlugin

    monkeypatch.setattr(attachments, "MAX_DECODE_PIXELS", 1_000_000)
    raw = image_bytes((2500, 500))

    def no_decoding(*_: object) -> None:
        raise AssertionError("decoded the pixels")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "load", no_decoding)

    with pytest.raises(ValueError, match="scale it down"):
        to_attachment(raw, "huge.png")


@pytest.mark.parametrize("fmt", ["PNG", "WEBP"])
def test_a_png_or_webp_turned_by_exif_is_turned_too(fmt: str):
    exif = Image.Exif()
    exif[0x0112] = 6

    attachment = to_attachment(image_bytes((400, 300), fmt, exif=exif.tobytes()), "x")

    assert decoded(attachment).size == (300, 400)
