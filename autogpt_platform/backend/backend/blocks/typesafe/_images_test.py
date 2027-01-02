"""How a picture is made to fit what TypeSafe takes beside Jev's state, or left out."""

import base64
import io
import struct
import zlib

import pytest
from PIL import Image

from backend.blocks.typesafe._images import (
    LONGEST_SIDE,
    SHORTEST_SIDE,
    JevImage,
    jev_image,
)


def _picture(size: tuple[int, int], format: str = "PNG") -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, "white").save(out, format=format)
    return out.getvalue()


def _size_of(image: JevImage) -> tuple[int, int]:
    with Image.open(io.BytesIO(base64.b64decode(image.data_base64))) as opened:
        return opened.size


def _png_header_only(width: int, height: int) -> bytes:
    """A PNG that says it is this large and holds no pixels at all."""
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    chunk = b"IHDR" + header
    crc = struct.pack(">I", zlib.crc32(chunk))
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", len(header)) + chunk + crc


def test_the_sides_are_typesafes():
    assert (SHORTEST_SIDE, LONGEST_SIDE) == (280, 1568)


@pytest.mark.parametrize(
    "format, kept", [("PNG", "png"), ("JPEG", "jpg")], ids=["png", "jpeg"]
)
@pytest.mark.parametrize("size", [(1280, 720), (1568, 280), (280, 1568)])
def test_a_picture_that_fits_goes_as_it_came(format, kept, size):
    raw = _picture(size, format)

    image = jev_image(raw)

    assert image is not None
    assert (image.format, base64.b64decode(image.data_base64)) == (kept, raw)


@pytest.mark.parametrize(
    "size, scaled",
    [
        ((2560, 1440), (1568, 882)),
        ((1440, 2560), (882, 1568)),
        ((3136, 3136), (1568, 1568)),
        ((1569, 281), (1568, 280)),
    ],
)
@pytest.mark.parametrize("format", ["PNG", "JPEG"])
def test_a_larger_picture_is_scaled_down_to_fit(size, scaled, format):
    image = jev_image(_picture(size, format))

    assert image is not None
    assert (image.format, _size_of(image)) == ("png", scaled)


@pytest.mark.parametrize("size", [(279, 720), (720, 279), (1569, 280), (4000, 500)])
def test_a_picture_whose_shorter_side_is_too_short_is_left_out(size):
    """TypeSafe never enlarges one, and neither does this."""
    assert jev_image(_picture(size)) is None


@pytest.mark.parametrize(
    "raw",
    [b"", b"not a picture", _picture((800, 600), "GIF"), _picture((800, 600), "BMP")],
    ids=["empty", "text", "gif", "bmp"],
)
def test_what_is_no_png_or_jpeg_is_left_out(raw):
    assert jev_image(raw) is None


def test_a_picture_too_large_to_decode_is_left_out_before_it_is_decoded():
    assert jev_image(_png_header_only(20_000, 20_000)) is None


def test_the_picture_stays_out_of_its_repr():
    image = JevImage(format="png", data_base64="aW1hZ2UgYnl0ZXM=")

    assert "aW1hZ2UgYnl0ZXM=" not in repr(image)
    assert image.asset() == {
        "type": "image",
        "format": "png",
        "data_base64": "aW1hZ2UgYnl0ZXM=",
    }
    assert image.mime_type == "image/png"
