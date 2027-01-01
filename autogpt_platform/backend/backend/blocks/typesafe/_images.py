"""Images that Jev reads beside the text of its state.

TypeSafe takes them in a preview of its own, behind a header: a PNG or a JPEG, each side
from 280 to 1568 pixels, and it never resizes one. So a picture is scaled down here, and
one that can't be made to fit is left out.
"""

import base64
import io
import math
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

# Without it, TypeSafe answers a request that carries an image with a 400.
IMAGES_HEADER = "TypeSafe-Danger-Zone-Images"
# Each side, as TypeSafe takes them. The pixels of the whole then keep within its bounds
# too, 78,400 to 2,458,624.
SHORTEST_SIDE, LONGEST_SIDE = 280, 1568
# TypeSafe counts an image as input tokens without saying how many. The largest it takes
# comes to about 3,100 at one token for each 28 by 28 pixels; this leaves room beside it.
IMAGE_TOKENS = 4_096
# TypeSafe takes 16 MiB an image, which is this much once it is in base64.
_MOST_BYTES = 12 * 1024 * 1024
# No screenshot has more: past this a picture is not decoded at all.
_MOST_PIXELS_READ = 50_000_000
_FORMATS: dict[str, Literal["png", "jpg"]] = {"PNG": "png", "JPEG": "jpg"}
_UNREADABLE = (
    UnidentifiedImageError,
    OSError,
    SyntaxError,
    EOFError,
    ValueError,
    Image.DecompressionBombError,
    Image.DecompressionBombWarning,
)


class JevImage(BaseModel):
    model_config = ConfigDict(frozen=True)

    format: Literal["png", "jpg"]
    # Out of the repr, so that no log of the model carries the picture.
    data_base64: str = Field(repr=False)

    @property
    def mime_type(self) -> str:
        return "image/png" if self.format == "png" else "image/jpeg"

    def asset(self) -> dict[str, Any]:
        """As the request's ``assets`` declares it."""
        return {"type": "image", "format": self.format, "data_base64": self.data_base64}


def jev_image(raw: bytes) -> JevImage | None:
    """``raw`` as Jev takes it, scaled down where it is larger; None for anything but a
    PNG or a JPEG, and for one that can't be made to fit. Decoding a large one takes a
    while, so it is called on a worker thread."""
    try:
        with Image.open(io.BytesIO(raw), formats=tuple(_FORMATS)) as image:
            if image.width * image.height > _MOST_PIXELS_READ:
                return None
            size = _fitted_size(image.width, image.height)
            if size is None:
                return None
            kept = _FORMATS.get(image.format or "")
            if size == image.size and kept is not None and len(raw) <= _MOST_BYTES:
                return JevImage(format=kept, data_base64=_base64(raw))
            smaller = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    except _UNREADABLE:
        return None
    return _as_png(smaller)


def _fitted_size(width: int, height: int) -> tuple[int, int] | None:
    """Within TypeSafe's sides and never larger than it is; None where the shorter side
    would then be too short."""
    if min(width, height) <= 0:
        return None
    scale = min(1.0, LONGEST_SIDE / max(width, height))
    size = (math.floor(width * scale), math.floor(height * scale))
    return size if min(size) >= SHORTEST_SIDE else None


def _as_png(image: Image.Image) -> JevImage | None:
    out = io.BytesIO()
    image.save(out, format="PNG")
    if out.tell() > _MOST_BYTES:
        return None
    return JevImage(format="png", data_base64=_base64(out.getvalue()))


def _base64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")
