#!/usr/bin/env python3
"""Draw the tray program's four icons and write them as `.ico` files.

    python scripts/make_tray_icons.py

writes autogpt_local_executor/tray/icons/<name>.ico, each with the picture
at 16, 20, 24, 32 and 48 pixels: the sizes Windows asks for in the
notification area from 100% to 300% scaling. The files are committed, and
tests/test_tray_windows.py holds them to what this script draws.

They are placeholders, drawn here from circles and bars so that nobody
else's artwork is in the package: no AutoGPT logo. Each is a disc with a
dark rim outside a white ring, so that its edge shows on a light taskbar
and on a dark one, and each differs from the others by shape as well as
by colour:

- connected: a solid green disc.
- disconnected: a grey ring with nothing in it.
- paused: an amber disc with the two bars of a pause button.
- in-use (a chat is using this computer): a red disc with a white centre,
  the largest and brightest of the four.
"""

from __future__ import annotations

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ICONS = ROOT / "autogpt_local_executor" / "tray" / "icons"
SIZES = (16, 20, 24, 32, 48)
# Points looked at across each pixel, each way, for a smooth edge.
SAMPLES = 8

DARK, WHITE, CLEAR = (22, 26, 34, 255), (255, 255, 255, 255), (0, 0, 0, 0)
GREEN, GREY, AMBER, RED = (
    (30, 158, 88, 255),
    (138, 144, 154, 255),
    (236, 164, 22, 255),
    (228, 52, 46, 255),
)

# Each picture, back to front: a disc (its radius, as a part of the
# picture's width) or a bar (left, top, right, bottom), and its colour.
Shape = tuple[float, ...]
PICTURES: dict[str, list[tuple[Shape, tuple[int, int, int, int]]]] = {
    "connected": [((0.49,), DARK), ((0.45,), WHITE), ((0.37,), GREEN)],
    "disconnected": [((0.49,), DARK), ((0.45,), GREY), ((0.31,), DARK), ((0.27,), CLEAR)],
    "paused": [
        ((0.49,), DARK),
        ((0.45,), WHITE),
        ((0.37,), AMBER),
        ((0.36, 0.32, 0.46, 0.68), DARK),
        ((0.54, 0.32, 0.64, 0.68), DARK),
    ],
    "in-use": [((0.5,), DARK), ((0.47,), WHITE), ((0.41,), RED), ((0.16,), WHITE)],
}


def pixels(name: str, size: int) -> list[tuple[int, int, int, int]]:
    """The picture at `size` pixels, row by row from the top: each pixel
    the average of the colours at SAMPLES x SAMPLES points across it."""
    steps = size * SAMPLES
    out = []
    for row in range(size):
        for column in range(size):
            red = green = blue = alpha = 0
            for sample in range(SAMPLES * SAMPLES):
                # The point's place, in half-steps, so that the sums stay whole numbers.
                x = 2 * (column * SAMPLES + sample % SAMPLES) + 1
                y = 2 * (row * SAMPLES + sample // SAMPLES) + 1
                colour = CLEAR
                for shape, paint in PICTURES[name]:
                    if len(shape) == 1:
                        inside = (x - steps) ** 2 + (y - steps) ** 2 <= (shape[0] * 2 * steps) ** 2
                    else:
                        left, top, right, bottom = (edge * 2 * steps for edge in shape)
                        inside = left <= x <= right and top <= y <= bottom
                    if inside:
                        colour = paint
                red += colour[0] * colour[3]
                green += colour[1] * colour[3]
                blue += colour[2] * colour[3]
                alpha += colour[3]
            points = SAMPLES * SAMPLES
            if alpha:
                out.append((red // alpha, green // alpha, blue // alpha, alpha // points))
            else:
                out.append(CLEAR)
    return out


def image(name: str, size: int) -> bytes:
    """One size of the picture as an `.ico` holds it: a bitmap header, the
    pixels from the bottom row up as blue, green, red and alpha, and a mask
    of one bit a pixel, set where the picture is clear."""
    drawn = pixels(name, size)
    rows = [drawn[row * size : (row + 1) * size] for row in reversed(range(size))]
    colours = b"".join(bytes((b, g, r, a)) for row in rows for (r, g, b, a) in row)
    mask = b""
    for row in rows:
        bits = bytearray((size + 31) // 32 * 4)
        for column, pixel in enumerate(row):
            if pixel[3] == 0:
                bits[column // 8] |= 0x80 >> (column % 8)
        mask += bytes(bits)
    # BITMAPINFOHEADER: the height counts the pixels and the mask, and the
    # image's size is left at 0, as it may be for pixels kept as they are.
    header = struct.pack("<IiiHHIIiiII", 40, size, 2 * size, 1, 32, 0, 0, 0, 0, 0, 0)
    return header + colours + mask


def ico(name: str) -> bytes:
    """The `.ico` file for one picture, with every size in it."""
    images = [image(name, size) for size in SIZES]
    directory = struct.pack("<HHH", 0, 1, len(images))
    offset = len(directory) + 16 * len(images)
    for size, data in zip(SIZES, images):
        directory += struct.pack("<BBBBHHII", size, size, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    return directory + b"".join(images)


def main() -> None:
    ICONS.mkdir(parents=True, exist_ok=True)
    for name in PICTURES:
        (ICONS / f"{name}.ico").write_bytes(ico(name))
        print(ICONS / f"{name}.ico")


if __name__ == "__main__":
    main()
