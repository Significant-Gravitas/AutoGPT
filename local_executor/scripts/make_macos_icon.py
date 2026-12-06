#!/usr/bin/env python3
"""Pack the Mac app's icon: pictures as `.png` files into one `.icns`.

    python scripts/make_macos_icon.py app-16.png app-32.png app-256.png

writes packaging/standalone/macos/AutoGPT.icns, which the build gives the
app (packaging/standalone/autogpt-shim.spec). The file is committed, and
tests/test_tray_macos.py holds it to what this script packs.

Each picture is kept as it is, byte for byte, under the name macOS has for
a picture of its size: nothing is drawn or scaled here. A picture of 32
pixels is also the 16-point icon of a screen that draws two pixels to a
point, and one of 256 the 128-point icon of such a screen, so each goes in
under both names.

The pictures are a stand-in: the tile with AutoGPT's mark, until the
project's icons are made. Sizes it lacks (128, 512 and 1024 pixels) macOS
makes from the ones there.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ICON = ROOT / "packaging" / "standalone" / "macos" / "AutoGPT.icns"

# The names an `.icns` file has for a picture kept as a PNG, by its width
# in pixels: the icon at one pixel to a point, and the icon of half that
# many points at two.
NAMES: dict[int, tuple[bytes, ...]] = {
    16: (b"icp4",),
    32: (b"icp5", b"ic11"),
    64: (b"icp6", b"ic12"),
    128: (b"ic07",),
    256: (b"ic08", b"ic13"),
    512: (b"ic09", b"ic14"),
    1024: (b"ic10",),
}
_PNG = b"\x89PNG\r\n\x1a\n"


def width_of(png: bytes) -> int:
    """The width of a square PNG picture, from its header, which is the
    first thing in the file."""
    if png[:8] != _PNG or png[12:16] != b"IHDR":
        raise SystemExit("A picture given is not a PNG file")
    width, height = struct.unpack(">II", png[16:24])
    if width != height:
        raise SystemExit(f"A picture given is {width} by {height}, and an icon is square")
    return int(width)


def icns(pictures: list[bytes]) -> bytes:
    """The `.icns` file that holds `pictures`, the smallest first, each
    under every name macOS has for its size."""
    by_width = {width_of(picture): picture for picture in pictures}
    if len(by_width) != len(pictures):
        raise SystemExit("Two of the pictures given have one size")
    entries = b""
    for width in sorted(by_width):
        if width not in NAMES:
            raise SystemExit(
                f"macOS has no icon of {width} pixels. It has: {sorted(NAMES)} pixels."
            )
        for name in NAMES[width]:
            entries += name + struct.pack(">I", 8 + len(by_width[width])) + by_width[width]
    return b"icns" + struct.pack(">I", 8 + len(entries)) + entries


def pictures_of(packed: bytes) -> dict[bytes, bytes]:
    """What an `.icns` file holds: each picture, by the name it is under."""
    if packed[:4] != b"icns" or struct.unpack(">I", packed[4:8])[0] != len(packed):
        raise ValueError("not an .icns file, or not a whole one")
    held: dict[bytes, bytes] = {}
    at = 8
    while at < len(packed):
        name, length = packed[at : at + 4], struct.unpack(">I", packed[at + 4 : at + 8])[0]
        if length < 8 or at + length > len(packed):
            raise ValueError("an entry of the .icns file is longer than the file")
        held[name] = packed[at + 8 : at + length]
        at += length
    return held


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    ICON.parent.mkdir(parents=True, exist_ok=True)
    ICON.write_bytes(icns([Path(given).read_bytes() for given in sys.argv[1:]]))
    print(ICON)


if __name__ == "__main__":
    main()
