"""sanitize_filename, which names the files users upload and blocks write.

Property: it never raises, and the name it returns
- holds no path separator, character Windows reserves, control character or
  lone surrogate;
- isn't empty or only dots, such as "." and "..";
- fits MAX_FILENAME_LENGTH characters and MAX_FILENAME_BYTES UTF-8 bytes.

Input: bit 0 of byte 0 keeps lone surrogates, the rest is the name.
"""

import re

from fuzz.harness import fuzz, target_imports, text

with target_imports(__name__, "backend.util.filename"):
    from backend.util.filename import (
        MAX_FILENAME_BYTES,
        MAX_FILENAME_LENGTH,
        sanitize_filename,
    )

UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f-\x9f\ud800-\udfff]')


def test_one_input(data: bytes) -> None:
    if not data:
        return
    name = sanitize_filename(text(data[1:], surrogates=bool(data[0] & 1)))
    if unsafe := UNSAFE.search(name):
        raise AssertionError(f"Kept {unsafe[0]!r} in {name!r}")
    if not name.strip("."):
        raise AssertionError(f"Returned {name!r}")
    if len(name) > MAX_FILENAME_LENGTH:
        raise AssertionError(f"Returned {len(name)} characters")
    if (size := len(name.encode("utf-8"))) > MAX_FILENAME_BYTES:
        raise AssertionError(f"Returned {size} bytes")


if __name__ == "__main__":
    fuzz(test_one_input)
