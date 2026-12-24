"""SafeJson and sanitize_json, which clean what the platform stores as JSON,
such as block inputs and outputs, and nesting_depth, which the executor
measures inputs with.

Properties:
- nesting_depth never raises;
- for a value nested no deeper than the executor stores, SafeJson never
  raises, and holds the value with PostgreSQL's unsupported control characters
  taken out of every string and key, and nothing else changed.

Deeper values are out of scope: the executor refuses inputs nested past
MAX_STORED_JSON_DEPTH before any block runs (backend/executor/input_depth.py),
and sanitize_json turns a value too deep to serialize into a string by design.

Input: with bit 0 of byte 0 set, the rest builds a value, with what JSON can't
hold: NaN, infinities and lone surrogates. Otherwise the rest is JSON.
"""

import math
import struct

from fuzz.harness import fuzz, target_imports

with target_imports(__name__, "backend.util.json"):
    from backend.util.json import (
        POSTGRES_CONTROL_CHARS,
        SafeJson,
        loads,
        nesting_depth,
    )

# Copied from backend/executor/input_depth.py rather than imported: that module
# imports backend.data.execution and its Prisma models, which this harness
# would then load and bundle. corpus_test.py checks the two agree.
MAX_STORED_JSON_DEPTH = 127
# Deep enough to pass the stored depth, shallow enough to build by recursion.
MAX_BUILT_DEPTH = MAX_STORED_JSON_DEPTH + 16


def test_one_input(data: bytes) -> None:
    if not data:
        return
    if data[0] & 1:
        value = _build(_Reader(data[1:]), 0)
    elif (value := loads(data[1:], fallback=None)) is None:
        return
    if nesting_depth(value) > MAX_STORED_JSON_DEPTH:
        return
    stored = SafeJson(value).data
    expected = _without_controls(value)
    if not _same(stored, expected):
        raise AssertionError(f"Stored {value!r} as {stored!r}, not {expected!r}")


class _Reader:
    """The input's bytes, read in order, then zeros once they run out."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.position = 0

    def take(self, size: int) -> bytes:
        chunk = self.data[self.position : self.position + size]
        self.position += size
        return chunk.ljust(size, b"\0")

    def byte(self) -> int:
        return self.take(1)[0]

    def string(self) -> str:
        """Up to 31 characters: one byte each, or with bit 5 of the first byte,
        two bytes each, reaching lone surrogates."""
        head = self.byte()
        width = 2 if head & 0x20 else 1
        return "".join(
            chr(int.from_bytes(self.take(width), "big")) for _ in range(head & 0x1F)
        )


def _build(reader: _Reader, depth: int) -> object:
    kind = reader.byte() % 8 if depth < MAX_BUILT_DEPTH else 0
    if kind == 0:
        return reader.string()
    if kind == 1:
        return int.from_bytes(reader.take(8), "big", signed=True)
    if kind == 2:
        return struct.unpack(">d", reader.take(8))[0]
    if kind == 3:
        return (None, True, False)[reader.byte() % 3]
    size = reader.byte() % (4 if kind in (4, 6) else 2)
    if kind in (4, 5):
        return [_build(reader, depth + 1) for _ in range(size)]
    return {reader.string(): _build(reader, depth + 1) for _ in range(size)}


def _without_controls(value: object) -> object:
    if isinstance(value, str):
        return POSTGRES_CONTROL_CHARS.sub("", value)
    if isinstance(value, list):
        return [_without_controls(item) for item in value]
    if isinstance(value, dict):
        return {
            _without_controls(key): _without_controls(item)
            for key, item in value.items()
        }
    return value


def _same(left: object, right: object) -> bool:
    """Equal and of the same types all the way down, with NaN equal to NaN."""
    if type(left) is not type(right):
        return False
    if isinstance(left, float) and isinstance(right, float):
        return left == right or (math.isnan(left) and math.isnan(right))
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(map(_same, left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return len(left) == len(right) and all(
            left_key == right_key and _same(left_item, right_item)
            for (left_key, left_item), (right_key, right_item) in zip(
                left.items(), right.items()
            )
        )
    return left == right


if __name__ == "__main__":
    fuzz(test_one_input)
