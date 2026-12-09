"""convert, which coerces a value to the type of the block input it feeds.

Property: it reports a value it can't convert with ValueError or TypeError,
and raises nothing else.

Input: byte 0 picks the target type (and bit 7 parses the rest as JSON first),
the rest is the value.
"""

import json

from fuzz.harness import fuzz, target_imports, text

with target_imports(__name__, "backend.util.type"):
    from backend.util.type import convert

TARGETS = (
    int,
    float,
    str,
    bool,
    list,
    dict,
    tuple,
    set,
    list[int],
    list[str],
    dict[str, int],
    dict[str, list[int]],
    int | None,
    list[dict[str, str]],
    tuple[int, str],
    set[float],
)


def test_one_input(data: bytes) -> None:
    if not data:
        return
    decoded = text(data[1:])
    value: object = decoded
    if data[0] & 0x80:
        try:
            value = json.loads(decoded)
        except (ValueError, RecursionError):
            pass
    try:
        convert(value, TARGETS[data[0] % len(TARGETS)])
    except (ValueError, TypeError):
        pass


if __name__ == "__main__":
    fuzz(test_one_input)
