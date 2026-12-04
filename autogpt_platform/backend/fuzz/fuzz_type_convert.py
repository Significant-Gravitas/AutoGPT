"""Block input coercion reports incompatible values through ValueError or TypeError."""

import json
import sys
from importlib import import_module

from fuzz.network import offline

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
    from backend.util.type import convert

    if not data:
        return
    text = data[1:].decode("utf-8", "replace")
    value = text
    if data[0] & 0x80:
        try:
            value = json.loads(text)
        except (ValueError, RecursionError):
            pass
    try:
        convert(value, TARGETS[data[0] % len(TARGETS)])
    except (ValueError, TypeError):
        pass


def main() -> None:
    atheris = import_module("atheris")
    with offline():
        with atheris.instrument_imports(include=["backend.util.type"]):
            test_one_input(b"")
        atheris.Setup(sys.argv, atheris.instrument_func(test_one_input))
        atheris.Fuzz()


if __name__ == "__main__":
    main()
