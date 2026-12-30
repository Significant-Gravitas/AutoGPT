"""Dynamic pin paths in backend.data.dynamic_fields: _$_ for a list index,
_#_ for a dict key and _@_ for an object attribute.

Properties:
- merge_execution_input raises only ValueError, and never sets an attribute
  whose name starts with "_";
- a single pin that assert_safe_pin_name accepts when a workflow is saved
  merges when it runs, and parse_execution_output reads its value back by the
  same name;
- parse_execution_output never raises, and never returns a value reached
  through an attribute whose name starts with "_".

Input: byte 0 picks the pins' values, the rest is up to four pin names, one
per line.
"""

import copy

from fuzz.harness import fuzz, target_imports, text

with target_imports(__name__, "backend.data.dynamic_fields", "backend.util.mock"):
    from backend.data.dynamic_fields import (
        assert_safe_pin_name,
        is_tool_pin,
        merge_execution_input,
        parse_dynamic_field,
        parse_execution_output,
    )
    from backend.util.mock import MockObject

PRIVATE = object()
VALUES = (1, "s", [1, 2], {"a": 1}, None, 2.5)
MAX_PINS = 4


class Output:
    """A block output with public and private attributes."""

    def __init__(self) -> None:
        self.pub = 1
        self.items = [1, 2]
        self._private = PRIVATE
        self.__mangled = PRIVATE


def test_one_input(data: bytes) -> None:
    if not data:
        return
    names = text(data[1:]).split("\n")[:MAX_PINS]
    # Copies, as merge_execution_input fills containers in place.
    pins = {
        name: copy.deepcopy(VALUES[(data[0] + i) % len(VALUES)])
        for i, name in enumerate(names)
    }
    single = next(iter(pins.items())) if len(pins) == 1 else None
    try:
        merged = merge_execution_input(dict(pins))
    except ValueError as error:
        if single and _saves(single[0]):
            raise AssertionError(f"Saved {single!r}, then refused it") from error
    else:
        _check_public(merged)
        if single:
            _check_reads_back(*single, merged)
    output = {"a": [1, {"b": Output()}], "p": Output(), "items": [Output()]}
    for name in names:
        for pin in ("v", name.split("_")[0] or "v"):
            found = parse_execution_output(
                (pin, output), name, sink_node_id="node", sink_pin_name="pin"
            )
            if found is PRIVATE:
                raise AssertionError(f"Read a private attribute with {name!r}")


def _saves(name: str) -> bool:
    try:
        assert_safe_pin_name(name)
    except ValueError:
        return False
    return True


def _check_public(merged: dict[str, object]) -> None:
    pending: list[object] = [merged]
    seen: set[int] = set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, MockObject):
            if private := [name for name in vars(value) if name.startswith("_")]:
                raise AssertionError(f"Set private attributes {private!r}")
            pending.extend(vars(value).values())
        elif isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)


def _check_reads_back(name: str, value: object, merged: dict[str, object]) -> None:
    """A tool pin is routed by node rather than read by path, so it's left out."""
    if is_tool_pin(name):
        return
    parsed = parse_dynamic_field(name)
    base = name if parsed is None or not parsed[1] else parsed[0]
    found = parse_execution_output(
        (base, merged[base]), name, sink_node_id="node", sink_pin_name="pin"
    )
    if found is not value:
        raise AssertionError(
            f"Merged {name!r}: {value!r} as {merged!r}, then read {found!r}"
        )


if __name__ == "__main__":
    fuzz(test_one_input)
