import re
from typing import Any

import pytest

from backend.executor.input_depth import MAX_STORED_JSON_DEPTH
from backend.util.truncate import _MAX_DEPTH, DEPTH_MARKER, LIST_MAX, truncate


def _nested(shape: str, depth: int, leaf: Any) -> Any:
    for level in reversed(range(depth)):
        if shape == "list" or (shape == "alternating" and level % 2):
            leaf = [leaf]
        else:
            leaf = {"key": leaf}
    return leaf


@pytest.mark.parametrize("shape", ["list", "dict", "alternating"])
@pytest.mark.parametrize("depth", [128, 500, 5000])
def test_truncate_deep_containers(shape: str, depth: int):
    value = _nested(shape, depth, 1)
    boundary = _nested(shape, 127, 1)
    cut = _nested(shape, 127, DEPTH_MARKER)

    assert truncate(boundary, 100_000) == boundary
    assert truncate(value, 100_000) == cut
    for limit in (8, 100):
        assert truncate(value, limit) == truncate(cut, limit)

    node = value
    for level in range(depth):
        if shape == "list" or (shape == "alternating" and level % 2):
            assert isinstance(node, list) and len(node) == 1
            node = node[0]
        else:
            assert isinstance(node, dict) and node.keys() == {"key"}
            node = node["key"]
    assert node == 1


class _Unvisited(list):
    """A list that fails the test when anything iterates over it."""

    def __iter__(self):
        raise AssertionError("truncate walked an item it always omits")


@pytest.mark.parametrize("deep", [False, True])
def test_truncate_skips_the_middle_of_a_long_list(deep: bool):
    # Truncation keeps at most the first and last LIST_MAX // 2 items of a list,
    # so the depth check and the cut copy leave the rest alone.
    head = LIST_MAX // 2
    first = _nested("list", 500, 1) if deep else 1
    value = [first, *[1] * (head - 1), _Unvisited([1]), *[1] * (LIST_MAX - head)]

    result = truncate(value, 1_000)

    markers = [item for item in result if isinstance(item, str)]
    assert len(markers) == 1
    omitted = re.fullmatch(r"… \(omitted (\d+) items\)…", markers[0])
    assert omitted
    assert len(result) - 1 + int(omitted.group(1)) == len(value)


def test_truncate_depth_matches_the_executor():
    assert _MAX_DEPTH == MAX_STORED_JSON_DEPTH


@pytest.mark.parametrize("shape", ["list", "dict", "alternating"])
def test_truncate_cuts_a_deep_item_after_shallow_siblings(shape: str):
    value = [[1], {"a": 2}, _nested(shape, 500, 1)]

    # The outer list is level 1, so the deep item keeps 126 levels of its own.
    assert truncate(value, 100_000) == [
        [1],
        {"a": 2},
        _nested(shape, 126, DEPTH_MARKER),
    ]
