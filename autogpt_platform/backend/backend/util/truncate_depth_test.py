from typing import Any

import pytest

from backend.util.truncate import truncate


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
    cut = _nested(shape, 127, "… (nested too deeply)…")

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
