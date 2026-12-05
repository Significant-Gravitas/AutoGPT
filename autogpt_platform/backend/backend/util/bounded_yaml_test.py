"""YAML is parsed with the safe loader within the limits a caller sets."""

import pytest
import yaml

from backend.util import bounded_yaml
from backend.util.bounded_yaml import (
    MAX_YAML_DEPTH,
    MAX_YAML_NODES,
    YAMLLimitError,
    load_bounded_yaml,
)
from backend.util.yaml_test_helpers import MALFORMED_YAML_SCALARS


def _load(text: str, *, allow_anchors: bool = True, **limits: int):
    return load_bounded_yaml(
        text,
        subject="Test YAML",
        max_bytes=limits.get("max_bytes", 64 * 1024),
        max_expanded_bytes=limits.get("max_expanded_bytes", 64 * 1024),
        allow_anchors=allow_anchors,
    )


def test_an_ordinary_document_parses() -> None:
    assert _load("name: tidy\ntags: [a, b]\nnested: {x: 1}") == {
        "name": "tidy",
        "tags": ["a", "b"],
        "nested": {"x": 1},
    }


def test_an_empty_document_is_none() -> None:
    assert _load("") is None


def test_text_over_the_byte_limit_is_refused() -> None:
    with pytest.raises(YAMLLimitError, match="Test YAML is larger than 1 KiB"):
        _load(f"key: {'x' * 1024}", max_bytes=1024)


def test_a_value_reused_through_an_alias_counts_each_time_it_is_used() -> None:
    uses = ", ".join(["*b"] * 40)
    reused = f"base: &b [xxxxxxxx, xxxxxxxx, xxxxxxxx]\nuses: [{uses}]"

    assert len(_load(reused)["uses"]) == 40
    with pytest.raises(YAMLLimitError, match="expands to more than 1 KiB"):
        _load(reused, max_expanded_bytes=1024)


def test_anchors_parse_when_allowed_and_are_refused_otherwise() -> None:
    text = "base: &b {x: 1}\nuse: *b"

    assert _load(text) == {"base": {"x": 1}, "use": {"x": 1}}
    with pytest.raises(YAMLLimitError, match="cannot use YAML anchors"):
        _load(text, allow_anchors=False)


def test_a_document_that_refers_to_itself_is_refused() -> None:
    with pytest.raises(YAMLLimitError, match="refers to itself"):
        _load("a: &a [1, *a]")


def _nested(levels: int) -> str:
    return f"{'[' * levels}x{']' * levels}"


def test_nesting_up_to_the_depth_limit_parses() -> None:
    value = _load(_nested(MAX_YAML_DEPTH))
    for _ in range(MAX_YAML_DEPTH):
        value = value[0]
    assert value == "x"


def test_nesting_past_the_depth_limit_is_refused() -> None:
    with pytest.raises(YAMLLimitError, match="nested more than 32 levels deep"):
        _load(_nested(MAX_YAML_DEPTH + 1))


def test_nesting_built_up_through_aliases_counts_toward_the_depth_limit() -> None:
    lines = ["l0: &l0 x"]
    lines += [f"l{i}: &l{i} {'[' * 15}*l{i - 1}{']' * 15}" for i in (1, 2, 3)]

    with pytest.raises(YAMLLimitError, match="nested more than 32 levels deep"):
        _load("\n".join(lines))


def test_a_very_deeply_nested_document_is_refused() -> None:
    with pytest.raises(YAMLLimitError, match="nested more than 32 levels deep"):
        _load(_nested(5000))


@pytest.mark.parametrize("allow_anchors", [True, False])
def test_nesting_is_refused_once_it_passes_the_limit_before_the_rest_is_read(
    allow_anchors: bool,
) -> None:
    # Never closed, so reading to the end of the document would be a syntax error.
    unfinished = "[" * (MAX_YAML_DEPTH + 1) + "x"

    with pytest.raises(YAMLLimitError, match="nested more than 32 levels deep"):
        _load(unfinished, allow_anchors=allow_anchors)


# The budget the composing tests run against: the same check as the real
# 250,000, without composing a quarter of a million nodes per case.
SMALL_NODE_BUDGET = 1_000


@pytest.fixture
def small_node_budget(monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(bounded_yaml, "MAX_YAML_NODES", SMALL_NODE_BUDGET)
    return SMALL_NODE_BUDGET


def test_the_node_budget_is_250_000() -> None:
    assert MAX_YAML_NODES == 250_000


@pytest.mark.parametrize("allow_anchors", [True, False])
def test_a_document_over_the_node_budget_is_refused_while_composing(
    allow_anchors: bool, small_node_budget: int
) -> None:
    # Never closed, so only a refusal made while composing avoids a syntax error.
    unfinished = "[" + "1, " * (small_node_budget + 1)

    with pytest.raises(YAMLLimitError, match="more than 1,000 nodes"):
        _load(
            unfinished,
            allow_anchors=allow_anchors,
            max_bytes=len(unfinished) + 1,
            max_expanded_bytes=len(unfinished) * 8,
        )


@pytest.mark.parametrize("allow_anchors", [True, False])
def test_a_document_of_exactly_the_node_budget_parses(
    allow_anchors: bool, small_node_budget: int
) -> None:
    # The list itself is one node, so this is the budget exactly.
    items = ", ".join(["1"] * (small_node_budget - 1))

    assert len(_load(f"[{items}]", allow_anchors=allow_anchors)) == (
        small_node_budget - 1
    )


@pytest.mark.parametrize("allow_anchors", [True, False])
def test_a_document_within_the_node_budget_parses(allow_anchors: bool) -> None:
    items = ", ".join(["1"] * 1000)

    assert len(_load(f"[{items}]", allow_anchors=allow_anchors)) == 1000


def test_invalid_yaml_raises_a_yaml_error() -> None:
    with pytest.raises(yaml.YAMLError):
        _load("key: [unclosed")


@pytest.mark.parametrize("malformed_yaml_scalar", MALFORMED_YAML_SCALARS)
def test_malformed_yaml_scalar_raises_yaml_error(malformed_yaml_scalar: str) -> None:
    with pytest.raises(yaml.YAMLError, match="Test YAML") as exc:
        _load(malformed_yaml_scalar)
    assert exc.value.__cause__ is not None


def test_unexpected_error_in_check_expanded_document_is_not_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_args, **_kwargs) -> None:
        raise RuntimeError("internal checker bug")

    monkeypatch.setattr(bounded_yaml, "_check_expanded_document", boom)

    with pytest.raises(RuntimeError, match="internal checker bug"):
        _load("key: value")


@pytest.mark.parametrize("method_name", ["get_single_node", "construct_document"])
def test_memory_error_during_loading_propagates_unchanged(
    monkeypatch: pytest.MonkeyPatch, method_name: str
) -> None:
    def oom(self, *_args, **_kwargs):
        raise MemoryError("out of memory")

    monkeypatch.setattr(bounded_yaml._DepthLimitedLoader, method_name, oom)

    with pytest.raises(MemoryError, match="out of memory"):
        _load("key: value")
