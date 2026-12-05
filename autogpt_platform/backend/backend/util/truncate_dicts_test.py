import pytest

from backend.util.truncate import DICT_OMISSION_MARKER, truncate


def assert_maximal_prefix(result, trimmed, source, limit):
    retained = len(trimmed) - 1
    dropped = len(source) - retained
    marker = DICT_OMISSION_MARKER.format(count=dropped)
    items = list(source.items())
    assert 0 < retained < len(items) - 1
    assert list(trimmed.items()) == [*items[:retained], (marker, dropped)]
    assert len(str(result)) <= limit

    del trimmed[marker]
    next_key, next_value = items[retained]
    trimmed[next_key] = next_value
    trimmed[DICT_OMISSION_MARKER.format(count=dropped - 1)] = dropped - 1
    assert len(str(result)) > limit


@pytest.mark.parametrize(("count", "limit"), [(70, 319), (500, 1000), (5000, 4000)])
def test_many_entries(count, limit):
    value = {f"k{i}": 1 for i in range(count)}
    result = truncate(value, limit)
    assert_maximal_prefix(result, result, value, limit)


@pytest.mark.parametrize(
    "wrap", [lambda d: {"outer": {"inner": d}}, lambda d: [d, 2, 3]]
)
def test_nested_dict_uses_remaining_space(wrap):
    value = {str(i): i for i in range(100)}
    result = truncate(wrap(value), 120)
    nested = result[0] if isinstance(result, list) else result["outer"]["inner"]
    assert_maximal_prefix(result, nested, value, 120)


def test_omission_marker_preserves_real_key():
    marker = DICT_OMISSION_MARKER.format(count=80)
    value = {marker: 42, **{f"key_{i}": i for i in range(80)}}
    expected = {marker: 42, f"{marker} #1": 80}
    assert list(truncate(value, len(str(expected))).items()) == list(expected.items())


def test_keep_leading_identifying_field_before_smaller_entries():
    value = {"identifying_field": "id", **{str(i): i for i in range(80)}}
    result = truncate(value, 70)
    assert_maximal_prefix(result, result, value, 70)


@pytest.mark.parametrize(("item", "empty"), [([1], []), ({"a": 1}, {}), ("pin", "")])
def test_marker_preserves_uniform_value_type(item, empty):
    value = {str(i): item for i in range(80)}
    result = truncate(value, 100)
    dropped = len(value) - len(result) + 1
    assert dropped > 0
    assert len(str(result)) <= 100
    assert result[DICT_OMISSION_MARKER.format(count=dropped)] == empty


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"a": [1], "b": 2}, {"a": [1], "b": 2}),
        (
            {"id": 1, "items": list(range(100))},
            {
                "id": 1,
                "items": [0, 1, 2, 3, 4, "… (omitted 90 items)…", 95, 96, 97, 98, 99],
            },
        ),
        (
            {"id": 1, "text": "a" * 180},
            {"id": 1, "text": "a" * 19 + "… (omitted 143 chars)…" + "a" * 18},
        ),
    ],
)
def test_fitting_results_match_dev(value, expected):
    assert truncate(value, 80) == expected


def test_nested_dict_uses_space_freed_by_an_omitted_sibling():
    value = {"child": {str(i): i for i in range(80)}, "x" * 200: 1}
    result = truncate(value, 100)
    assert result[DICT_OMISSION_MARKER.format(count=1)] == 1
    assert_maximal_prefix(result, result["child"], value["child"], 100)


def test_limit_smaller_than_omission_marker():
    value = {f"k{i}": 1 for i in range(70)}
    assert truncate(value, 1) == {DICT_OMISSION_MARKER.format(count=70): 70}
