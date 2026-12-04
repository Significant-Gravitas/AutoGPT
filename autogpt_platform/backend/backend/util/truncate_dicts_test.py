import pytest

from backend.util.truncate import truncate

MARKER = "… (omitted keys)"


@pytest.mark.parametrize(("count", "limit"), [(70, 319), (500, 1000), (5000, 4000)])
def test_many_entries(count, limit):
    value = {f"k{i}": 1 for i in range(count)}
    result = truncate(value, limit)
    retained = len(result) - 1

    assert len(str(result)) <= limit
    assert list(result) == [*list(value)[:retained], MARKER]
    assert result[MARKER] == count - retained
    next_larger = {**result, f"k{retained}": 1, MARKER: count - retained - 1}
    assert len(str(next_larger)) > limit


@pytest.mark.parametrize(
    "wrap", [lambda d: {"outer": {"inner": d}}, lambda d: [d, 2, 3]]
)
def test_nested_dict_uses_remaining_space(wrap):
    value = {str(i): i for i in range(100)}
    result = truncate(wrap(value), 120)
    assert len(str(result)) <= 120
    nested = result[0] if isinstance(result, list) else result["outer"]["inner"]
    assert 0 < nested[MARKER] == len(value) - len(nested) + 1


def test_omission_marker_preserves_real_key():
    value = {MARKER: 42, **{f"long field name {i}": i for i in range(80)}}
    result = truncate(value, 130)
    assert len(str(result)) <= 130
    assert result[MARKER] == 42
    *retained, marker = result
    assert marker not in value
    assert retained == list(value)[: len(retained)]
    assert result[marker] == len(value) - len(retained)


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
    assert len(str(result)) <= 100
    assert result[MARKER] == 1
    assert 0 < result["child"][MARKER] < 80


def test_limit_smaller_than_omission_marker():
    value = {f"k{i}": 1 for i in range(70)}
    assert truncate(value, 1) == {MARKER: 70}
