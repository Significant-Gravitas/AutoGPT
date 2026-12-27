import pytest

from backend.util.llm.provider_names import is_one_of


@pytest.mark.parametrize(
    "names", [frozenset({"a"}), {"a": 1}, ("a",)], ids=["set", "dict", "tuple"]
)
@pytest.mark.parametrize(
    "value, expected",
    [
        ("a", True),
        ("b", False),
        (None, False),
        (7, False),
        (["a"], False),
        ({"a": 1}, False),
    ],
)
def test_only_text_that_is_listed_counts(value, expected, names):
    assert is_one_of(value, names) is expected
