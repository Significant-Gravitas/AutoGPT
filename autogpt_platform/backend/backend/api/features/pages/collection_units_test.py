import pytest

from backend.api.features.pages.collection_resolve import _with_unit


@pytest.mark.parametrize(
    "unit, shown",
    [
        ("$", "$1,200"),
        ("€", "€1,200"),
        ("%", "1,200%"),
        ("°", "1,200°"),
        ("kg", "1,200 kg"),
        (None, "1,200"),
    ],
)
def test_a_unit_sits_where_it_is_read(unit: str | None, shown: str) -> None:
    assert _with_unit("1,200", unit) == shown
