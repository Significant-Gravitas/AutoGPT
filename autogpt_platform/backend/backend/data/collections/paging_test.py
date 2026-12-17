"""What a cursor has to hold before a page is read from it."""

import pytest

from . import paging
from .model import CollectionError
from .query import Params

CREATED = "2026-11-21 09:00:00.123"


@pytest.mark.parametrize(
    "value, cast",
    [
        (None, None),
        ("Oko Studio", "text"),
        ("40", "numeric"),
        ("-0.5", "numeric"),
        ("10000000000000000000000000", "numeric"),
        (None, "numeric"),
        ("true", "boolean"),
        ("false", "boolean"),
    ],
)
def test_a_cursor_this_list_gave_is_read(value: str | None, cast: str | None):
    assert _after(value, cast)


@pytest.mark.parametrize(
    "value, cast, created",
    [
        (None, None, "yesterday"),
        ("forty", "numeric", CREATED),
        ("NaN", "numeric", CREATED),
        ("1e1000000", "numeric", CREATED),
        ("٤٠", "numeric", CREATED),
        ("４０", "numeric", CREATED),
        ("maybe", "boolean", CREATED),
    ],
)
def test_a_cursor_with_a_value_of_another_type_is_refused_by_name(
    value: str | None, cast: str | None, created: str
):
    with pytest.raises(CollectionError, match="isn't one this list gave"):
        _after(value, cast, created)


def _after(value: str | None, cast: str | None, created: str = CREATED) -> str:
    mark = paging.Mark(order=None, value=value, created=created, id="row-1")
    return paging.after(
        mark, ("r.\"data\" ->> 'n'", cast) if cast else None, False, Params("u", "c")
    )
