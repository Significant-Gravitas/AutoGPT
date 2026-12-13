"""The history query binds an organization reader's arguments by name."""

import re

from backend.data.credit_history.queries import history_query
from backend.data.spend_view import SpendView

# A view whose every argument differs from the others, so each place in the
# query shows which one it was given.
VIEW = SpendView(
    user_id="reader",
    organization_id="org",
    kind="teams",
    every_charge=True,
    details_everywhere=False,
    team_ids=["spend-team"],
    detail_team_ids=["detail-team"],
)


def _given(query: str, arguments: list[object], pattern: str) -> list[object]:
    """The argument each place matching *pattern* is bound to, after the
    seven every wallet's query takes (`$1` to `$7`)."""
    places = re.findall(pattern, query)
    assert places, f"no place matches {pattern!r}"
    return [arguments[int(place) - 8] for place in places]


def test_each_reader_argument_is_bound_where_its_name_stands():
    query, arguments = history_query(VIEW)

    # Which rows the reader sees: every charge, or their own and their teams'.
    assert _given(query, arguments, r"AND \(\$(\d+)::boolean") == [True]
    assert _given(query, arguments, r'"initiatedByUserId" = \$(\d+)::text') == [
        "reader",
        "reader",
    ]
    assert _given(query, arguments, r'"teamId" = ANY\(\$(\d+)::text\[\]\)\)\)\)') == [
        ["spend-team"]
    ]
    # Which of them in detail: everywhere, their own, or their detail teams'.
    assert _given(query, arguments, r"OR \$(\d+)::boolean") == [False]
    assert _given(
        query, arguments, r'"teamId" = ANY\(\$(\d+)::text\[\]\), FALSE\) AS detailed'
    ) == [["detail-team"]]
    # Each argument has its place, and no name is left unbound.
    assert sorted({int(n) for n in re.findall(r"\$(\d+)", query)}) == list(range(1, 13))
    assert not re.search(r"(?<!:):[a-z_]+", query)


def test_a_personal_wallet_has_no_reader_arguments():
    query, arguments = history_query(None)

    assert arguments == []
    assert sorted({int(n) for n in re.findall(r"\$(\d+)", query)}) == list(range(1, 8))
    assert not re.search(r"(?<!:):[a-z_]+", query)
