"""The history query binds every argument by name, and holds only the filters
the read asks for: the rows the reader's view covers, and a type, a page
position or a time ceiling only when given."""

import re
from datetime import datetime, timezone

from backend.data.credit_history.queries import history_query
from backend.data.spend_view import SpendView

# Views whose every argument differs from the others, so each place in the
# query shows which one it was given: a team admin's, who sees their own
# charges and their teams', and an admin's, who sees every charge.
TEAMS = SpendView(
    user_id="reader",
    organization_id="org",
    kind="teams",
    details_everywhere=False,
    team_ids=["spend-team"],
    detail_team_ids=["detail-team"],
)
EVERY = TEAMS.model_copy(
    update={"kind": "org", "every_charge": True, "details_everywhere": True}
)
SNAPSHOT = datetime(2026, 9, 5, tzinfo=timezone.utc)
AFTER = datetime(2026, 9, 4, tzinfo=timezone.utc)
BEFORE = datetime(2026, 9, 3, tzinfo=timezone.utc)

# The reader's rows: their own charges and their teams'.
THEIR_CHARGES = (
    r"AND type::text = 'USAGE'\s+AND \(\"initiatedByUserId\" = \$(\d+)::text "
    r"OR \"teamId\" = ANY\(\$(\d+)::text\[\]\)\)"
)


def _read(view: SpendView | None, **params) -> tuple[str, list[object]]:
    return history_query(view, owner="org", snapshot=SNAPSHOT, limit=101, **params)


def _given(query: str, arguments: list[object], pattern: str) -> list[object]:
    """The argument each place matching *pattern* is bound to."""
    places = [int(n) for found in re.finditer(pattern, query) for n in found.groups()]
    assert places, f"no place matches {pattern!r}"
    return [arguments[place - 1] for place in places]


def _places(query: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\$(\d+)", query)})


def _bound_exactly(query: str, arguments: list[object]) -> None:
    """Each argument has its place, and no name is left unbound."""
    assert _places(query) == list(range(1, 1 + len(arguments)))
    assert not re.search(r"(?<!:):[a-z_]+", query)


def test_each_reader_argument_is_bound_where_its_name_stands():
    query, arguments = _read(TEAMS)

    assert _given(query, arguments, r'"orgId" = \$(\d+)::text') == ["org"]
    assert _given(query, arguments, r'"createdAt" <= \(\$(\d+)::timestamptz') == [
        SNAPSHOT
    ]
    assert _given(query, arguments, r"LIMIT \$(\d+)::int") == [101]
    # Which rows the reader sees: their own charges and their teams'.
    assert _given(query, arguments, THEIR_CHARGES) == ["reader", ["spend-team"]]
    # Which of them in detail: everywhere, their own, or their detail teams'.
    assert _given(query, arguments, r"OR \$(\d+)::boolean") == [False]
    assert _given(query, arguments, r'OR "initiatedByUserId" = \$(\d+)::text') == [
        "reader"
    ]
    assert _given(
        query, arguments, r'"teamId" = ANY\(\$(\d+)::text\[\]\), FALSE\) AS detailed'
    ) == [["detail-team"]]
    _bound_exactly(query, arguments)
    assert len(arguments) == 7


def test_a_reader_of_every_charge_has_no_row_filter():
    query, arguments = _read(EVERY)

    assert not re.search(THEIR_CHARGES, query)
    # Their teams' charges are no filter of theirs: only the detail arguments.
    assert ["spend-team"] not in arguments
    _bound_exactly(query, arguments)


def test_no_row_filter_asks_whether_every_charge_is_read():
    """A filter that also asks "or every charge?" can't be answered from the
    ledger's indexes on the reader's columns by a plan made for any reader, so
    it would read the organization's whole ledger."""
    for view in (TEAMS, EVERY):
        query, _ = _read(view)
        assert not re.search(r"\(\$\d+::boolean\s+OR \(type::text = 'USAGE'", query)


def test_a_filter_is_in_the_query_only_when_the_read_asks_for_it():
    """A filter switched off by an argument ("is it null, or ...?") has a plan
    made for any read guess that it keeps next to no rows, and join them with
    nested loops that take the time of every pair."""
    plain, _ = _read(TEAMS)
    assert "IS NULL OR" not in plain
    assert "transaction_time <" not in plain
    assert not re.search(r"type::text = \$\d+", plain)

    query, arguments = _read(
        TEAMS, transaction_type="USAGE", after=(AFTER, "5f3a"), before=BEFORE
    )

    assert "IS NULL OR" not in query
    assert _given(query, arguments, r"type::text = \$(\d+)::text") == ["USAGE"]
    assert _given(
        query,
        arguments,
        r"\(transaction_time, page_key\)\s+< \(\(\$(\d+)::timestamptz "
        r"AT TIME ZONE 'UTC'\), \$(\d+)::text\)",
    ) == [AFTER, "5f3a"]
    assert _given(query, arguments, r"transaction_time < \(\$(\d+)::timestamptz") == [
        BEFORE
    ]
    _bound_exactly(query, arguments)


def test_a_personal_wallet_binds_its_owner_snapshot_and_page_size_only():
    query, arguments = _read(None)

    assert arguments == ["org", SNAPSHOT, 101]
    assert '"CreditTransaction"' in query
    _bound_exactly(query, arguments)
