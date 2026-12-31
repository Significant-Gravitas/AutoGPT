import base64
import json
from datetime import datetime, timedelta, timezone

import pytest

from backend.data.credit_history.charge_filter import ChargeFilter
from backend.data.credit_history.cursor import (
    ORGANIZATION_CURSOR,
    PERSONAL_CURSOR,
    CreditHistoryCursor,
    as_utc,
    cursor_scope,
    cursor_version,
    decode_cursor,
    encode_cursor,
)


def test_cursor_preserves_snapshot_and_tie_breaker():
    position = CreditHistoryCursor(
        snapshot_at=datetime(2026, 9, 5, 12, 0, tzinfo=timezone.utc),
        transaction_time=datetime(2026, 9, 4, 9, 0, 0, 123000, tzinfo=timezone.utc),
        group_id="execution:run-2",
        scope=cursor_scope("user", None, "USAGE"),
    )
    assert decode_cursor(encode_cursor(position), position.scope) == position


@pytest.mark.parametrize(
    "user_id,org_id,kind",
    [("other", None, None), ("user", "org", None), ("user", None, "USAGE")],
)
def test_cursor_is_bound_to_wallet_and_filter(user_id, org_id, kind):
    time = datetime(2026, 9, 5, tzinfo=timezone.utc)
    position = CreditHistoryCursor(
        snapshot_at=time,
        transaction_time=time,
        group_id="transaction:key",
        scope=cursor_scope("user", None, None),
    )
    with pytest.raises(ValueError, match="Invalid credit history cursor"):
        decode_cursor(encode_cursor(position), cursor_scope(user_id, org_id, kind))


def test_a_cursor_is_bound_to_the_charges_its_list_was_narrowed_to():
    day = datetime(2026, 9, 5, tzinfo=timezone.utc)
    filters = [
        ChargeFilter(),
        ChargeFilter(team_id="a"),
        ChargeFilter(person_id="a"),
        ChargeFilter(in_no_team=True),
        ChargeFilter(since=day),
        ChargeFilter(team_id="a", since=day),
        ChargeFilter(team_id="a", person_id="a"),
    ]
    scopes = {cursor_scope("user", "org", None, charges.key) for charges in filters}
    assert len(scopes) == len(filters)
    # One made before there were filters still reads the whole list on.
    assert cursor_scope("user", "org", None) in scopes
    # The same moment, told in another way.
    paris = day.astimezone(timezone(timedelta(hours=2)))
    assert ChargeFilter(since=paris).key == ChargeFilter(since=day).key


@pytest.mark.parametrize(
    "made, read",
    [(PERSONAL_CURSOR, ORGANIZATION_CURSOR), (ORGANIZATION_CURSOR, PERSONAL_CURSOR)],
)
def test_a_cursor_keyed_another_way_is_refused(made, read):
    """An organization's pages are keyed by hashes of their groups' ids, a
    personal wallet's by the ids, so a cursor made for one way of keying them
    would skip or repeat charges read the other way."""
    time = datetime(2026, 9, 5, tzinfo=timezone.utc)
    position = CreditHistoryCursor(
        version=made,
        snapshot_at=time,
        transaction_time=time,
        group_id="execution:run",
        scope="scope",
    )
    assert decode_cursor(encode_cursor(position), "scope", made) == position
    with pytest.raises(ValueError, match="Invalid credit history cursor"):
        decode_cursor(encode_cursor(position), "scope", read)


def test_each_wallet_has_its_cursor_version():
    assert cursor_version(None) == PERSONAL_CURSOR
    assert cursor_version("org") == ORGANIZATION_CURSOR != PERSONAL_CURSOR


@pytest.mark.parametrize("cursor", ["", "!!!", "a" * 5000, "e30", "bm90LWpzb24"])
def test_malformed_cursor(cursor):
    with pytest.raises(ValueError, match="Invalid credit history cursor"):
        decode_cursor(cursor, "scope")


@pytest.mark.parametrize(
    "overrides",
    [
        {"version": 2},
        {"snapshot_at": "2026-09-01T00:00:00"},
        {"transaction_time": "2026-09-10T00:00:00Z"},
        {"group_id": ""},
        {"extra": "unexpected"},
    ],
)
def test_cursor_rejects_invalid_fields(overrides):
    fields = {
        "version": 1,
        "snapshot_at": "2026-09-05T00:00:00Z",
        "transaction_time": "2026-09-04T00:00:00Z",
        "group_id": "execution:run",
        "scope": "scope",
        **overrides,
    }
    encoded = base64.urlsafe_b64encode(json.dumps(fields).encode()).decode()
    with pytest.raises(ValueError, match="Invalid credit history cursor"):
        decode_cursor(encoded, "scope")


def test_timezone_conversion_preserves_instant():
    paris = datetime(2026, 9, 5, 12, 0, tzinfo=timezone(timedelta(hours=2)))
    assert as_utc(paris) == datetime(2026, 9, 5, 10, 0, tzinfo=timezone.utc)
