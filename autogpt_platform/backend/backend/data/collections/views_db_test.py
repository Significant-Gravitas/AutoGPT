"""Relative dates, grouping, and the owner's field renames and type changes,
against a real Postgres."""

import json
import uuid
from contextlib import nullcontext
from datetime import UTC, date, datetime, tzinfo
from unittest.mock import patch

import pytest
from prisma.models import CollectionRow, User

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db, query
from .model import (
    OTTO,
    OWNER,
    Aggregate,
    CollectionError,
    Condition,
    FieldSpec,
    FieldType,
    RowQuery,
    StaleRowError,
    workflow_writer,
)
from .schema import FieldRename, FormulaChange, SchemaChange, TypeChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

NUDGE = workflow_writer("graph-nudge")
# Mid-month and mid-week, so no window crosses a boundary.
TODAY = date(2026, 11, 18)


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"views-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Lena",
        }
    )
    return user.id


async def _follow_ups(user_id: str) -> None:
    await db.create_collection(
        user_id,
        "Follow-ups",
        [
            FieldSpec(name="what", type=FieldType.TEXT),
            FieldSpec(
                name="client",
                type=FieldType.SELECT,
                options=["Brightline", "Oko Studio"],
            ),
            FieldSpec(name="due", type=FieldType.DATE),
            FieldSpec(name="hours", type=FieldType.NUMBER),
        ],
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Follow-ups",
        [
            {
                "what": "Revised quote",
                "client": "Brightline",
                "due": "2026-11-18",
                "hours": 2,
            },
            {
                "what": "Kickoff call",
                "client": "Oko Studio",
                "due": "2026-11-20T09:00:00Z",
                "hours": 1,
            },
            {
                "what": "Invoice chase",
                "client": "Brightline",
                "due": "2026-11-11",
                "hours": 0.5,
            },
            {
                "what": "Year plan",
                "client": "Oko Studio",
                "due": "2026-12-02",
                "hours": 3,
            },
            {"what": "Old note", "due": "2026-10-30", "hours": 1},
        ],
        writer=NUDGE,
        organization_id=ORG,
    )


@pytest.mark.parametrize(
    "op, value, expected",
    [
        ("today", None, ["Revised quote"]),
        ("before_today", None, ["Invoice chase", "Old note"]),
        ("next_days", 7, ["Kickoff call", "Revised quote"]),
        ("last_days", 7, ["Invoice chase", "Revised quote"]),
        ("this_month", None, ["Invoice chase", "Kickoff call", "Revised quote"]),
    ],
)
async def test_relative_dates_read_from_the_readers_day(
    user_id: str, op: str, value: int | None, expected: list[str]
):
    await _follow_ups(user_id)

    page = await db.query_rows(
        user_id,
        "Follow-ups",
        RowQuery(conditions=[Condition(field="due", op=op, value=value)], today=TODAY),
        organization_id=ORG,
    )

    assert sorted(r.values["what"] for r in page.rows) == expected


async def test_a_relative_date_filter_without_a_day_uses_the_owners_day(
    user_id: str,
):
    await User.prisma().update(
        where={"id": user_id}, data={"timezone": "America/New_York"}
    )
    await db.write_rows(
        user_id,
        "Calls",
        [
            {"what": "Owed call", "due": "2026-11-17", "hours": 2},
            {"what": "Owed email", "due": "2026-11-17", "hours": 3},
            {"what": "Next call", "due": "2026-11-18", "hours": 7},
        ],
        writer=NUDGE,
        organization_id=ORG,
    )
    today = [Condition(field="due", op="today")]

    with (
        patch.object(db, "datetime", _NewYorkEvening),
        patch.object(query, "datetime", _NewYorkEvening),
    ):
        page = await db.query_rows(
            user_id, "Calls", RowQuery(conditions=today), organization_id=ORG
        )
        (hours,) = await db.aggregate_rows(
            user_id,
            "Calls",
            [Aggregate(op="sum", field="hours")],
            today,
            organization_id=ORG,
        )
        groups = await db.group_rows(
            user_id,
            "Calls",
            "due",
            Aggregate(op="count"),
            bucket="day",
            conditions=today,
            organization_id=ORG,
        )

    assert sorted(r.values["what"] for r in page.rows) == ["Owed call", "Owed email"]
    assert page.total == 2
    assert hours == 5
    assert [g.label for g in groups] == ["2026-11-17"]


class _NewYorkEvening(datetime):
    """02:00Z on 18 November: still the 17th in New York."""

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:
        moment = datetime(2026, 11, 18, 2, 0, tzinfo=UTC)
        return moment.astimezone(tz) if tz else moment.replace(tzinfo=None)


async def test_a_relative_date_on_a_text_field_is_refused(user_id: str):
    await _follow_ups(user_id)

    with pytest.raises(CollectionError, match="date fields"):
        await db.query_rows(
            user_id,
            "Follow-ups",
            RowQuery(conditions=[Condition(field="what", op="today")]),
            organization_id=ORG,
        )


@pytest.mark.parametrize("days", ["inf", "1e309", "soon"])
async def test_a_day_count_that_is_not_a_number_of_days_is_refused(
    user_id: str, days: str
):
    await _follow_ups(user_id)

    with pytest.raises(CollectionError, match="takes a number of days"):
        await db.query_rows(
            user_id,
            "Follow-ups",
            RowQuery(conditions=[Condition(field="due", op="last_days", value=days)]),
            organization_id=ORG,
        )


async def test_rows_group_by_a_select_in_option_order_and_by_week_of_a_date(
    user_id: str,
):
    await _follow_ups(user_id)

    by_client = await db.group_rows(
        user_id,
        "Follow-ups",
        "client",
        Aggregate(op="sum", field="hours"),
        organization_id=ORG,
    )
    by_week = await db.group_rows(
        user_id,
        "Follow-ups",
        "due",
        Aggregate(op="count"),
        bucket="week",
        organization_id=ORG,
    )
    this_month = await db.group_rows(
        user_id,
        "Follow-ups",
        "due",
        Aggregate(op="count"),
        bucket="month",
        conditions=[Condition(field="due", op="this_month")],
        today=TODAY,
        organization_id=ORG,
    )

    assert [(g.label, g.value) for g in by_client] == [
        ("Brightline", 2.5),
        ("Oko Studio", 4.0),
        (None, 1.0),
    ]
    assert [(g.label, g.value) for g in by_week] == [
        ("2026-10-26", 1.0),
        ("2026-11-09", 1.0),
        ("2026-11-16", 2.0),
        ("2026-11-30", 1.0),
    ]
    assert [(g.label, g.value) for g in this_month] == [("2026-11", 3.0)]


async def test_a_date_chart_groups_the_newest_days_when_there_are_more_than_fit(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(db, "MAX_GROUPS", 3)
    days = [{"day": f"2026-11-{d}"} for d in (10, 11, 12, 13)]
    await db.write_rows(
        user_id, "Daily", [*days, {"note": "no day"}], writer=NUDGE, organization_id=ORG
    )

    groups = await db.group_rows(
        user_id,
        "Daily",
        "day",
        Aggregate(op="count"),
        bucket="day",
        organization_id=ORG,
    )

    # The rows with no day stay last, as the chart's "No value".
    assert [g.label for g in groups] == ["2026-11-12", "2026-11-13", None]


async def test_a_renamed_field_keeps_its_rows_and_its_old_name_writes_to_it(
    user_id: str,
):
    await _follow_ups(user_id)
    found = await db.get_collection(user_id, "Follow-ups", organization_id=ORG)
    assert found is not None
    row = (
        await db.query_rows(
            user_id, found.id, RowQuery(search="Kickoff"), organization_id=ORG
        )
    ).rows[0]
    await db.edit_row(
        user_id,
        found.id,
        row.id,
        {"hours": 1.5},
        based_on=row.revision,
        organization_id=ORG,
    )

    # A control character the stored field list drops must not split the rows from it.
    renamed = await db.change_schema(
        user_id,
        found.id,
        SchemaChange(rename_fields=[FieldRename(field="hours", to="esti\x0bmate")]),
        writer=OWNER,
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        found.id,
        {"hours": 4},
        writer=NUDGE,
        row_id=row.id,
        organization_id=ORG,
    )

    field = next(f for f in renamed.fields if f.name == "estimate")
    assert field.aliases == ["hours"]
    after = await db.get_row(user_id, found.id, row_id=row.id, organization_id=ORG)
    assert after is not None
    assert after.values["estimate"] == 1.5 and "hours" not in after.values
    assert after.manual_fields == ["estimate"]
    assert after.pending == {"estimate": 4}


async def test_a_choice_on_a_row_read_before_a_rename_is_refused_as_stale(
    user_id: str,
):
    await _follow_ups(user_id)
    found = await db.get_collection(user_id, "Follow-ups", organization_id=ORG)
    assert found is not None
    row = (
        await db.query_rows(
            user_id, found.id, RowQuery(search="Kickoff"), organization_id=ORG
        )
    ).rows[0]
    await db.edit_row(
        user_id,
        found.id,
        row.id,
        {"hours": 1.5},
        based_on=row.revision,
        organization_id=ORG,
    )
    held = await db.update_row(
        user_id,
        found.id,
        {"hours": 4},
        writer=NUDGE,
        row_id=row.id,
        organization_id=ORG,
    )

    await db.change_schema(
        user_id,
        found.id,
        SchemaChange(rename_fields=[FieldRename(field="hours", to="estimate")]),
        writer=OWNER,
        organization_id=ORG,
    )

    with pytest.raises(StaleRowError):
        await db.accept_pending_values(
            user_id,
            found.id,
            row.id,
            ["hours"],
            based_on=held.revision,
            organization_id=ORG,
        )


async def test_a_type_change_converts_every_value(user_id: str):
    await db.write_rows(
        user_id,
        "Weekly KPIs",
        [
            {"week": "2026-11-09", "orders": "4812"},
            {"week": "2026-11-16", "orders": "4790"},
        ],
        writer=NUDGE,
        organization_id=ORG,
    )

    converted = await db.change_schema(
        user_id,
        "Weekly KPIs",
        SchemaChange(change_types=[TypeChange(field="orders", type=FieldType.NUMBER)]),
        writer=OWNER,
        organization_id=ORG,
    )

    assert {f.name: f.type for f in converted.fields}["orders"] is FieldType.NUMBER
    page = await db.query_rows(user_id, "Weekly KPIs", RowQuery(), organization_id=ORG)
    assert sorted(r.values["orders"] for r in page.rows) == [4790, 4812]
    with pytest.raises(CollectionError, match="'lots' is not a number"):
        await db.write_rows(
            user_id,
            "Weekly KPIs",
            [{"week": "2026-11-30", "orders": "lots"}],
            writer=NUDGE,
            organization_id=ORG,
        )


async def test_retyping_the_key_field_rekeys_its_rows(user_id: str):
    await _stock(user_id, ["0104"])

    await db.change_schema(
        user_id,
        "Stock",
        SchemaChange(change_types=[TypeChange(field="sku", type=FieldType.NUMBER)]),
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Stock",
        [{"sku": "104", "on_hand": 5}],
        writer=NUDGE,
        match_on_key=True,
        organization_id=ORG,
    )

    page = await db.query_rows(user_id, "Stock", RowQuery(), organization_id=ORG)
    assert [(r.key, r.values) for r in page.rows] == [
        ("104", {"sku": 104, "on_hand": 5})
    ]


async def test_retyping_the_key_field_is_refused_when_two_keys_become_one(
    user_id: str,
):
    await _stock(user_id, ["7", "07"])

    with pytest.raises(CollectionError, match="sku cannot be the key"):
        await db.change_schema(
            user_id,
            "Stock",
            SchemaChange(change_types=[TypeChange(field="sku", type=FieldType.NUMBER)]),
            writer=OWNER,
            organization_id=ORG,
        )


@pytest.mark.parametrize(
    "made_by,renamed_by,outside",
    [(OWNER, OWNER, False), (OWNER, OTTO, True), (NUDGE, OWNER, True)],
    ids=["the owner's own", "Otto's rename", "the owner's rename of a workflow's"],
)
async def test_a_rename_names_the_field_by_who_gave_any_of_its_names(
    user_id: str, made_by: str, renamed_by: str, outside: bool
):
    await db.create_collection(
        user_id,
        "Leads",
        [FieldSpec(name="hours", type=FieldType.NUMBER)],
        writer=made_by,
        organization_id=ORG,
    )

    renamed = await db.change_schema(
        user_id,
        "Leads",
        SchemaChange(rename_fields=[FieldRename(field="hours", to="estimate")]),
        writer=renamed_by,
        organization_id=ORG,
    )

    (field,) = renamed.fields
    assert (field.name, field.aliases) == ("estimate", ["hours"])
    assert field.named_from_outside is outside


@pytest.mark.parametrize(
    "writer,outside", [(OWNER, False), (OTTO, True)], ids=["the owner's", "Otto's"]
)
async def test_a_formula_names_its_field_by_who_wrote_it(
    user_id: str, writer: str, outside: bool
):
    hours = FieldSpec(name="hours", type=FieldType.NUMBER)
    double = FieldSpec(name="double", type=FieldType.NUMBER, formula="hours * 2")
    await db.create_collection(
        user_id, "Leads", [hours, double], writer=OWNER, organization_id=ORG
    )
    triple = FormulaChange(field="double", formula="hours * 3")

    changed = await db.change_schema(
        user_id,
        "Leads",
        SchemaChange(change_formulas=[triple]),
        writer=writer,
        organization_id=ORG,
    )

    assert [f.named_from_outside for f in changed.fields] == [False, outside]


# Each value converts to its type, so only the key rule can refuse the change.
@pytest.mark.parametrize(
    "to, value",
    [
        (FieldType.DATE, "2026-11-22"),
        (FieldType.CHECKBOX, "true"),
        (FieldType.SELECT, "Open"),
    ],
    ids=["date", "checkbox", "select"],
)
async def test_a_key_retyped_into_a_type_that_cant_be_a_key_is_refused(
    user_id: str, to: FieldType, value: str
):
    await db.create_collection(
        user_id,
        "Readings",
        [FieldSpec(name="code", type=FieldType.TEXT)],
        key_field="code",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id, "Readings", [{"code": value}], writer=NUDGE, organization_id=ORG
    )

    with pytest.raises(CollectionError, match="which can't be the key"):
        await db.change_schema(
            user_id,
            "Readings",
            SchemaChange(change_types=[TypeChange(field="code", type=to)]),
            writer=OWNER,
            organization_id=ORG,
        )

    kept = await db.get_collection(user_id, "Readings", organization_id=ORG)
    assert kept is not None
    assert (kept.key_field, kept.fields[0].type) == ("code", FieldType.TEXT)


async def _stock(user_id: str, skus: list[str]) -> None:
    await db.create_collection(
        user_id,
        "Stock",
        [
            FieldSpec(name="sku", type=FieldType.TEXT),
            FieldSpec(name="on_hand", type=FieldType.NUMBER),
        ],
        key_field="sku",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Stock",
        [{"sku": sku, "on_hand": 3} for sku in skus],
        writer=NUDGE,
        organization_id=ORG,
    )


async def test_a_type_change_that_would_lose_a_value_is_refused(user_id: str):
    await db.write_rows(
        user_id,
        "Notes",
        [{"what": "42"}, {"what": "carrier strike"}],
        writer=NUDGE,
        organization_id=ORG,
    )

    with pytest.raises(CollectionError, match="1 values in 'what' are not number"):
        await db.change_schema(
            user_id,
            "Notes",
            SchemaChange(
                change_types=[TypeChange(field="what", type=FieldType.NUMBER)]
            ),
            writer=OWNER,
            organization_id=ORG,
        )

    page = await db.query_rows(user_id, "Notes", RowQuery(), organization_id=ORG)
    assert sorted(r.values["what"] for r in page.rows) == ["42", "carrier strike"]


async def test_a_type_change_converts_a_value_held_over_a_hand_edit(user_id: str):
    row_id = await _held_eta(user_id, "5")

    await db.change_schema(
        user_id,
        "Deliveries",
        SchemaChange(change_types=[TypeChange(field="eta", type=FieldType.NUMBER)]),
        writer=OWNER,
        organization_id=ORG,
    )

    row = await db.get_row(user_id, "Deliveries", row_id=row_id, organization_id=ORG)
    assert row is not None
    assert (row.values["eta"], row.pending) == (2, {"eta": 5})


async def test_a_type_change_is_refused_while_a_held_value_would_not_fit(
    user_id: str,
):
    await _held_eta(user_id, "later")

    with pytest.raises(CollectionError, match="'later' among them"):
        await db.change_schema(
            user_id,
            "Deliveries",
            SchemaChange(change_types=[TypeChange(field="eta", type=FieldType.NUMBER)]),
            writer=OWNER,
            organization_id=ORG,
        )


async def test_a_select_becomes_a_multi_select_with_every_option_it_had(
    user_id: str,
):
    await db.create_collection(
        user_id,
        "Tasks",
        [
            FieldSpec(
                name="state", type=FieldType.SELECT, options=["Todo", "Done", "Later"]
            )
        ],
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id, "Tasks", [{"state": "Done"}], writer=NUDGE, organization_id=ORG
    )

    changed = await db.change_schema(
        user_id,
        "Tasks",
        SchemaChange(
            change_types=[TypeChange(field="state", type=FieldType.MULTI_SELECT)]
        ),
        writer=OWNER,
        organization_id=ORG,
    )

    (field,) = changed.fields
    assert field.options == ["Todo", "Done", "Later"]
    (row,) = (
        await db.query_rows(user_id, "Tasks", RowQuery(), organization_id=ORG)
    ).rows
    assert row.values == {"state": ["Done"]}


async def test_after_a_retype_an_unchanged_automated_value_is_not_held_again(
    user_id: str,
):
    first = await db.write_rows(
        user_id,
        "Deliveries",
        [{"what": "Pallets", "eta": "3"}, {"what": "Crates", "eta": "n/a"}],
        writer=NUDGE,
        organization_id=ORG,
    )
    pallets, crates = first.rows
    for row, mine in ((pallets, "2"), (crates, "5")):
        await db.edit_row(
            user_id,
            first.collection.id,
            row.id,
            {"eta": mine},
            based_on=row.revision,
            organization_id=ORG,
        )

    # "n/a" is only the workflow's last value now: it can't stop the change.
    await db.change_schema(
        user_id,
        "Deliveries",
        SchemaChange(change_types=[TypeChange(field="eta", type=FieldType.NUMBER)]),
        writer=OWNER,
        organization_id=ORG,
    )
    again = await db.update_row(
        user_id,
        "Deliveries",
        {"eta": "3"},
        writer=NUDGE,
        row_id=pallets.id,
        organization_id=ORG,
    )

    assert (again.values["eta"], again.pending) == (2, {})
    stored = await CollectionRow.prisma().find_unique(where={"id": crates.id})
    assert stored is not None
    assert stored.data["eta"] == 5 and "eta" not in stored.sourceData


@pytest.mark.parametrize("to", [FieldType.SELECT, FieldType.MULTI_SELECT])
async def test_after_a_retype_to_a_choice_an_unchanged_automated_value_is_not_held(
    user_id: str, to: FieldType
):
    first = await db.write_rows(
        user_id,
        "Tasks",
        [{"state": "Todo"}, {"state": "todo"}],
        writer=NUDGE,
        organization_id=ORG,
    )
    row = first.rows[1]
    await db.edit_row(
        user_id,
        first.collection.id,
        row.id,
        {"state": "Doing"},
        based_on=row.revision,
        organization_id=ORG,
    )

    # "todo" settles on the option "Todo" that the first row taught the field.
    await db.change_schema(
        user_id,
        "Tasks",
        SchemaChange(change_types=[TypeChange(field="state", type=to)]),
        writer=OWNER,
        organization_id=ORG,
    )
    again = await db.update_row(
        user_id,
        "Tasks",
        {"state": "todo"},
        writer=NUDGE,
        row_id=row.id,
        organization_id=ORG,
    )

    assert again.pending == {}


@pytest.mark.parametrize(
    "change,extra",
    [
        (SchemaChange(rename_fields=[FieldRename(field="f0", to="longer_name")]), {}),
        (SchemaChange(change_types=[TypeChange(field="f0", type=FieldType.TEXT)]), {}),
        # Over 8 KB only in Postgres, which writes 1e-20 out in full: this one applies.
        (SchemaChange(rename_fields=[FieldRename(field="f0", to="g0")]), {"n": 1e-20}),
    ],
    ids=["rename", "retype", "a same-length rename beside a small number"],
)
async def test_a_schema_change_is_refused_only_if_it_takes_a_row_past_8_kb(
    user_id: str, change: SchemaChange, extra: dict[str, float]
):
    # Filled to 8,192 bytes as the write path measures them, the most a row may hold.
    values = {"f0": True} | extra | {f"p{i}": "x" * 2_000 for i in range(4)}
    values["p4"] = "x" * (8_192 - len(json.dumps(values | {"p4": ""})))
    await db.write_rows(user_id, "Full", [values], writer=NUDGE, organization_id=ORG)

    refusal = pytest.raises(CollectionError, match="at most 8 KB")
    with nullcontext() if extra else refusal:
        await db.change_schema(
            user_id, "Full", change, writer=OWNER, organization_id=ORG
        )

    name = "g0" if extra else "f0"
    found = await db.get_collection(user_id, "Full", organization_id=ORG)
    assert found is not None
    assert [(f.name, f.type) for f in found.fields][0] == (name, FieldType.CHECKBOX)
    (row,) = (
        await db.query_rows(user_id, "Full", RowQuery(), organization_id=ORG)
    ).rows
    assert row.values == {(name if k == "f0" else k): v for k, v in values.items()}


async def test_an_edit_read_before_a_retype_is_refused_as_stale(user_id: str):
    first = await db.write_rows(
        user_id,
        "Weekly KPIs",
        [{"week": "2026-11-09", "orders": "4812"}],
        writer=NUDGE,
        organization_id=ORG,
    )
    row = first.rows[0]

    await db.change_schema(
        user_id,
        "Weekly KPIs",
        SchemaChange(change_types=[TypeChange(field="orders", type=FieldType.NUMBER)]),
        writer=OWNER,
        organization_id=ORG,
    )

    with pytest.raises(StaleRowError):
        await db.edit_row(
            user_id,
            first.collection.id,
            row.id,
            {"orders": 4900},
            based_on=row.revision,
            organization_id=ORG,
        )


async def _held_eta(user_id: str, held: str) -> str:
    # The owner set eta to "2"; the workflow's *held* waits behind their edit.
    first = await db.write_rows(
        user_id,
        "Deliveries",
        [{"what": "Pallets", "eta": "3"}],
        writer=NUDGE,
        organization_id=ORG,
    )
    row = first.rows[0]
    await db.edit_row(
        user_id,
        first.collection.id,
        row.id,
        {"eta": "2"},
        based_on=row.revision,
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        first.collection.id,
        {"eta": held},
        writer=NUDGE,
        row_id=row.id,
        organization_id=ORG,
    )
    return row.id
