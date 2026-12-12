"""The model's filter answer, kept only where the collection can run it."""

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from backend.data.collections.model import (
    WRITTEN_BY,
    CollectionField,
    CollectionInfo,
    FieldType,
)

from .filter_text import _schema, checked_answer

INVOICES = CollectionInfo(
    id="c1",
    name="Invoices",
    fields=[
        CollectionField(name="invoice", type=FieldType.TEXT),
        CollectionField(name="status", type=FieldType.SELECT, options=["Open", "Paid"]),
        CollectionField(name="amount", type=FieldType.NUMBER),
        CollectionField(name="due", type=FieldType.DATE),
        CollectionField(name="receipt", type=FieldType.FILE),
    ],
    revision=1,
    updated_at=datetime(2026, 11, 30, tzinfo=UTC),
)


def _answer(conditions: list[dict[str, Any]], sort: Any = None) -> str:
    return json.dumps({"conditions": conditions, "sort": sort})


def test_a_usable_answer_comes_back_named_as_the_collection_names_it() -> None:
    answer = _answer(
        [
            {"field": "Amount", "op": "gt", "value": 1000},
            {"field": "status", "op": "is", "value": "Open"},
            {"field": WRITTEN_BY, "op": "is", "value": "otto"},
        ],
        {"field": "due", "direction": "asc"},
    )

    got = checked_answer(answer, INVOICES)

    assert [(c.field, c.op, c.value) for c in got.conditions] == [
        ("amount", "gt", 1000),
        ("status", "is", "Open"),
        (WRITTEN_BY, "is", "otto"),
    ]
    assert got.sort is not None and got.sort.field == "due"
    assert got.left_out == []


@pytest.mark.parametrize(
    "condition",
    [
        {"field": "supplier", "op": "is", "value": "Oko"},
        {"field": "invoice", "op": "gt", "value": None},
        {"field": WRITTEN_BY, "op": "is", "value": "Femke"},
        {"field": WRITTEN_BY, "op": "contains", "value": "otto"},
    ],
)
def test_a_condition_the_collection_cannot_run_is_left_out_and_named(
    condition: dict[str, Any],
) -> None:
    got = checked_answer(_answer([condition]), INVOICES)

    assert got.conditions == []
    assert len(got.left_out) == 1


def test_conditions_past_the_limit_are_left_out() -> None:
    conditions = [{"field": "amount", "op": "gt", "value": n} for n in (1, 2, 3, 4)]

    got = checked_answer(_answer(conditions), INVOICES)

    assert len(got.conditions) == 3
    assert got.left_out == ["amount gt 4"]


@pytest.mark.parametrize(
    "condition, named",
    [
        ({"field": "invoice", "op": "gt", "value": 0}, "invoice gt 0"),
        ({"field": "invoice", "op": "gt", "value": False}, "invoice gt False"),
    ],
)
def test_a_left_out_condition_keeps_a_zero_or_false_value(
    condition: dict[str, Any], named: str
) -> None:
    got = checked_answer(_answer([condition]), INVOICES)

    assert got.left_out == [named]


def test_what_the_model_could_not_express_is_named() -> None:
    answer = json.dumps(
        {
            "conditions": [{"field": "status", "op": "is", "value": "Open"}],
            "sort": None,
            "unmet": ["or Lumen Lease"],
        }
    )

    got = checked_answer(answer, INVOICES)

    assert got.left_out == ["or Lumen Lease"]


def test_an_unknown_sort_field_is_left_out() -> None:
    got = checked_answer(
        _answer([], {"field": "supplier", "direction": "asc"}), INVOICES
    )

    assert got.sort is None
    assert got.left_out == ["sort by supplier"]


def test_the_schema_offers_the_fields_a_filter_can_use() -> None:
    schema = _schema(INVOICES)

    condition = schema["properties"]["conditions"]["items"]["properties"]
    assert condition["field"]["enum"] == [
        "invoice",
        "status",
        "amount",
        "due",
        WRITTEN_BY,
    ]
    assert "last_days" in condition["op"]["enum"]
