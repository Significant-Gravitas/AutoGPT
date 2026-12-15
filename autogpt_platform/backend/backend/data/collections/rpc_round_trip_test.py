"""What the collection store returns over the DatabaseManager survives the trip
as models, not as plain dicts."""

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from backend.util.service import _build_return_adapter, resolve_type_hints

from . import db
from .model import (
    CollectionField,
    CollectionInfo,
    CollectionRowRecord,
    FieldChange,
    FieldType,
    GroupValue,
    HeldFrom,
    LinkRef,
    RelatedRows,
    RowChange,
    RowDetail,
    RowNote,
    RowPage,
    WriteResult,
)

WHEN = datetime(2026, 11, 22, 9, tzinfo=UTC)
INFO = CollectionInfo(
    id="col-1",
    name="Invoices",
    fields=[
        CollectionField(name="invoice_no", type=FieldType.TEXT),
        CollectionField(name="status", type=FieldType.SELECT, options=["Booked"]),
    ],
    key_field="invoice_no",
    revision=3,
    row_count=12,
    updated_at=WHEN,
)
ROW = CollectionRowRecord(
    id="row-1",
    key="INV-7",
    values={"invoice_no": "INV-7", "amount": 340, "status": "Booked"},
    pending={"amount": 3500},
    pending_from={
        "amount": HeldFrom(
            writer="workflow:graph-1", at=WHEN, writer_name="Invoice intake"
        )
    },
    manual_fields=["amount", "invoice_no"],
    typed_fields=["invoice_no"],
    written_by="workflow:graph-1",
    revision=4,
    created_at=WHEN,
    updated_at=WHEN,
    links={"supplier": [LinkRef(id="row-9", title="Nordkai Customs")]},
    hops={"supplier.country": "DE"},
)
NOTE = RowNote(
    id="note-1",
    row_id="row-1",
    author="otto",
    body="Asked for a credit note.",
    created_at=WHEN,
)
CHANGE = RowChange(
    id="change-1",
    at=WHEN,
    row_id="row-1",
    row_title="INV-7",
    writer="user",
    kind="changed",
    changes={"amount": FieldChange(old=3400, new=340)},
)


@pytest.mark.parametrize(
    "func, returns, value",
    [
        (db.get_collection, CollectionInfo | None, INFO),
        (db.create_collection, CollectionInfo, INFO),
        (db.change_schema, CollectionInfo, INFO),
        (db.list_collections, list[CollectionInfo], [INFO]),
        (db.update_row, CollectionRowRecord, ROW),
        (db.get_row, CollectionRowRecord | None, ROW),
        (db.edit_row, CollectionRowRecord, ROW),
        (db.add_row, CollectionRowRecord, ROW),
        (db.query_rows, RowPage, RowPage(rows=[ROW], total=1, waiting=1)),
        (
            db.group_rows,
            list[GroupValue],
            [GroupValue(label="Booked", value=9.0), GroupValue(label=None, value=None)],
        ),
        (
            db.row_detail,
            RowDetail | None,
            RowDetail(
                row=ROW,
                related=[
                    RelatedRows(
                        collection_id="col-2",
                        collection_name="Invoice lines",
                        field="invoice",
                        count=3,
                    )
                ],
                notes=[NOTE],
                history=[
                    CHANGE,
                    CHANGE.model_copy(update={"row_id": None, "kind": "deleted"}),
                ],
            ),
        ),
        (db.add_note, RowNote, NOTE),
        (db.collection_activity, list[RowChange], [CHANGE]),
        (
            db.write_rows,
            WriteResult,
            WriteResult(collection=INFO, rows=[ROW], updated=1, held={"amount": 1}),
        ),
    ],
)
def test_collection_models_survive_the_rpc_round_trip(
    func: Any, returns: Any, value: Any
) -> None:
    # What the client builds its adapter from, so a lost annotation can't pass.
    annotation = resolve_type_hints(func).get("return")
    assert annotation == returns
    adapter = _build_return_adapter(func, annotation, func.__name__)
    payload = json.loads(json.dumps(adapter.dump_python(value, mode="json")))

    assert adapter.validate_python(payload) == value
