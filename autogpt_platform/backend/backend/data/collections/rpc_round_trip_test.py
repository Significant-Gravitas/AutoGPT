"""What the collection store returns over the DatabaseManager survives the trip
as models, not as plain dicts."""

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from backend.util.service import _build_return_adapter, resolve_type_hints

from . import db, rule_dispatch, rule_store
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
    RuleRan,
    WriteResult,
)
from .rule_model import CollectionRuleInfo, RuleStart

# The organization every collection and page here is made in.
ORG = "org-pages-test"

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
RAN = CHANGE.model_copy(
    update={
        "kind": "rule_ran",
        "changes": {},
        "ran": RuleRan(
            rule="Won",
            workflow="Send welcome pack",
            library_agent_id="la-1",
            run_id="r",
        ),
    }
)
RULE = CollectionRuleInfo(
    id="rule-1",
    collection_id="col-1",
    name="Won",
    event="field_set_to",
    field="status",
    value="Booked",
    library_agent_id="la-1",
    workflow_name="Send welcome pack",
    inputs={"invoice": "invoice_no", "country": "supplier.country"},
    enabled=True,
    paused_reason="Ran 60 times in an hour, its limit",
    hourly_cap=60,
    daily_cap=500,
    runs_last_hour=60,
    updated_at=WHEN,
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
        (db.collection_activity, list[RowChange], [CHANGE, RAN]),
        (rule_store.list_rules, list[CollectionRuleInfo], [RULE]),
        (rule_store.set_rule, CollectionRuleInfo, RULE),
        (rule_store.update_rule, CollectionRuleInfo, RULE),
        (
            rule_dispatch.claim_rule_starts,
            list[RuleStart],
            [
                RuleStart(
                    fire_id="fire-1",
                    rule_id="rule-1",
                    user_id="user-1",
                    graph_id="graph-1",
                    graph_version=3,
                    inputs={"invoice": "INV-7", "amount": 340.5, "paid": False},
                    credentials={"openai": {"id": "c1", "provider": "openai"}},
                    expert_id="expert-1",
                    organization_id="rpc-org",
                    team_id="rpc-team",
                )
            ],
        ),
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
