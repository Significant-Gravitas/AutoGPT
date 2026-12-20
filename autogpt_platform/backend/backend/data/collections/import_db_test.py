"""Getting rows in against a real Postgres: a CSV file into a new collection or
an existing one, and a shown table kept as a collection."""

import threading
import uuid
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import pytest
from prisma.models import Collection, CollectionRowChange

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db, importing
from .import_model import ImportColumnChoice, ImportSettings
from .model import (
    KEY_TYPES,
    OTTO,
    OWNER,
    CollectionError,
    FieldSpec,
    FieldType,
    RowQuery,
)
from .schema import FieldRename, SchemaChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

INVOICES = b"""invoice,supplier,amount,status,paid,phone
INV-1,Oko Studio,"$1,200",Booked,yes,+31 20 555 0134
INV-2,Lumen Forklift Lease,$340,Open,no,(040) 555-0199
INV-3,Oko Studio,$90,Booked,,+31 20 555 0134
INV-4,Nordkai Customs,$15,Open,no,040 555 0177
"""


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"import-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    return user.id


async def test_the_preview_guesses_each_column_and_names_the_key_candidates(
    user_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran_on: list[threading.Thread] = []
    for name in ("guess", "_could_be_key"):
        monkeypatch.setattr(importing, name, _noting(getattr(importing, name), ran_on))
    preview = await importing.preview(user_id, INVOICES, None, organization_id=ORG)
    assert ran_on and threading.current_thread() not in ran_on

    assert [(c.name, c.type) for c in preview.columns] == [
        ("invoice", FieldType.TEXT),
        ("supplier", FieldType.TEXT),
        ("amount", FieldType.NUMBER),
        ("status", FieldType.SELECT),
        ("paid", FieldType.CHECKBOX),
        ("phone", FieldType.TEXT),
    ]
    assert preview.total == 4
    assert preview.rows[0]["amount"] == "$1,200"
    assert preview.key_candidates == ["invoice", "amount"]
    assert set(preview.key_types) == KEY_TYPES
    cased = await importing.preview(
        user_id,
        b"sku,name,mail\nab-1,Oko,Ann@Oko.io\nAB-1,Lumen,ann@oko.io\n",
        None,
        organization_id=ORG,
    )
    assert cased.key_candidates == ["sku", "name"]
    ran_on.clear()
    await importing.import_csv(
        user_id, INVOICES, ImportSettings(name="Invoices"), organization_id=ORG
    )
    assert ran_on and threading.current_thread() not in ran_on


async def test_a_file_becomes_a_new_collection_with_the_chosen_types_and_key(
    user_id: str,
) -> None:
    result = await importing.import_csv(
        user_id,
        INVOICES,
        ImportSettings(
            name="Invoices",
            columns=[
                ImportColumnChoice(name="supplier", type=FieldType.SELECT),
                ImportColumnChoice(name="phone", type=FieldType.PHONE),
            ],
            key="invoice",
        ),
        organization_id=ORG,
    )

    assert (result.added, result.skipped, result.stopped) == (4, 0, None)
    info = result.collection
    assert info.key_field == "invoice"
    types = {f.name: f.type for f in info.fields}
    assert all(f.named_from_outside for f in info.fields)
    assert types["supplier"] is FieldType.SELECT
    assert types["amount"] is FieldType.NUMBER
    assert types["phone"] is FieldType.PHONE
    rows = await db.query_rows(
        user_id, info.id, RowQuery(limit=10), organization_id=ORG
    )
    by_key = {r.values["invoice"]: r.values for r in rows.rows}
    assert by_key["INV-1"]["amount"] == 1200
    assert by_key["INV-1"]["paid"] is True
    assert "paid" not in by_key["INV-3"]
    assert by_key["INV-2"]["phone"] == "(040) 555-0199"


@pytest.mark.parametrize(
    "file, key, message",
    [
        (INVOICES, "supplier", "empty or repeated"),
        (b"id,name\n1.0,Oko\n1,Lumen\n", "id", "empty or repeated"),
        (b"due,name\n2026-11-30,Oko\n2026-11-30,Lumen\n", "due", "can't be the key"),
    ],
    ids=["same text", "same number", "a date"],
)
async def test_a_key_with_a_repeated_value_is_refused_before_anything_is_made(
    user_id: str, file: bytes, key: str, message: str
) -> None:
    with pytest.raises(CollectionError, match=message):
        await importing.import_csv(
            user_id, file, ImportSettings(name="Invoices", key=key), organization_id=ORG
        )

    assert await db.get_collection(user_id, "Invoices", organization_id=ORG) is None


async def test_an_import_updates_matching_rows_adds_the_rest_and_clears_nothing(
    user_id: str,
) -> None:
    created = await db.create_collection(
        user_id,
        "Invoices",
        [
            FieldSpec(name="invoice", type=FieldType.TEXT),
            FieldSpec(name="amount", type=FieldType.NUMBER),
            FieldSpec(name="note", type=FieldType.TEXT),
        ],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        created.id,
        [
            {"invoice": "INV-1", "amount": 1, "note": "checked"},
            {"invoice": "INV-2", "amount": 2},
        ],
        writer=OTTO,
        organization_id=ORG,
    )
    rows = await db.query_rows(
        user_id, created.id, RowQuery(limit=10), organization_id=ORG
    )
    second = next(r for r in rows.rows if r.values["invoice"] == "INV-2")
    await db.edit_row(
        user_id,
        created.id,
        second.id,
        {"amount": 222},
        based_on=second.revision,
        organization_id=ORG,
    )
    # The blank line before the keyless row still counts toward its number.
    file = b"invoice,amount,note,city\nINV-1,10,,Leiden\nINV-2,20,,\nINV-9,90,new,Delft\n\n,5,no key,\n"

    preview = await importing.preview(user_id, file, created.id, organization_id=ORG)
    assert preview.key_field == "invoice"
    assert [c.field for c in preview.columns] == ["invoice", "amount", "note", None]
    await Collection.prisma().update(where={"id": created.id}, data={"activeRules": 1})

    result = await importing.import_csv(
        user_id,
        file,
        ImportSettings(collection_id=created.id),
        organization_id=ORG,
    )

    assert (result.added, result.updated, result.held) == (1, 2, 1)
    flagged = {"collectionId": created.id, "writer": "import", "ruleCheck": True}
    assert await CollectionRowChange.prisma().count(where=flagged) == 0
    outside = {f.name for f in result.collection.fields if f.named_from_outside}
    assert outside == {"city"}
    assert result.skipped == 1
    assert result.skipped_rows[0].line == 6
    assert "invoice" in result.skipped_rows[0].reason
    rows = await db.query_rows(
        user_id, created.id, RowQuery(limit=10), organization_id=ORG
    )
    by_key = {r.values["invoice"]: r for r in rows.rows}
    assert by_key["INV-1"].values == {
        "invoice": "INV-1",
        "amount": 10,
        "note": "checked",
        "city": "Leiden",
    }
    assert by_key["INV-2"].values["amount"] == 222
    assert by_key["INV-2"].pending == {"amount": 20}
    held = by_key["INV-2"].pending_from["amount"]
    assert (held.writer, held.writer_name) == ("import", "Your import")
    assert by_key["INV-9"].values["city"] == "Delft"
    history = await db.collection_history(
        user_id, created.id, writer="import", organization_id=ORG
    )
    assert {c.row_title for c in history.changes} == {"INV-1", "INV-2", "INV-9"}
    assert ("import", "Your import") in {(w.writer, w.label) for w in history.writers}


async def test_two_columns_that_fill_one_field_are_refused(user_id: str) -> None:
    created = await db.create_collection(
        user_id,
        "Invoices",
        [FieldSpec(name="invoice", type=FieldType.TEXT)],
        writer=OWNER,
        organization_id=ORG,
    )
    await db.change_schema(
        user_id,
        created.id,
        SchemaChange(rename_fields=[FieldRename(field="invoice", to="invoice_no")]),
        writer=OWNER,
        organization_id=ORG,
    )

    with pytest.raises(CollectionError, match="both fill invoice_no"):
        await importing.import_csv(
            user_id,
            b"invoice,invoice_no\nA,B\n",
            ImportSettings(collection_id=created.id),
            organization_id=ORG,
        )

    assert (
        await db.query_rows(
            user_id, created.id, RowQuery(limit=10), organization_id=ORG
        )
    ).rows == []


async def test_a_full_collection_stops_the_import_and_keeps_the_batches_before_it(
    user_id: str,
) -> None:
    file = b"name\n" + b"".join(f"row {i}\n".encode() for i in range(5))
    with (
        patch.object(importing, "IMPORT_BATCH", 2),
        patch("backend.data.collections.limits.MAX_ROWS", 3),
    ):
        result = await importing.import_csv(
            user_id, file, ImportSettings(name="Names"), organization_id=ORG
        )

    assert result.added == 2
    assert result.stopped is not None and "holds the most rows" in result.stopped
    rows = await db.query_rows(
        user_id, result.collection.id, RowQuery(limit=10), organization_id=ORG
    )
    assert len(rows.rows) == 2


async def test_a_row_naming_a_missing_row_is_skipped_and_every_other_row_lands(
    user_id: str,
) -> None:
    await db.create_collection(
        user_id,
        "Companies",
        [FieldSpec(name="domain", type=FieldType.TEXT)],
        key_field="domain",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Companies",
        [{"domain": "oko.studio"}, {"domain": "lumen.io"}],
        writer=OTTO,
        organization_id=ORG,
    )
    deals = await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=FieldType.TEXT),
            FieldSpec(name="company", type=FieldType.LINK, target="Companies"),
        ],
        writer=OWNER,
        organization_id=ORG,
    )
    # Batches of 3: the bad reference is mid-batch, and two rows follow in the next.
    file = (
        b"deal,company\nPilot,oko.studio\nRenewal,acme.example\nAudit,lumen.io\n"
        b"Training,oko.studio\nSupport,lumen.io\n"
    )
    with patch.object(importing, "IMPORT_BATCH", 3):
        result = await importing.import_csv(
            user_id, file, ImportSettings(collection_id=deals.id), organization_id=ORG
        )

    assert (result.added, result.skipped, result.stopped) == (4, 1, None)
    assert result.skipped_rows[0].line == 3
    assert "acme.example" in result.skipped_rows[0].reason
    rows = await db.query_rows(
        user_id, deals.id, RowQuery(limit=10), organization_id=ORG
    )
    assert {r.values["deal"] for r in rows.rows} == {
        "Pilot",
        "Audit",
        "Training",
        "Support",
    }


async def test_a_table_otto_showed_is_kept_with_its_types_guessed(
    user_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran_on: list[threading.Thread] = []
    monkeypatch.setattr(importing, "guess", _noting(importing.guess, ran_on))
    result = await importing.keep_table(
        user_id,
        "Suppliers",
        ["Supplier", "Spend", "Site"],
        [
            ["Oko Studio", "$1,200", "https://oko.example"],
            ["Lumen", "$340", "https://lumen.example"],
        ],
        organization_id=ORG,
    )

    types = {f.name: f.type for f in result.collection.fields}
    assert all(f.named_from_outside for f in result.collection.fields)
    assert types == {
        "Supplier": FieldType.TEXT,
        "Spend": FieldType.NUMBER,
        "Site": FieldType.URL,
    }
    assert result.added == 2
    assert ran_on and threading.current_thread() not in ran_on


def _noting(real: Callable[..., Any], threads: list[threading.Thread]):
    """*real*, noting the thread each call runs on."""

    def call(*args: Any) -> Any:
        threads.append(threading.current_thread())
        return real(*args)

    return call
