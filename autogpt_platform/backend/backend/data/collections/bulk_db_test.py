"""Setting one field on many rows at once, against a real Postgres."""

import uuid

import pytest
from prisma.models import User

from backend.data.user import get_or_create_user, get_user_by_id
from backend.util.test import SpinTestServer

from . import db
from .model import (
    OWNER,
    CollectionError,
    CollectionRowRecord,
    FieldSpec,
    FieldType,
    RowQuery,
    workflow_writer,
)
from .schema import SchemaChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-ledger-sync")


@pytest.fixture
async def invoices(server: SpinTestServer) -> tuple[str, str, dict[str, str]]:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"bulk-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    created = await db.create_collection(
        user.id,
        "Invoices",
        [
            FieldSpec(name="invoice", type=FieldType.TEXT),
            FieldSpec(name="status", type=FieldType.SELECT, options=["Open", "Paid"]),
            FieldSpec(name="amount", type=FieldType.NUMBER),
            FieldSpec(name="with_vat", type=FieldType.NUMBER, formula="amount * 1.21"),
        ],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    rows = [
        {"invoice": f"INV-{n}", "status": "Open", "amount": 100 * n} for n in (1, 2, 3)
    ]
    written = await db.write_rows(
        user.id, created.id, rows, writer=SYNC, organization_id=ORG
    )
    ids = {r.values["invoice"]: r.id for r in written.rows}
    return user.id, created.id, ids


async def test_setting_a_field_on_chosen_rows_leaves_the_others(
    invoices: tuple[str, str, dict[str, str]],
) -> None:
    user_id, collection_id, ids = invoices

    changed = await db.edit_rows(
        user_id,
        collection_id,
        [ids["INV-1"], ids["INV-3"]],
        "status",
        "Paid",
        organization_id=ORG,
    )

    page = await db.query_rows(user_id, collection_id, RowQuery(), organization_id=ORG)
    status = {r.values["invoice"]: r.values["status"] for r in page.rows}
    assert changed == 2
    assert status == {"INV-1": "Paid", "INV-2": "Open", "INV-3": "Paid"}


async def test_a_time_set_on_chosen_rows_is_read_in_the_owners_zone(
    invoices: tuple[str, str, dict[str, str]],
) -> None:
    user_id, collection_id, ids = invoices
    await db.change_schema(
        user_id,
        collection_id,
        SchemaChange(add_fields=[FieldSpec(name="due", type=FieldType.DATE)]),
        writer=OWNER,
        organization_id=ORG,
    )
    await User.prisma().update(
        where={"id": user_id}, data={"timezone": "America/New_York"}
    )
    get_user_by_id.cache_delete(user_id)

    await db.edit_rows(
        user_id,
        collection_id,
        [ids["INV-1"]],
        "due",
        "2026-11-17T21:00",
        organization_id=ORG,
    )

    page = await db.query_rows(user_id, collection_id, RowQuery(), organization_id=ORG)
    due = {r.values["invoice"]: r.values.get("due") for r in page.rows}
    assert due["INV-1"] == "2026-11-18T02:00:00Z"


async def test_a_bulk_set_is_the_owners_edit_and_settles_a_held_value(
    invoices: tuple[str, str, dict[str, str]],
) -> None:
    user_id, collection_id, ids = invoices
    row = await _row(user_id, collection_id, ids["INV-2"])
    await db.edit_row(
        user_id,
        collection_id,
        row.id,
        {"amount": 250},
        based_on=row.revision,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        collection_id,
        [{"invoice": "INV-2", "amount": 260}],
        writer=SYNC,
        match_on_key=True,
        organization_id=ORG,
    )
    assert (await _row(user_id, collection_id, row.id)).pending == {"amount": 260}

    await db.edit_rows(
        user_id, collection_id, [row.id], "amount", 300, organization_id=ORG
    )

    settled = await _row(user_id, collection_id, row.id)
    assert settled.values["amount"] == 300
    assert settled.pending == {}
    assert settled.written_by == "user"


@pytest.mark.parametrize("field", ["with_vat", "invoice"])
async def test_a_formula_or_the_key_is_not_set_in_bulk(
    invoices: tuple[str, str, dict[str, str]], field: str
) -> None:
    user_id, collection_id, ids = invoices

    with pytest.raises(CollectionError, match="many rows"):
        await db.edit_rows(
            user_id, collection_id, list(ids.values()), field, "X", organization_id=ORG
        )


async def _row(user_id: str, collection_id: str, row_id: str) -> CollectionRowRecord:
    found = await db.get_row(user_id, collection_id, row_id=row_id, organization_id=ORG)
    assert found is not None
    return found
