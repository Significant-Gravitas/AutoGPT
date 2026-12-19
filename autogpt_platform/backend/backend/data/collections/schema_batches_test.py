"""A field's type change over more rows than one batch, against a real Postgres."""

import uuid

import pytest
from prisma.models import CollectionRow
from pydantic import ValidationError

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db, schema
from .model import OWNER, CollectionError, FieldType, RowQuery, workflow_writer
from .schema import MAX_TYPE_CHANGES, SchemaChange, TypeChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

NUDGE = workflow_writer("graph-nudge")


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"batches-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Lena",
        }
    )
    return user.id


async def _weeks(user_id: str, orders: list[str]) -> None:
    await db.write_rows(
        user_id,
        "Weekly KPIs",
        [{"week": f"2026-W{n:02d}", "orders": value} for n, value in enumerate(orders)],
        writer=NUDGE,
        organization_id=ORG,
    )


async def test_a_type_change_converts_every_row_across_batches(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(schema, "RETYPE_BATCH", 2)
    await _weeks(user_id, ["4812", "4790", "4633", "4701", "4555"])
    before = {
        row.id: row.revision
        for row in await CollectionRow.prisma().find_many(where={"userId": user_id})
    }

    converted = await db.change_schema(
        user_id,
        "Weekly KPIs",
        SchemaChange(change_types=[TypeChange(field="orders", type=FieldType.NUMBER)]),
        writer=OWNER,
        organization_id=ORG,
    )

    assert {f.name: f.type for f in converted.fields}["orders"] is FieldType.NUMBER
    page = await db.query_rows(user_id, "Weekly KPIs", RowQuery(), organization_id=ORG)
    assert sorted(r.values["orders"] for r in page.rows) == [
        4555,
        4633,
        4701,
        4790,
        4812,
    ]
    rows = await CollectionRow.prisma().find_many(where={"userId": user_id})
    assert all(row.revision == before[row.id] + 1 for row in rows)
    assert all(
        isinstance(row.sourceData, dict) and isinstance(row.sourceData["orders"], int)
        for row in rows
    )


async def test_a_type_change_one_row_refuses_leaves_every_batch_as_it_was(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(schema, "RETYPE_BATCH", 2)
    await _weeks(user_id, ["4812", "4790", "4633", "4701", "lots"])

    with pytest.raises(CollectionError, match="1 values in 'orders' are not number"):
        await db.change_schema(
            user_id,
            "Weekly KPIs",
            SchemaChange(
                change_types=[TypeChange(field="orders", type=FieldType.NUMBER)]
            ),
            writer=OWNER,
            organization_id=ORG,
        )

    page = await db.query_rows(user_id, "Weekly KPIs", RowQuery(), organization_id=ORG)
    assert sorted(r.values["orders"] for r in page.rows) == [
        "4633",
        "4701",
        "4790",
        "4812",
        "lots",
    ]


def test_one_change_carries_a_bounded_number_of_type_changes():
    changes = [
        TypeChange(field=f"f{n}", type=FieldType.TEXT)
        for n in range(MAX_TYPE_CHANGES + 1)
    ]
    assert SchemaChange(change_types=changes[:MAX_TYPE_CHANGES]).change_types
    with pytest.raises(ValidationError):
        SchemaChange(change_types=changes)
