"""Filtering rows against a real Postgres by who last wrote them."""

import uuid

import pytest

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db
from .model import (
    OTTO,
    OWNER,
    WRITTEN_BY,
    CollectionError,
    Condition,
    FieldSpec,
    FieldType,
    RowQuery,
    expert_writer,
    workflow_writer,
)

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-ledger-sync")
FEMKE = expert_writer("expert-femke")


@pytest.fixture
async def invoices(server: SpinTestServer) -> tuple[str, str]:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"filters-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    created = await db.create_collection(
        user.id,
        "Invoices",
        [FieldSpec(name="invoice", type=FieldType.TEXT)],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    for invoice, writer in [
        ("INV-1", OWNER),
        ("INV-2", OTTO),
        ("INV-3", SYNC),
        ("INV-4", FEMKE),
        ("INV-5", workflow_writer("graph-month-end")),
    ]:
        await db.write_rows(
            user.id,
            created.id,
            [{"invoice": invoice}],
            writer=writer,
            organization_id=ORG,
        )
    return user.id, created.id


@pytest.mark.parametrize(
    "op, writer, expected",
    [
        ("is", "otto", {"INV-2"}),
        ("is", "user", {"INV-1"}),
        ("is", "workflow", {"INV-3", "INV-5"}),
        ("is", "expert", {"INV-4"}),
        ("is", SYNC, {"INV-3"}),
        ("is_not", "workflow", {"INV-1", "INV-2", "INV-4"}),
    ],
)
async def test_rows_are_found_by_who_wrote_them_last(
    invoices: tuple[str, str], op: str, writer: str, expected: set[str]
) -> None:
    user_id, collection_id = invoices

    found = await db.query_rows(
        user_id,
        collection_id,
        RowQuery(conditions=[Condition(field=WRITTEN_BY, op=op, value=writer)]),
        organization_id=ORG,
    )

    assert {r.values["invoice"] for r in found.rows} == expected
    assert found.total == len(expected)


async def test_written_by_takes_only_is_and_is_not(invoices: tuple[str, str]) -> None:
    user_id, collection_id = invoices

    with pytest.raises(CollectionError, match="written by"):
        await db.query_rows(
            user_id,
            collection_id,
            RowQuery(
                conditions=[Condition(field=WRITTEN_BY, op="contains", value="ot")]
            ),
            organization_id=ORG,
        )
