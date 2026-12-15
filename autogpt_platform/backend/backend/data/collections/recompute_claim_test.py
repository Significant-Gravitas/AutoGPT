"""When a schema change recomputes a collection's formulas, and that one
recompute runs at a time, against a real Postgres and Redis."""

import uuid

import pytest
from prisma.models import Collection

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import computed, db
from .model import OWNER, CollectionError, FieldSpec, FieldType, workflow_writer
from .schema import FormulaChange, SchemaChange, TypeChange

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-sync")


@pytest.fixture
async def deals(server: SpinTestServer) -> tuple[str, str]:
    """A user and their Deals collection, with one formula and two rows."""
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"recompute-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Lena",
        }
    )
    made = await db.create_collection(
        user.id,
        "Deals",
        [
            FieldSpec(name="deal", type=FieldType.TEXT),
            FieldSpec(name="amount", type=FieldType.NUMBER),
            FieldSpec(name="weighted", type=FieldType.NUMBER, formula="amount * 2"),
        ],
        key_field="deal",
        writer=OWNER,
    )
    await db.write_rows(
        user.id,
        "Deals",
        [{"deal": "Annual", "amount": 40}, {"deal": "Pilot", "amount": 5}],
        writer=SYNC,
    )
    return user.id, made.id


@pytest.fixture
def passes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The collections a recompute was started for."""
    started: list[str] = []
    recompute = computed.recompute

    async def counted(user_id: str, collection_id: str) -> None:
        started.append(collection_id)
        await recompute(user_id, collection_id)

    monkeypatch.setattr(computed, "recompute", counted)
    return started


@pytest.mark.parametrize(
    "change, recomputed",
    [
        (
            SchemaChange(
                change_types=[TypeChange(field="amount", type=FieldType.NUMBER)]
            ),
            False,
        ),
        (
            SchemaChange(
                change_formulas=[FormulaChange(field="weighted", formula="amount * 2")]
            ),
            False,
        ),
        (
            SchemaChange(
                change_formulas=[FormulaChange(field="weighted", formula="amount * 3")]
            ),
            True,
        ),
    ],
    ids=["same type", "same formula", "new formula"],
)
async def test_only_a_change_that_moves_a_formula_recomputes(
    deals: tuple[str, str], passes: list[str], change: SchemaChange, recomputed: bool
):
    user_id, collection_id = deals

    await db.change_schema(user_id, collection_id, change, writer=OWNER)

    assert passes == ([collection_id] if recomputed else [])


async def test_a_formula_change_is_refused_while_the_collection_recomputes(
    deals: tuple[str, str], passes: list[str]
):
    user_id, collection_id = deals
    collection = await Collection.prisma().find_unique_or_raise(
        where={"id": collection_id}
    )
    change = SchemaChange(
        change_formulas=[FormulaChange(field="weighted", formula="amount * 3")]
    )
    await computed.claim_recompute(collection)
    try:
        with pytest.raises(CollectionError, match="still working out its formulas"):
            await db.change_schema(user_id, collection_id, change, writer=OWNER)
        assert passes == []
        row = await db.get_row(user_id, collection_id, key="Annual")
        assert row is not None and row.values["weighted"] == 80
    finally:
        await computed.release_recompute(collection_id)

    await db.change_schema(user_id, collection_id, change, writer=OWNER)

    row = await db.get_row(user_id, collection_id, key="Annual")
    assert row is not None and row.values["weighted"] == 120


async def test_a_refused_formula_leaves_the_collection_free_to_change(
    deals: tuple[str, str],
):
    user_id, collection_id = deals
    with pytest.raises(CollectionError):
        await db.change_schema(
            user_id,
            collection_id,
            SchemaChange(
                change_formulas=[FormulaChange(field="weighted", formula="nope * 2")]
            ),
            writer=OWNER,
        )

    await db.change_schema(
        user_id,
        collection_id,
        SchemaChange(
            change_formulas=[FormulaChange(field="weighted", formula="amount * 3")]
        ),
        writer=OWNER,
    )

    row = await db.get_row(user_id, collection_id, key="Pilot")
    assert row is not None and row.values["weighted"] == 15
