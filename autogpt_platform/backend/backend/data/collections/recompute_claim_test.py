"""When a schema change recomputes a collection's formulas, and that one
recompute runs at a time, against a real Postgres and Redis."""

import logging
import uuid
from contextlib import nullcontext
from typing import Any

import pytest
from prisma.errors import RawQueryError
from prisma.models import Collection

from backend.data.db_errors import sqlstate_of
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import computed, db
from .model import OWNER, CollectionError, FieldSpec, FieldType, workflow_writer
from .schema import FieldRename, FormulaChange, SchemaChange, TypeChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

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
        organization_id=ORG,
    )
    await db.write_rows(
        user.id,
        "Deals",
        [{"deal": "Annual", "amount": 40}, {"deal": "Pilot", "amount": 5}],
        writer=SYNC,
        organization_id=ORG,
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


NEW_FORMULA = SchemaChange(
    change_formulas=[FormulaChange(field="weighted", formula="amount * 3")]
)
AMOUNT_AGAIN = SchemaChange(
    remove_fields=["amount"],
    add_fields=[FieldSpec(name="amount", type=FieldType.NUMBER)],
)
DEADLOCK, TIMED_OUT = "40P01", "57014"


@pytest.mark.parametrize(
    "change, faults, tries, failed, weighted",
    [
        (
            SchemaChange(
                change_types=[TypeChange(field="amount", type=FieldType.NUMBER)]
            ),
            [],
            1,
            None,
            80,
        ),
        (
            SchemaChange(
                change_formulas=[FormulaChange(field="weighted", formula="amount * 2")]
            ),
            [],
            1,
            None,
            80,
        ),
        (AMOUNT_AGAIN, [], 1, None, None),
        (NEW_FORMULA, [], 1, None, 120),
        (NEW_FORMULA, [DEADLOCK], 2, None, 120),
        (NEW_FORMULA, [DEADLOCK] * db.SCHEMA_CHANGE_TRIES, 3, DEADLOCK, 80),
        (NEW_FORMULA, [TIMED_OUT], 1, TIMED_OUT, 80),
    ],
    ids=[
        "same type",
        "same formula",
        "a field the formula reads removed and added again",
        "new formula",
        "new formula, deadlocked once after its claim",
        "new formula, deadlocked on every try",
        "new formula, stopped by another error",
    ],
)
async def test_only_a_change_that_moves_a_formula_recomputes(
    deals: tuple[str, str],
    passes: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    change: SchemaChange,
    faults: list[str],
    tries: int,
    failed: str | None,
    weighted: int | None,
):
    """*faults* fails the change's tries in turn, after each has claimed and applied."""
    user_id, collection_id = deals
    apply = db.apply_schema_change
    applied = 0

    async def failing(*args: Any, **kwargs: Any) -> Collection:
        nonlocal applied
        updated = await apply(*args, **kwargs)
        applied += 1
        if applied <= len(faults):
            raise RawQueryError(_failed(faults[applied - 1]))
        return updated

    monkeypatch.setattr(db, "apply_schema_change", failing)

    with pytest.raises(RawQueryError) if failed else nullcontext() as stopped:
        await db.change_schema(
            user_id, collection_id, change, writer=OWNER, organization_id=ORG
        )

    assert (sqlstate_of(stopped.value) if stopped else None) == failed
    # Recomputed is any value but 80, what the rows hold before the change.
    assert passes == ([collection_id] if weighted != 80 else [])
    assert applied == tries
    row = await db.get_row(user_id, collection_id, key="Annual", organization_id=ORG)
    assert row is not None and row.values.get("weighted") == weighted
    collection = await Collection.prisma().find_unique_or_raise(
        where={"id": collection_id}
    )
    # Free to change again, whatever happened: the claim went back.
    await computed.claim_recompute(collection)
    await computed.release_recompute(collection_id)
    gave_up = [
        r.__dict__.get("tries")
        for r in caplog.records
        if r.name == db.__name__ and r.levelno == logging.ERROR
    ]
    assert gave_up == ([db.SCHEMA_CHANGE_TRIES] if failed == DEADLOCK else [])


def _failed(sqlstate: str) -> dict[str, Any]:
    """What the engine sends for a raw query Postgres stopped with *sqlstate*."""
    return {
        "user_facing_error": {
            "error_code": "P2010",
            "message": f"Raw query failed. Code: `{sqlstate}`.",
            "meta": {"code": sqlstate, "message": sqlstate},
        }
    }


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
            await db.change_schema(
                user_id, collection_id, change, writer=OWNER, organization_id=ORG
            )
        assert passes == []
        row = await db.get_row(
            user_id, collection_id, key="Annual", organization_id=ORG
        )
        assert row is not None and row.values["weighted"] == 80
    finally:
        await computed.release_recompute(collection_id)

    await db.change_schema(
        user_id, collection_id, change, writer=OWNER, organization_id=ORG
    )

    row = await db.get_row(user_id, collection_id, key="Annual", organization_id=ORG)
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
            organization_id=ORG,
        )

    await db.change_schema(
        user_id,
        collection_id,
        SchemaChange(
            change_formulas=[FormulaChange(field="weighted", formula="amount * 3")]
        ),
        writer=OWNER,
        organization_id=ORG,
    )

    row = await db.get_row(user_id, collection_id, key="Pilot", organization_id=ORG)
    assert row is not None and row.values["weighted"] == 15


async def test_a_field_removed_by_an_earlier_name_and_added_back_recomputes(
    deals: tuple[str, str],
):
    user_id, collection_id = deals
    renamed = SchemaChange(
        rename_fields=[FieldRename(field="amount", to="value")],
        change_formulas=[FormulaChange(field="weighted", formula="value * 2")],
    )
    await db.change_schema(
        user_id, collection_id, renamed, writer=OWNER, organization_id=ORG
    )
    again = SchemaChange(
        remove_fields=["amount"],
        add_fields=[FieldSpec(name="value", type=FieldType.NUMBER)],
    )

    await db.change_schema(
        user_id, collection_id, again, writer=OWNER, organization_id=ORG
    )

    row = await db.get_row(user_id, collection_id, key="Annual", organization_id=ORG)
    assert row is not None and row.values.get("weighted") is None
