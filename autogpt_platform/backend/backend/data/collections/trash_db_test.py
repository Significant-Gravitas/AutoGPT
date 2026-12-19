"""Deleted rows against a real Postgres: kept with the rows that went with them,
their links, notes and history; restored under their own ids; counted toward
the limit while kept; deleted for good on request or after 30 days."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from prisma.models import (
    AgentGraph,
    CollectionDeletedRow,
    CollectionRow,
    CollectionRowChange,
    CollectionRowLink,
    CollectionRowNote,
    LibraryAgent,
)

from backend.data.db import query_raw_with_schema, transaction
from backend.data.user import get_or_create_user
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer

from . import db, limits, rule_dispatch, rule_store, trash
from .links_db_test import _blocked_by
from .model import OWNER, CollectionError, FieldSpec, FieldType, workflow_writer
from .rule_model import RuleSpec, RuleWorkflow
from .schema import FieldRename, SchemaChange

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-ledger-sync")
TEXT, NUMBER, LINK = FieldType.TEXT, FieldType.NUMBER, FieldType.LINK


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    return await _user()


@pytest.fixture
async def ledger(user_id: str) -> dict[str, str]:
    """Invoices; Lines that belong to an invoice; Payments that link to one."""
    invoices = await db.create_collection(
        user_id,
        "Invoices",
        [FieldSpec(name="invoice", type=TEXT), FieldSpec(name="amount", type=NUMBER)],
        key_field="invoice",
        writer=OWNER,
    )
    lines = await db.create_collection(
        user_id,
        "Lines",
        [
            FieldSpec(name="line", type=TEXT),
            FieldSpec(name="invoice", type=LINK, target=invoices.id, owns=True),
        ],
        key_field="line",
        writer=OWNER,
    )
    payments = await db.create_collection(
        user_id,
        "Payments",
        [
            FieldSpec(name="payment", type=TEXT),
            FieldSpec(name="invoices", type=LINK, target=invoices.id, many=True),
        ],
        key_field="payment",
        writer=OWNER,
    )
    await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": "INV-7", "amount": 3400}, {"invoice": "INV-8", "amount": 90}],
        writer=SYNC,
    )
    await db.write_rows(
        user_id,
        "Lines",
        [
            {"line": "Freight", "invoice": "INV-7"},
            {"line": "Customs", "invoice": "INV-7"},
        ],
        writer=SYNC,
    )
    await db.write_rows(
        user_id,
        "Payments",
        [{"payment": "P-1", "invoices": ["INV-7", "INV-8"]}],
        writer=SYNC,
    )
    return {"invoices": invoices.id, "lines": lines.id, "payments": payments.id}


async def test_a_deleted_row_comes_back_with_its_children_links_notes_and_history(
    user_id: str, ledger: dict[str, str]
):
    invoice = await db.get_row(user_id, "Invoices", key="INV-7")
    assert invoice is not None
    await db.edit_row(
        user_id, ledger["invoices"], invoice.id, {"amount": 3500}, based_on=1
    )
    await db.add_note(user_id, "Invoices", "Chased twice.", author=SYNC, key="INV-7")

    assert (
        await db.delete_rows(
            user_id, "Invoices", keys=["INV-7"], writer=SYNC, with_children=True
        )
        == 3
    )
    kept = await db.deleted_rows(user_id, ledger["invoices"])
    assert [(r.title, r.with_rows, r.values["amount"]) for r in kept.rows] == [
        ("INV-7", 2, 3500)
    ]
    other = await _id(user_id, "INV-8")
    assert (await _payment(user_id)).values["invoices"] == [other]

    back = await db.restore_deleted(user_id, ledger["invoices"], invoice.id)

    restored = await db.row_detail(user_id, ledger["invoices"], row_id=invoice.id)
    assert restored is not None
    assert (back.restored, back.relinked) == (3, 1)
    assert restored.row.values == {"invoice": "INV-7", "amount": 3500}
    assert restored.row.manual_fields == ["amount"]
    assert [n.body for n in restored.notes] == ["Chased twice."]
    assert [c.kind for c in restored.history] == [
        "restored",
        "deleted",
        "changed",
        "created",
    ]
    assert {(r.collection_name, r.count) for r in restored.related} == {
        ("Lines", 2),
        ("Payments", 1),
    }
    assert (await _payment(user_id)).values["invoices"] == [invoice.id, other]
    assert (await db.deleted_rows(user_id, ledger["invoices"])).total == 0
    info = await db.get_collection(user_id, "Invoices")
    assert info is not None and (info.row_count, info.deleted_rows) == (2, 0)


async def test_an_edit_to_a_row_that_linked_in_lands_during_a_restore_and_stays(
    user_id: str, ledger: dict[str, str]
):
    invoice = await db.get_row(user_id, "Invoices", key="INV-7")
    assert invoice is not None
    payment = await _payment(user_id)
    await db.delete_rows(
        user_id, "Invoices", keys=["INV-7"], writer=SYNC, with_children=True
    )
    stored = await CollectionRow.prisma().find_unique(where={"id": payment.id})
    assert stored is not None
    async with transaction() as tx:
        (me,) = await query_raw_with_schema("SELECT pg_backend_pid() AS pid", client=tx)
        await CollectionRow.prisma(tx).update(
            where={"id": payment.id},
            data={
                "key": "P-2",
                "data": SafeJson({**dict(stored.data), "payment": "P-2"}),
                "revision": {"increment": 1},
            },
        )
        restoring = asyncio.create_task(
            db.restore_deleted(user_id, ledger["invoices"], invoice.id)
        )
        await asyncio.wait_for(_blocked_by(me["pid"], restoring), timeout=10)
    await asyncio.wait_for(restoring, timeout=10)

    back = await db.get_row(user_id, "Payments", key="P-2")
    assert back is not None and back.values["payment"] == "P-2"
    assert back.values["invoices"] == [invoice.id, await _id(user_id, "INV-8")]


async def test_a_restored_row_still_holds_its_newer_value_and_who_wrote_it(
    user_id: str, ledger: dict[str, str]
):
    invoice = await db.get_row(user_id, "Invoices", key="INV-7")
    assert invoice is not None
    await db.edit_row(
        user_id, ledger["invoices"], invoice.id, {"amount": 3500}, based_on=1
    )
    await db.update_row(user_id, "Invoices", {"amount": 3600}, writer=SYNC, key="INV-7")
    await db.delete_rows(
        user_id, "Invoices", keys=["INV-7"], writer=SYNC, with_children=True
    )

    await db.restore_deleted(user_id, ledger["invoices"], invoice.id)

    back = await db.get_row(user_id, ledger["invoices"], row_id=invoice.id)
    assert back is not None and back.pending == {"amount": 3600}
    assert back.pending_from["amount"].writer == SYNC


@pytest.mark.parametrize("taken_by", ["a new row", "two rows coming back"])
async def test_a_key_taken_since_refuses_the_restore_and_keeps_the_row(
    user_id: str, ledger: dict[str, str], taken_by: str
):
    key = "INV-8" if taken_by == "a new row" else "INV-7"
    invoice = await db.get_row(user_id, "Invoices", key=key)
    assert invoice is not None
    if taken_by == "a new row":
        await db.delete_rows(user_id, "Invoices", keys=["INV-8"], writer=SYNC)
        await db.write_rows(user_id, "Invoices", [{"invoice": "INV-8"}], writer=SYNC)
    else:
        kind = FieldSpec(name="kind", type=TEXT)
        await db.change_schema(
            user_id, "Lines", SchemaChange(add_fields=[kind]), writer=OWNER
        )
        for line in ("Freight", "Customs"):
            await db.update_row(
                user_id, "Lines", {"kind": "Fee"}, writer=SYNC, key=line
            )
        await db.delete_rows(
            user_id, "Invoices", keys=["INV-7"], writer=SYNC, with_children=True
        )
        await db.change_schema(
            user_id, "Lines", SchemaChange(key_field="kind"), writer=OWNER
        )

    with pytest.raises(CollectionError, match="INV-8' again|'Fee'"):
        await db.restore_deleted(user_id, ledger["invoices"], invoice.id)
    assert (await db.deleted_rows(user_id, ledger["invoices"])).total == 1


async def test_kept_rows_count_toward_the_limit_until_deleted_for_good(
    user_id: str, ledger: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(limits, "MAX_ROWS", 3)
    invoice = await db.get_row(user_id, "Invoices", key="INV-8")
    assert invoice is not None
    await db.delete_rows(user_id, "Invoices", keys=["INV-8"], writer=SYNC)
    # INV-7 and the kept INV-8 leave room for one row, so the second is refused.
    batch = [{"invoice": "INV-9"}, {"invoice": "INV-10"}]

    with pytest.raises(CollectionError, match="counting the rows deleted"):
        await db.write_rows(user_id, "Invoices", batch, writer=SYNC)
    assert await db.get_row(user_id, "Invoices", key="INV-9") is None
    # A row a link would add counts them too: with INV-9, Invoices is full.
    await db.write_rows(user_id, "Invoices", batch[:1], writer=SYNC)
    with pytest.raises(CollectionError, match="counting the rows deleted"):
        await db.write_rows(
            user_id,
            "Payments",
            [{"payment": "P-2", "invoices": ["INV-11"]}],
            writer=SYNC,
            create_missing_links=True,
        )
    assert await db.forget_deleted(user_id, ledger["invoices"], invoice.id) is True
    await db.write_rows(user_id, "Invoices", batch[1:], writer=SYNC)


async def test_a_row_deleted_for_good_takes_its_notes_and_history_with_it(
    user_id: str, ledger: dict[str, str]
):
    invoice = await db.get_row(user_id, "Invoices", key="INV-7")
    assert invoice is not None
    await db.add_note(user_id, "Invoices", "Chased.", author=SYNC, key="INV-7")
    await db.delete_rows(
        user_id, "Invoices", keys=["INV-7"], writer=SYNC, with_children=True
    )
    lines = await CollectionDeletedRow.prisma().find_many(where={"topId": invoice.id})

    assert await db.forget_deleted(user_id, ledger["invoices"], invoice.id) is True

    ids = [r.id for r in lines]
    assert await CollectionDeletedRow.prisma().count(where={"id": {"in": ids}}) == 0
    assert await CollectionRowNote.prisma().count(where={"rowId": invoice.id}) == 0
    assert await CollectionRowChange.prisma().count(where={"rowId": invoice.id}) == 0
    (record,) = await CollectionRowChange.prisma().find_many(
        where={"collectionId": ledger["invoices"], "rowTitle": "INV-7"}
    )
    assert (record.kind, record.rowId) == ("deleted", None)
    await CollectionRowChange.prisma().update(
        where={"id": record.id},
        data={"at": datetime.now(UTC) - timedelta(days=31)},
    )
    await trash.purge_collection_trash()
    assert await CollectionRowChange.prisma().count(where={"id": record.id}) == 0
    assert await db.forget_deleted(user_id, ledger["invoices"], invoice.id) is False
    with pytest.raises(CollectionError, match="isn't among"):
        await db.restore_deleted(user_id, ledger["invoices"], invoice.id)


async def test_a_row_that_went_with_another_comes_back_only_with_it(
    user_id: str, ledger: dict[str, str]
):
    await db.delete_rows(
        user_id, "Invoices", keys=["INV-7"], writer=SYNC, with_children=True
    )
    (line, *_) = await CollectionDeletedRow.prisma().find_many(
        where={"collectionId": ledger["lines"]}
    )

    assert not line.top
    with pytest.raises(CollectionError, match="restore that one instead"):
        await db.restore_deleted(user_id, ledger["invoices"], line.id)
    assert (await db.deleted_rows(user_id, ledger["lines"])).total == 0
    # Once that row's collection is deleted, each comes back on its own.
    for collection, name in (("Lines", "invoice"), ("Payments", "invoices")):
        await db.change_schema(
            user_id, collection, SchemaChange(remove_fields=[name]), writer=OWNER
        )
    assert await db.delete_collection(user_id, "Invoices") is True
    assert (await db.deleted_rows(user_id, ledger["lines"])).total == 2
    assert (await db.restore_deleted(user_id, ledger["lines"], line.id)).restored == 1


async def test_rows_kept_past_30_days_are_purged_with_their_history(
    user_id: str, ledger: dict[str, str]
):
    invoice = await db.get_row(user_id, "Invoices", key="INV-8")
    assert invoice is not None
    await db.delete_rows(user_id, "Invoices", keys=["INV-8"], writer=SYNC)
    await CollectionDeletedRow.prisma().update_many(
        where={"id": invoice.id},
        data={"deletedAt": datetime.now(UTC) - timedelta(days=31)},
    )
    await CollectionRowChange.prisma().update_many(
        where={"rowId": invoice.id},
        data={"at": datetime.now(UTC) - timedelta(days=31)},
    )
    # Still counted toward the limit, so still listed to delete for good.
    assert (await db.deleted_rows(user_id, ledger["invoices"])).total == 1
    # A restore under way holds the collection, then the row: the purge passes the
    # row by, rather than wait on the restore while the restore waits on it.
    async with transaction() as tx:
        (me,) = await query_raw_with_schema("SELECT pg_backend_pid() AS pid", client=tx)
        await query_raw_with_schema(
            'SELECT "id" FROM {schema_prefix}"Collection" WHERE "id" = $1 FOR UPDATE',
            ledger["invoices"],
            client=tx,
        )
        purging = asyncio.create_task(trash.purge_collection_trash())
        await asyncio.wait_for(_blocked_by(me["pid"], purging), timeout=10)
        await query_raw_with_schema(
            'SELECT "id" FROM {schema_prefix}"CollectionDeletedRow" WHERE "id" = $1 '
            "FOR UPDATE",
            invoice.id,
            client=tx,
        )
    await asyncio.wait_for(purging, timeout=10)
    assert await CollectionRowChange.prisma().count(where={"rowId": invoice.id}) > 0

    assert await trash.purge_collection_trash() >= 1

    assert await CollectionDeletedRow.prisma().count(where={"id": invoice.id}) == 0
    assert await CollectionRowChange.prisma().count(where={"rowId": invoice.id}) == 0
    info = await db.get_collection(user_id, "Invoices")
    assert info is not None and info.deleted_rows == 0


async def test_a_restore_fires_no_row_added_rule(
    user_id: str, ledger: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        rule_dispatch, "evaluate_feature_flag", AsyncMock(return_value=(True, True))
    )
    workflow = await _workflow(user_id)
    await rule_store.set_rule(
        user_id,
        "Invoices",
        RuleSpec(name="Welcome", event="row_added", workflow=workflow.library_agent_id),
        workflow,
    )
    # A row added starts the rule, so the restore's answer below can fail.
    await db.write_rows(user_id, "Invoices", [{"invoice": "INV-11"}], writer=SYNC)
    starts = await rule_dispatch.claim_rule_starts()
    assert [s.user_id for s in starts].count(user_id) == 1
    invoice = await db.get_row(user_id, "Invoices", key="INV-8")
    assert invoice is not None
    await db.delete_rows(user_id, "Invoices", keys=["INV-8"], writer=SYNC)
    await rule_dispatch.claim_rule_starts()

    await db.restore_deleted(user_id, ledger["invoices"], invoice.id)

    assert user_id not in [s.user_id for s in await rule_dispatch.claim_rule_starts()]


async def test_a_restored_row_still_holds_a_newer_empty_value_over_mine(
    user_id: str, ledger: dict[str, str]
):
    invoice = await db.get_row(user_id, "Invoices", key="INV-7")
    assert invoice is not None
    await db.edit_row(
        user_id, ledger["invoices"], invoice.id, {"amount": 3500}, based_on=1
    )
    await db.update_row(user_id, "Invoices", {"amount": None}, writer=SYNC, key="INV-7")
    await db.delete_rows(
        user_id, "Invoices", keys=["INV-7"], writer=SYNC, with_children=True
    )

    await db.restore_deleted(user_id, ledger["invoices"], invoice.id)

    back = await db.get_row(user_id, ledger["invoices"], row_id=invoice.id)
    assert back is not None and back.pending == {"amount": None}
    assert back.pending_from["amount"].writer == SYNC


async def test_a_restored_row_keeps_my_value_mine_under_a_field_renamed_since(
    user_id: str, ledger: dict[str, str]
):
    invoice = await db.get_row(user_id, "Invoices", key="INV-7")
    assert invoice is not None
    await db.edit_row(
        user_id, ledger["invoices"], invoice.id, {"amount": 3500}, based_on=1
    )
    await db.delete_rows(
        user_id, "Invoices", keys=["INV-7"], writer=SYNC, with_children=True
    )
    await db.change_schema(
        user_id,
        "Invoices",
        SchemaChange(rename_fields=[FieldRename(field="amount", to="total")]),
        writer=OWNER,
    )

    await db.restore_deleted(user_id, ledger["invoices"], invoice.id)

    back = await db.get_row(user_id, ledger["invoices"], row_id=invoice.id)
    assert back is not None
    assert (back.values["total"], back.manual_fields) == (3500, ["total"])


async def test_a_restored_row_keeps_its_links_under_a_field_renamed_since(
    user_id: str, ledger: dict[str, str]
):
    payment = await _payment(user_id)
    await db.delete_rows(user_id, "Payments", keys=["P-1"], writer=SYNC)
    await db.change_schema(
        user_id,
        "Payments",
        SchemaChange(rename_fields=[FieldRename(field="invoices", to="bills")]),
        writer=OWNER,
    )

    await db.restore_deleted(user_id, ledger["payments"], payment.id)

    back = await db.get_row(user_id, ledger["payments"], row_id=payment.id)
    assert back is not None
    assert back.values["bills"] == [
        await _id(user_id, "INV-7"),
        await _id(user_id, "INV-8"),
    ]


async def test_a_restored_link_names_only_rows_its_field_links_to_now(
    user_id: str, ledger: dict[str, str]
):
    payment = await _payment(user_id)
    invoice = await db.get_row(user_id, "Invoices", key="INV-8")
    assert invoice is not None
    await db.delete_rows(user_id, "Invoices", keys=["INV-8"], writer=SYNC)
    await db.delete_rows(user_id, "Payments", keys=["P-1"], writer=SYNC)
    relinked = FieldSpec(name="invoices", type=LINK, target=ledger["lines"], many=True)
    await db.change_schema(
        user_id,
        "Payments",
        SchemaChange(remove_fields=["invoices"], add_fields=[relinked]),
        writer=OWNER,
    )

    await db.restore_deleted(user_id, ledger["payments"], payment.id)
    await db.restore_deleted(user_id, ledger["invoices"], invoice.id)

    assert (await _payment(user_id)).values.get("invoices") is None
    assert await CollectionRowLink.prisma().count(where={"fromRowId": payment.id}) == 0


@pytest.mark.parametrize("in_the_batch", [False, True])
async def test_a_restore_refuses_links_that_would_make_a_row_its_own(
    user_id: str, in_the_batch: bool
):
    tasks = await db.create_collection(
        user_id,
        "Tasks",
        [
            FieldSpec(name="task", type=TEXT),
            FieldSpec(name="parent", type=LINK, target="Tasks", owns=True),
            FieldSpec(name="next", type=LINK, target="Tasks"),
        ],
        "task",
        writer=OWNER,
    )
    # b goes with a and links back as its child, or stays and links back.
    back = {"parent": "a"} if in_the_batch else {"next": "a"}
    await db.write_rows(user_id, "Tasks", [{"task": "a"}], writer=SYNC)
    await db.write_rows(user_id, "Tasks", [{"task": "b", **back}], writer=SYNC)
    a = await db.update_row(user_id, "Tasks", {"next": "b"}, writer=SYNC, key="a")
    await db.delete_rows(user_id, "Tasks", keys=["a"], with_children=True, writer=SYNC)
    owning = FieldSpec(name="next", type=LINK, target="Tasks", owns=True)
    await db.change_schema(
        user_id,
        "Tasks",
        SchemaChange(remove_fields=["next"], add_fields=[owning]),
        writer=OWNER,
    )

    with pytest.raises(CollectionError, match="can't belong to itself"):
        await db.restore_deleted(user_id, tasks.id, a.id)
    assert (await db.deleted_rows(user_id, tasks.id)).total == 1


async def test_a_restored_row_takes_its_key_from_the_key_field_now(
    user_id: str, ledger: dict[str, str]
):
    invoice = await db.get_row(user_id, "Invoices", key="INV-7")
    assert invoice is not None
    await db.delete_rows(
        user_id, "Invoices", keys=["INV-7"], writer=SYNC, with_children=True
    )
    await db.change_schema(
        user_id, "Invoices", SchemaChange(key_field="amount"), writer=OWNER
    )

    await db.restore_deleted(user_id, ledger["invoices"], invoice.id)

    back = await db.get_row(user_id, "Invoices", key="3400")
    assert back is not None and back.id == invoice.id


async def _payment(user_id: str):
    payment = await db.get_row(user_id, "Payments", key="P-1")
    assert payment is not None
    return payment


async def _id(user_id: str, key: str) -> str:
    row = await db.get_row(user_id, "Invoices", key=key)
    assert row is not None
    return row.id


async def _workflow(user_id: str) -> RuleWorkflow:
    graph = await AgentGraph.prisma().create(
        data={"id": str(uuid.uuid4()), "version": 1, "userId": user_id, "name": "Hi"}
    )
    agent = await LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "isCreatedByUser": True,
        }
    )
    return RuleWorkflow(
        library_agent_id=agent.id, name="Hi", input_names=[], required_inputs=[]
    )


async def _user() -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"trash-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    return user.id
