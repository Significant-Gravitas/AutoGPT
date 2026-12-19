"""The collection store against a real Postgres: writes, the who-wins rule,
concurrency, limits, ownership and query safety."""

import asyncio
import uuid
from typing import Any

import pytest
from prisma.models import Collection, CollectionRow

from backend.api.model import CreateGraph
from backend.data.db import transaction
from backend.data.user import get_or_create_user
from backend.usecases.sample import create_test_graph
from backend.util.test import SpinTestServer

from . import db, limits
from .model import (
    OWNER,
    Aggregate,
    CollectionError,
    CollectionNotFoundError,
    Condition,
    FieldSpec,
    FieldType,
    RowQuery,
    Sort,
    StaleRowError,
    WriteResult,
    workflow_writer,
)
from .schema import FieldRename, SchemaChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

INTAKE = workflow_writer("graph-intake")


async def _user() -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"collections-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Priya",
        }
    )
    return user.id


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    return await _user()


async def _invoices(user_id: str) -> str:
    created = await db.create_collection(
        user_id,
        "Invoices",
        [
            FieldSpec(name="invoice_no", type=FieldType.TEXT),
            FieldSpec(name="supplier", type=FieldType.TEXT),
            FieldSpec(name="amount", type=FieldType.NUMBER),
            FieldSpec(name="status", type=FieldType.SELECT, options=["Booked"]),
        ],
        key_field="invoice_no",
        writer=OWNER,
        organization_id=ORG,
    )
    return created.id


async def _upsert(user_id: str, values: dict[str, Any], **kw: Any) -> WriteResult:
    return await db.write_rows(
        user_id,
        "Invoices",
        [values],
        writer=INTAKE,
        match_on_key=True,
        **kw,
        organization_id=ORG,
    )


async def test_an_hourly_rerun_leaves_a_hand_corrected_amount_alone(user_id: str):
    collection = await _invoices(user_id)
    first = await _upsert(user_id, {"invoice_no": "INV-7", "amount": "3400.00"})
    row = first.rows[0]
    await db.edit_row(
        user_id,
        collection,
        row.id,
        {"amount": 340},
        based_on=row.revision,
        organization_id=ORG,
    )

    again = await _upsert(
        user_id,
        {"invoice_no": "INV-7", "supplier": "Lumen Forklift Lease", "amount": 3400},
    )

    stored = await db.get_row(user_id, "invoices", key="INV-7", organization_id=ORG)
    assert stored is not None
    assert stored.values == {
        "invoice_no": "INV-7",
        "amount": 340,
        "supplier": "Lumen Forklift Lease",
    }
    assert stored.pending == {}
    assert again.updated == 1 and again.added == 0


async def test_a_changed_source_value_over_a_hand_edit_waits_for_a_click(user_id: str):
    collection = await _invoices(user_id)
    row = (await _upsert(user_id, {"invoice_no": "INV-8", "amount": 3400})).rows[0]
    edited = await db.edit_row(
        user_id,
        collection,
        row.id,
        {"amount": 340},
        based_on=row.revision,
        organization_id=ORG,
    )

    held = await _upsert(user_id, {"invoice_no": "INV-8", "amount": 3500})
    accepted = await db.accept_pending_values(
        user_id,
        collection,
        row.id,
        ["amount"],
        based_on=held.rows[0].revision,
        organization_id=ORG,
    )

    assert held.held == {"amount": 1}
    assert held.rows[0].values["amount"] == 340
    assert held.rows[0].pending == {"amount": 3500}
    assert edited.revision < held.rows[0].revision < accepted.revision
    assert accepted.values["amount"] == 3500 and accepted.pending == {}


async def test_a_page_edit_on_an_old_version_is_refused_with_the_current_row(
    user_id: str,
):
    collection = await _invoices(user_id)
    row = (await _upsert(user_id, {"invoice_no": "INV-9", "amount": 10})).rows[0]
    await _upsert(user_id, {"invoice_no": "INV-9", "amount": 11})

    with pytest.raises(StaleRowError) as refused:
        await db.edit_row(
            user_id,
            collection,
            row.id,
            {"amount": 12},
            based_on=row.revision,
            organization_id=ORG,
        )

    assert refused.value.current is not None
    assert refused.value.current.values["amount"] == 11


async def test_a_refused_value_writes_nothing_from_its_batch(user_id: str):
    await _invoices(user_id)

    with pytest.raises(CollectionError, match="amount"):
        await db.write_rows(
            user_id,
            "Invoices",
            [{"invoice_no": "A", "amount": 1}, {"invoice_no": "B", "amount": "lots"}],
            writer=INTAKE,
            organization_id=ORG,
        )

    page = await db.query_rows(user_id, "Invoices", RowQuery(), organization_id=ORG)
    assert page.total == 0


async def test_a_first_write_creates_the_collection_with_inferred_fields(user_id: str):
    result = await db.write_rows(
        user_id,
        "Follow-ups",
        [{"what": "Send Brightline the quote", "due": "2026-11-27", "done": False}],
        writer="otto",
        organization_id=ORG,
    )

    types = {f.name: f.type for f in result.collection.fields}
    assert types == {
        "what": FieldType.TEXT,
        "due": FieldType.DATE,
        "done": FieldType.CHECKBOX,
    }
    assert result.collection.row_count == 1


async def test_a_name_with_doubled_spaces_finds_the_collection_it_made(user_id: str):
    for supplier in ("Brightline", "Oko Studio"):
        await db.write_rows(
            user_id,
            "Invoice  ledger",
            [{"supplier": supplier}],
            writer=INTAKE,
            organization_id=ORG,
        )

    assert [
        c.name for c in await db.list_collections(user_id, organization_id=ORG)
    ] == ["Invoice ledger"]
    assert (
        await db.query_rows(
            user_id, "invoice   LEDGER", RowQuery(), organization_id=ORG
        )
    ).total == 2


async def test_a_retried_keyless_add_writes_once(user_id: str):
    for _ in range(2):
        await db.write_rows(
            user_id,
            "Competitor changes",
            [{"competitor": "Slotwise", "change": "raised its team plan"}],
            writer=INTAKE,
            write_id="node-exec-1",
            organization_id=ORG,
        )

    page = await db.query_rows(
        user_id, "Competitor changes", RowQuery(), organization_id=ORG
    )
    assert page.total == 1


async def test_two_upserts_of_one_key_at_once_make_one_row_with_both_fields(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    await _invoices(user_id)
    barrier = asyncio.Barrier(2)
    real = db._existing

    async def both_look_first(*args: Any, **kwargs: Any):
        # Each looks before either inserts. With the collection lock the second
        # writer never gets here first, so the barrier gives up.
        found = await real(*args, **kwargs)
        try:
            await asyncio.wait_for(barrier.wait(), timeout=3)
        except (TimeoutError, asyncio.BrokenBarrierError):
            pass
        return found

    monkeypatch.setattr(db, "_existing", both_look_first)
    await asyncio.wait_for(
        asyncio.gather(
            _upsert(user_id, {"invoice_no": "INV-1", "supplier": "Nordkai Customs"}),
            _upsert(user_id, {"invoice_no": "INV-1", "amount": 1180.5}),
        ),
        timeout=60,
    )

    page = await db.query_rows(user_id, "Invoices", RowQuery(), organization_id=ORG)
    assert page.total == 1
    assert page.rows[0].values == {
        "invoice_no": "INV-1",
        "supplier": "Nordkai Customs",
        "amount": 1180.5,
    }


async def test_parallel_adds_at_the_row_limit_do_not_pass_it(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(limits, "MAX_ROWS", 2)
    await _invoices(user_id)
    await _upsert(user_id, {"invoice_no": "INV-1"})
    barrier = asyncio.Barrier(2)
    real = db._existing

    async def both_counted_first(*args: Any, **kwargs: Any):
        # Each writer has counted the rows by now; unlocked, both saw one.
        try:
            await asyncio.wait_for(barrier.wait(), timeout=3)
        except (TimeoutError, asyncio.BrokenBarrierError):
            pass
        return await real(*args, **kwargs)

    monkeypatch.setattr(db, "_existing", both_counted_first)
    outcomes = await asyncio.wait_for(
        asyncio.gather(
            _upsert(user_id, {"invoice_no": "INV-2"}),
            _upsert(user_id, {"invoice_no": "INV-3"}),
            return_exceptions=True,
        ),
        timeout=60,
    )

    refused = [o for o in outcomes if isinstance(o, CollectionError)]
    assert len(refused) == 1
    assert "most rows" in str(refused[0])
    assert (
        await db.query_rows(user_id, "Invoices", RowQuery(), organization_id=ORG)
    ).total == 2


async def test_two_first_writes_at_once_make_one_collection_with_both_rows(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    barrier = asyncio.Barrier(2)
    real = db._create

    async def both_found_none(*args: Any, **kwargs: Any):
        # Once the miss is rechecked under the owner lock, the second writer
        # waits there for the first's commit, so the barrier gives up.
        try:
            await asyncio.wait_for(barrier.wait(), timeout=3)
        except (TimeoutError, asyncio.BrokenBarrierError):
            pass
        return await real(*args, **kwargs)

    monkeypatch.setattr(db, "_create", both_found_none)
    await asyncio.wait_for(
        asyncio.gather(
            db.write_rows(
                user_id,
                "Leads",
                [{"name": "Brightline"}],
                writer=INTAKE,
                organization_id=ORG,
            ),
            db.write_rows(
                user_id,
                "Leads",
                [{"name": "Oko Studio"}],
                writer=INTAKE,
                organization_id=ORG,
            ),
        ),
        timeout=60,
    )

    page = await db.query_rows(user_id, "Leads", RowQuery(), organization_id=ORG)
    assert sorted(r.values["name"] for r in page.rows) == ["Brightline", "Oko Studio"]
    assert [
        c.name for c in await db.list_collections(user_id, organization_id=ORG)
    ] == ["Leads"]


@pytest.mark.parametrize(
    "module, limit, collection, refusal",
    [
        (db, "MAX_COLLECTIONS_PER_USER", "Another", "most collections"),
        (limits, "MAX_ROWS", "Invoices", "most rows a collection takes"),
        (limits, "MAX_ROWS_PER_USER", "Invoices", "most rows they take together"),
    ],
    ids=["collections", "rows", "rows per user"],
)
async def test_a_write_past_a_limit_names_it(
    user_id: str,
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    limit: str,
    collection: str,
    refusal: str,
):
    monkeypatch.setattr(module, limit, 1)
    await _invoices(user_id)
    await _upsert(user_id, {"invoice_no": "INV-1"})

    with pytest.raises(CollectionError, match=refusal):
        await db.write_rows(
            user_id,
            collection,
            [{"invoice_no": "INV-2"}],
            writer=INTAKE,
            organization_id=ORG,
        )


@pytest.mark.parametrize(
    "limit, refusal",
    [
        ("MAX_ROWS", "most rows a collection takes"),
        ("MAX_ROWS_PER_USER", "most rows they take together"),
    ],
    ids=["rows", "rows per user"],
)
async def test_a_row_a_missing_link_adds_counts_toward_the_limits(
    user_id: str, monkeypatch: pytest.MonkeyPatch, limit: str, refusal: str
):
    monkeypatch.setattr(limits, limit, 2)
    await db.create_collection(
        user_id,
        "Tasks",
        [
            FieldSpec(name="task", type=FieldType.TEXT),
            FieldSpec(name="after", type=FieldType.LINK, target="Tasks"),
        ],
        key_field="task",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id, "Tasks", [{"task": "Plan"}], writer=INTAKE, organization_id=ORG
    )

    # "Build" fits as the second row, so "Ship" would be a third.
    with pytest.raises(CollectionError, match=refusal):
        await db.write_rows(
            user_id,
            "Tasks",
            [{"task": "Ship", "after": "Build"}],
            writer=INTAKE,
            create_missing_links=True,
            organization_id=ORG,
        )
    assert (
        await db.query_rows(user_id, "Tasks", RowQuery(), organization_id=ORG)
    ).total == 1


async def test_an_oversized_row_is_refused(user_id: str):
    with pytest.raises(CollectionError, match="at most 8 KB"):
        await db.write_rows(
            user_id,
            "Notes",
            [{f"part{i}": "x" * 1_900 for i in range(5)}],
            writer=INTAKE,
            organization_id=ORG,
        )


async def test_another_users_collection_answers_as_missing(user_id: str):
    collection = await _invoices(user_id)
    await _upsert(user_id, {"invoice_no": "INV-1", "amount": 5})
    stranger = await _user()

    assert await db.get_collection(stranger, collection, organization_id=ORG) is None
    assert await db.get_collection(stranger, "Invoices", organization_id=ORG) is None
    for call in (
        db.query_rows(stranger, collection, RowQuery(), organization_id=ORG),
        db.get_row(stranger, "Invoices", key="INV-1", organization_id=ORG),
        db.aggregate_rows(
            stranger, collection, [Aggregate(op="count")], organization_id=ORG
        ),
        db.edit_row(
            stranger, collection, "x", {"amount": 1}, based_on=1, organization_id=ORG
        ),
        db.update_row(
            stranger,
            "Invoices",
            {"amount": 1},
            writer=INTAKE,
            key="INV-1",
            organization_id=ORG,
        ),
    ):
        with pytest.raises(CollectionNotFoundError):
            await call
    assert (
        await db.delete_collection(stranger, collection, organization_id=ORG) is False
    )
    # Writing to a name the stranger lacks makes them their own collection.
    theirs = await db.write_rows(
        stranger, "Invoices", [{"x": 1}], writer=INTAKE, organization_id=ORG
    )
    assert theirs.collection.id != collection
    assert (
        await db.get_row(user_id, "Invoices", key="INV-1", organization_id=ORG)
    ) is not None


HOSTILE = [
    'amount\'; DROP TABLE "CollectionRow"; --',
    'a" OR 1=1 --',
    "$.data ? (@ > 1)",
    '{"x": 1}',
    "50%_off\\",
]


@pytest.mark.parametrize("text", HOSTILE)
async def test_field_names_and_values_are_data_not_sql(user_id: str, text: str):
    name = text[:60]
    await db.write_rows(
        user_id,
        "Odd",
        [{name: text, "n": 1}, {name: "plain", "n": 2}],
        writer=INTAKE,
        organization_id=ORG,
    )

    found = await db.query_rows(
        user_id,
        "Odd",
        RowQuery(
            conditions=[Condition(field=name, op="is", value=text)],
            search=text,
            sort=Sort(field=name, direction="desc"),
        ),
        organization_id=ORG,
    )
    total = await db.aggregate_rows(
        user_id,
        "Odd",
        [Aggregate(op="sum", field="n")],
        [Condition(field=name, op="contains", value=text)],
        organization_id=ORG,
    )

    assert [row.values["n"] for row in found.rows] == [1]
    assert total == [1.0]
    assert (
        await db.query_rows(user_id, "Odd", RowQuery(), organization_id=ORG)
    ).total == 2


async def test_filters_sort_search_chips_and_aggregates(user_id: str):
    await _invoices(user_id)
    for no, supplier, amount, status in [
        ("INV-1", "Harbour Pallets BV", 640.0, "Booked"),
        ("INV-2", "Nordkai Customs", 1180.5, "Booked"),
        ("INV-3", "Lumen Forklift Lease", 3400.0, "Needs review"),
        ("INV-4", "Harbour Pallets BV", 2210.0, "Needs review"),
    ]:
        await _upsert(
            user_id,
            {
                "invoice_no": no,
                "supplier": supplier,
                "amount": amount,
                "status": status,
            },
        )

    over = await db.query_rows(
        user_id,
        "Invoices",
        RowQuery(
            conditions=[Condition(field="amount", op="gt", value=1000)],
            sort=Sort(field="amount", direction="desc"),
        ),
        organization_id=ORG,
    )
    harbour = await db.query_rows(
        user_id, "Invoices", RowQuery(search="harbour"), organization_id=ORG
    )
    review = await db.query_rows(
        user_id,
        "Invoices",
        RowQuery(chips={"status": ["needs review"]}),
        organization_id=ORG,
    )
    numbers = await db.aggregate_rows(
        user_id,
        "Invoices",
        [
            Aggregate(op="count"),
            Aggregate(op="sum", field="amount"),
            Aggregate(op="max", field="amount"),
        ],
        [Condition(field="status", op="is", value="Booked")],
        organization_id=ORG,
    )

    assert [r.key for r in over.rows] == ["INV-3", "INV-4", "INV-2"]
    assert harbour.total == 2
    assert {r.key for r in review.rows} == {"INV-3", "INV-4"}
    assert numbers == [2.0, 1820.5, 1180.5]


async def test_the_owner_changes_the_key_fields_and_name(user_id: str):
    collection = await _invoices(user_id)
    await _upsert(
        user_id, {"invoice_no": "INV-1", "supplier": "Nordkai Customs", "amount": 5}
    )
    await _upsert(
        user_id, {"invoice_no": "INV-2", "supplier": "Nordkai Customs", "amount": 6}
    )

    with pytest.raises(CollectionError, match="cannot be the key"):
        await db.change_schema(
            user_id,
            collection,
            SchemaChange(key_field="supplier"),
            writer=OWNER,
            organization_id=ORG,
        )
    changed = await db.change_schema(
        user_id,
        collection,
        SchemaChange(
            rename="Supplier invoices",
            remove_fields=["supplier"],
            add_fields=[FieldSpec(name="received", type=FieldType.DATE)],
            key_field="amount",
        ),
        writer=OWNER,
        organization_id=ORG,
    )

    assert changed.name == "Supplier invoices"
    assert [f.name for f in changed.fields] == [
        "invoice_no",
        "amount",
        "status",
        "received",
    ]
    row = await db.get_row(user_id, "supplier invoices", key="6", organization_id=ORG)
    assert row is not None and "supplier" not in row.values


async def test_a_key_field_removed_and_added_back_drops_the_old_keys(user_id: str):
    await _invoices(user_id)
    await _upsert(user_id, {"invoice_no": "INV-1", "amount": 5})

    await db.change_schema(
        user_id,
        "Invoices",
        SchemaChange(
            remove_fields=["invoice_no"],
            add_fields=[FieldSpec(name="invoice_no", type=FieldType.TEXT)],
            key_field="invoice_no",
        ),
        writer=OWNER,
        organization_id=ORG,
    )
    added = await _upsert(user_id, {"invoice_no": "INV-1", "amount": 7})

    assert added.added == 1
    page = await db.query_rows(user_id, "Invoices", RowQuery(), organization_id=ORG)
    assert sorted(r.key or "" for r in page.rows) == ["", "INV-1"]


async def test_a_rename_to_only_spaces_is_refused(user_id: str):
    await _invoices(user_id)

    with pytest.raises(CollectionError, match="1 to 80 characters"):
        await db.change_schema(
            user_id,
            "Invoices",
            SchemaChange(rename="   "),
            writer=OWNER,
            organization_id=ORG,
        )

    assert await db.get_collection(user_id, "Invoices", organization_id=ORG) is not None


async def test_a_held_value_names_its_workflow_and_keep_mine_declines_it(
    user_id: str, server: SpinTestServer
):
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=create_test_graph()), user_id
    )
    intake = workflow_writer(graph.id)
    collection = await _invoices(user_id)
    row = (await _upsert(user_id, {"invoice_no": "INV-3", "amount": 3400})).rows[0]
    await db.edit_row(
        user_id, collection, row.id, {"amount": 340}, based_on=1, organization_id=ORG
    )
    await db.update_row(
        user_id,
        "Invoices",
        {"amount": 3700},
        writer=intake,
        key="INV-3",
        organization_id=ORG,
    )

    held = await db.get_row(user_id, collection, key="INV-3", organization_id=ORG)
    assert held is not None and held.pending == {"amount": 3700}
    where = held.pending_from["amount"]
    assert (where.writer, where.writer_name) == (intake, graph.name)
    with pytest.raises(StaleRowError):
        await db.keep_pending_values(
            user_id,
            collection,
            row.id,
            ["amount"],
            based_on=held.revision - 1,
            organization_id=ORG,
        )
    kept = await db.keep_pending_values(
        user_id,
        collection,
        row.id,
        ["amount"],
        based_on=held.revision,
        organization_id=ORG,
    )
    assert (kept.values["amount"], kept.pending, kept.pending_from) == (340, {}, {})
    assert kept.revision == held.revision + 1

    again = await db.update_row(
        user_id,
        "Invoices",
        {"amount": 3700},
        writer=intake,
        key="INV-3",
        organization_id=ORG,
    )
    assert again.pending == {} and again.revision == kept.revision
    newer = await db.update_row(
        user_id,
        "Invoices",
        {"amount": 3900},
        writer=intake,
        key="INV-3",
        organization_id=ORG,
    )
    assert newer.pending == {"amount": 3900}
    assert newer.pending_from["amount"].writer == intake


async def test_waiting_counts_held_values_and_filters_to_their_rows(user_id: str):
    collection = await _invoices(user_id)
    for key, supplier in [("A", "Oko"), ("B", "Oko"), ("C", "Brightline")]:
        await _upsert(
            user_id,
            {"invoice_no": key, "supplier": supplier, "amount": 1, "status": None},
        )
    for key, edit in [("B", {"amount": 2}), ("C", {"amount": 2, "status": "Booked"})]:
        row = await db.get_row(user_id, collection, key=key, organization_id=ORG)
        assert row is not None
        await db.edit_row(
            user_id,
            collection,
            row.id,
            edit,
            based_on=row.revision,
            organization_id=ORG,
        )
    await _upsert(user_id, {"invoice_no": "B", "amount": 5})
    await _upsert(user_id, {"invoice_no": "C", "amount": None, "status": "Paid"})

    everything = await db.query_rows(
        user_id, collection, RowQuery(), organization_id=ORG
    )
    waiting = await db.query_rows(
        user_id, collection, RowQuery(waiting_only=True), organization_id=ORG
    )
    oko = await db.query_rows(
        user_id,
        collection,
        RowQuery(search="Oko", waiting_only=True),
        organization_id=ORG,
    )

    assert (everything.total, everything.waiting) == (3, 3)
    assert sorted(r.key for r in waiting.rows) == ["B", "C"]
    assert (waiting.total, waiting.waiting) == (2, 3)
    assert [r.key for r in oko.rows] == ["B"] and oko.waiting == 1
    cleared = next(r for r in waiting.rows if r.key == "C")
    assert cleared.pending == {"amount": None, "status": "Paid"}
    assert set(cleared.pending_from) == {"amount", "status"}


async def test_dropping_a_field_drops_its_held_value_and_where_it_came_from(
    user_id: str,
):
    collection = await _invoices(user_id)
    row = (await _upsert(user_id, {"invoice_no": "INV-4", "amount": 1})).rows[0]
    await db.edit_row(
        user_id, collection, row.id, {"amount": 2}, based_on=1, organization_id=ORG
    )
    await _upsert(user_id, {"invoice_no": "INV-4", "amount": 3})

    await db.change_schema(
        user_id,
        collection,
        SchemaChange(remove_fields=["amount"]),
        writer=OWNER,
        organization_id=ORG,
    )

    stored = await CollectionRow.prisma().find_unique(where={"id": row.id})
    assert stored is not None
    assert (stored.pending, stored.pendingFrom) == ({}, {})
    page = await db.query_rows(
        user_id, collection, RowQuery(waiting_only=True), organization_id=ORG
    )
    assert (page.total, page.waiting) == (0, 0)


async def test_renaming_a_field_moves_its_held_value_and_where_it_came_from(
    user_id: str,
):
    collection = await _invoices(user_id)
    row = (await _upsert(user_id, {"invoice_no": "INV-5", "amount": 1})).rows[0]
    await db.edit_row(
        user_id, collection, row.id, {"amount": 2}, based_on=1, organization_id=ORG
    )
    await _upsert(user_id, {"invoice_no": "INV-5", "amount": 3})

    await db.change_schema(
        user_id,
        collection,
        SchemaChange(rename_fields=[FieldRename(field="amount", to="total")]),
        writer=OWNER,
        organization_id=ORG,
    )

    after = await db.get_row(user_id, collection, key="INV-5", organization_id=ORG)
    assert after is not None
    assert after.pending == {"total": 3}
    assert after.pending_from["total"].writer == INTAKE


async def test_a_retried_keyed_add_returns_its_first_row(user_id: str):
    await _invoices(user_id)

    async def add(write_id: str) -> WriteResult:
        return await db.write_rows(
            user_id,
            "Invoices",
            [{"invoice_no": "INV-1", "amount": 640}],
            writer=INTAKE,
            write_id=write_id,
            organization_id=ORG,
        )

    first = await add("exec-1")
    retried = await add("exec-1")

    assert (first.added, retried.added) == (1, 0)
    assert retried.rows[0].id == first.rows[0].id
    with pytest.raises(CollectionError, match="exists"):
        await add("exec-2")


async def test_a_row_delete_waits_for_a_write_holding_the_collection(user_id: str):
    await _invoices(user_id)
    await _upsert(user_id, {"invoice_no": "INV-1"})

    async with transaction() as tx:
        await db._lock(tx, user_id, "Invoices", create=False, organization_id=ORG)
        delete = asyncio.create_task(
            db.delete_rows(
                user_id, "Invoices", keys=["INV-1"], writer=OWNER, organization_id=ORG
            )
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(delete), 0.5)

    assert await asyncio.wait_for(delete, 10) == 1


async def test_the_owner_lock_leaves_the_users_other_inserts_alone(user_id: str):
    async with transaction() as tx:
        await db._lock_owner(tx, user_id)
        # Its foreign key takes KEY SHARE on the user's row, which FOR UPDATE blocks.
        made = await asyncio.wait_for(
            Collection.prisma().create(
                data={
                    "userId": user_id,
                    "organizationId": ORG,
                    "name": "Elsewhere",
                    "nameKey": "elsewhere",
                }
            ),
            5,
        )

    assert made.userId == user_id


async def test_an_email_key_matches_however_the_address_is_cased(user_id: str):
    await db.create_collection(
        user_id,
        "Contacts",
        [
            FieldSpec(name="email", type=FieldType.EMAIL),
            FieldSpec(name="name", type=FieldType.TEXT),
        ],
        key_field="email",
        writer=OWNER,
        organization_id=ORG,
    )

    first = await db.write_rows(
        user_id,
        "Contacts",
        [{"email": "Bob@Example.com", "name": "Bob"}],
        writer=INTAKE,
        organization_id=ORG,
    )
    again = await db.write_rows(
        user_id,
        "Contacts",
        [{"email": "bob@example.com", "name": "Robert"}],
        writer=INTAKE,
        match_on_key=True,
        organization_id=ORG,
    )
    found = await db.get_row(
        user_id, "Contacts", key="BOB@EXAMPLE.COM", organization_id=ORG
    )
    updated = await db.update_row(
        user_id,
        "Contacts",
        {"name": "Rob"},
        writer=INTAKE,
        key="bob@Example.com",
        organization_id=ORG,
    )
    filtered = await db.query_rows(
        user_id,
        "Contacts",
        RowQuery(
            conditions=[Condition(field="email", op="is", value="BOB@example.com")]
        ),
        organization_id=ORG,
    )
    deleted = await db.delete_rows(
        user_id, "Contacts", keys=["Bob@EXAMPLE.com"], writer=OWNER, organization_id=ORG
    )

    row_id = first.rows[0].id
    assert first.rows[0].values["email"] == "bob@example.com"
    assert first.rows[0].key == "bob@example.com"
    assert again.added == 0 and again.rows[0].id == row_id
    assert found is not None and found.id == row_id
    assert updated.id == row_id and updated.values["name"] == "Rob"
    assert [r.id for r in filtered.rows] == [row_id]
    assert deleted == 1


async def test_a_row_id_wins_over_a_key_on_a_keyless_collection(user_id: str):
    written = await db.write_rows(
        user_id, "Leads", [{"name": "Brightline"}], writer=INTAKE, organization_id=ORG
    )
    row_id = written.rows[0].id

    read = await db.get_row(
        user_id, "Leads", key="unused", row_id=row_id, organization_id=ORG
    )
    updated = await db.update_row(
        user_id,
        "Leads",
        {"stage": "won"},
        writer=INTAKE,
        key="unused",
        row_id=row_id,
        organization_id=ORG,
    )

    assert read is not None and read.id == row_id
    assert updated.values == {"name": "Brightline", "stage": "won"}


async def test_an_integer_filter_matches_text_and_long_ids(user_id: str):
    await db.create_collection(
        user_id,
        "Orders",
        [
            FieldSpec(name="invoice_no", type=FieldType.TEXT),
            FieldSpec(name="order_id", type=FieldType.NUMBER),
        ],
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Orders",
        [
            {"invoice_no": "1042", "order_id": 9007199254740993},
            {"invoice_no": "1043", "order_id": 9007199254740992},
        ],
        writer=INTAKE,
        organization_id=ORG,
    )

    async def matching(field: str, value: int) -> list[str]:
        query = RowQuery.model_validate_json(
            f'{{"conditions":[{{"field":"{field}","op":"is","value":{value}}}]}}'
        )
        page = await db.query_rows(user_id, "Orders", query, organization_id=ORG)
        return [r.values["invoice_no"] for r in page.rows]

    assert await matching("invoice_no", 1042) == ["1042"]
    assert await matching("order_id", 9007199254740993) == ["1042"]


KEYABLE = {
    FieldType.TEXT,
    FieldType.NUMBER,
    FieldType.URL,
    FieldType.EMAIL,
    FieldType.PHONE,
}


@pytest.mark.parametrize("kind", list(FieldType), ids=[t.value for t in FieldType])
async def test_only_text_and_number_fields_can_be_the_key(
    user_id: str, kind: FieldType
):
    link = kind is FieldType.LINK
    if link:
        await db.create_collection(
            user_id,
            "Places",
            [FieldSpec(name="place", type=FieldType.TEXT)],
            writer=OWNER,
            organization_id=ORG,
        )
    fields = [
        FieldSpec(name="name", type=FieldType.TEXT),
        FieldSpec(name="Due", type=kind, target="Places" if link else None),
    ]

    async def key_at_create() -> str | None:
        made = await db.create_collection(
            user_id,
            "Keyed at create",
            fields,
            key_field="due",
            writer=OWNER,
            organization_id=ORG,
        )
        return made.key_field

    async def key_changed() -> str | None:
        await db.create_collection(
            user_id,
            "Rekeyed",
            fields,
            key_field="name",
            writer=OWNER,
            organization_id=ORG,
        )
        changed = await db.change_schema(
            user_id,
            "Rekeyed",
            SchemaChange(key_field="due"),
            writer=OWNER,
            organization_id=ORG,
        )
        return changed.key_field

    for keyed in (key_at_create, key_changed):
        if kind in KEYABLE:
            assert await keyed() == "Due"
            continue
        with pytest.raises(CollectionError) as refused:
            await keyed()
        assert "'Due' is a" in str(refused.value)
        assert "which can't be the key; key by a text field instead" in str(
            refused.value
        )
        if kind is FieldType.DATE:
            assert "like 2026-12-14" in str(refused.value)
    if kind not in KEYABLE:
        assert (
            await db.get_collection(user_id, "Keyed at create", organization_id=ORG)
            is None
        )
        rekeyed = await db.get_collection(user_id, "Rekeyed", organization_id=ORG)
        assert rekeyed is not None and rekeyed.key_field == "name"


async def test_a_url_email_or_phone_field_is_searched_and_matched_as_text(
    user_id: str,
):
    await db.create_collection(
        user_id,
        "Suppliers",
        [
            FieldSpec(name="name", type=FieldType.TEXT),
            FieldSpec(name="site", type=FieldType.URL),
            FieldSpec(name="email", type=FieldType.EMAIL),
            FieldSpec(name="phone", type=FieldType.PHONE),
        ],
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Suppliers",
        [
            {
                "name": "Harbour Pallets",
                "site": "https://harbour.example",
                "email": "ap@harbour.example",
                "phone": "+31 20 555 0134",
            },
            {
                "name": "Nordkai Customs",
                "site": "https://nordkai.example",
                "email": "desk@nordkai.example",
                "phone": "(040) 555-0199",
            },
        ],
        writer=INTAKE,
        organization_id=ORG,
    )

    async def names(query: RowQuery) -> list[str]:
        page = await db.query_rows(user_id, "Suppliers", query, organization_id=ORG)
        return [r.values["name"] for r in page.rows]

    def where(field: str, op: Any, value: str) -> RowQuery:
        return RowQuery(conditions=[Condition(field=field, op=op, value=value)])

    assert await names(RowQuery(search="555-0199")) == ["Nordkai Customs"]
    assert await names(RowQuery(search="nordkai.example")) == ["Nordkai Customs"]
    assert await names(where("phone", "contains", "0134")) == ["Harbour Pallets"]
    assert await names(where("site", "contains", "harbour")) == ["Harbour Pallets"]
    assert await names(where("phone", "is", "+31 20 555 0134")) == ["Harbour Pallets"]
    assert await names(RowQuery(sort=Sort(field="phone"))) == [
        "Nordkai Customs",
        "Harbour Pallets",
    ]
    with pytest.raises(CollectionError, match="compares numbers and dates"):
        await names(where("phone", "gt", "0"))
    with pytest.raises(CollectionError, match="not a phone number"):
        await names(where("phone", "is", "call me"))
