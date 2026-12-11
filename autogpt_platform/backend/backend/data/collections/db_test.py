"""The collection store against a real Postgres: writes, the who-wins rule,
concurrency, limits, ownership and query safety."""

import asyncio
import uuid
from typing import Any

import pytest
from prisma.models import CollectionRow

from backend.api.model import CreateGraph
from backend.data.user import get_or_create_user
from backend.usecases.sample import create_test_graph
from backend.util.test import SpinTestServer

from . import db, limits
from .model import (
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
    )
    return created.id


async def _upsert(user_id: str, values: dict[str, Any], **kw: Any) -> WriteResult:
    return await db.write_rows(
        user_id, "Invoices", [values], writer=INTAKE, match_on_key=True, **kw
    )


async def test_an_hourly_rerun_leaves_a_hand_corrected_amount_alone(user_id: str):
    collection = await _invoices(user_id)
    first = await _upsert(user_id, {"invoice_no": "INV-7", "amount": "3400.00"})
    row = first.rows[0]
    await db.edit_row(
        user_id, collection, row.id, {"amount": 340}, based_on=row.revision
    )

    again = await _upsert(
        user_id,
        {"invoice_no": "INV-7", "supplier": "Lumen Forklift Lease", "amount": 3400},
    )

    stored = await db.get_row(user_id, "invoices", key="INV-7")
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
        user_id, collection, row.id, {"amount": 340}, based_on=row.revision
    )

    held = await _upsert(user_id, {"invoice_no": "INV-8", "amount": 3500})
    accepted = await db.accept_pending_values(
        user_id, collection, row.id, ["amount"], based_on=held.rows[0].revision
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
            user_id, collection, row.id, {"amount": 12}, based_on=row.revision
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
        )

    page = await db.query_rows(user_id, "Invoices", RowQuery())
    assert page.total == 0


async def test_a_first_write_creates_the_collection_with_inferred_fields(user_id: str):
    result = await db.write_rows(
        user_id,
        "Follow-ups",
        [{"what": "Send Brightline the quote", "due": "2026-11-27", "done": False}],
        writer="otto",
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
            user_id, "Invoice  ledger", [{"supplier": supplier}], writer=INTAKE
        )

    assert [c.name for c in await db.list_collections(user_id)] == ["Invoice ledger"]
    assert (await db.query_rows(user_id, "invoice   LEDGER", RowQuery())).total == 2


async def test_a_retried_keyless_add_writes_once(user_id: str):
    for _ in range(2):
        await db.write_rows(
            user_id,
            "Competitor changes",
            [{"competitor": "Slotwise", "change": "raised its team plan"}],
            writer=INTAKE,
            write_id="node-exec-1",
        )

    page = await db.query_rows(user_id, "Competitor changes", RowQuery())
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

    page = await db.query_rows(user_id, "Invoices", RowQuery())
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
    assert (await db.query_rows(user_id, "Invoices", RowQuery())).total == 2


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
            db.write_rows(user_id, "Leads", [{"name": "Brightline"}], writer=INTAKE),
            db.write_rows(user_id, "Leads", [{"name": "Oko Studio"}], writer=INTAKE),
        ),
        timeout=60,
    )

    page = await db.query_rows(user_id, "Leads", RowQuery())
    assert sorted(r.values["name"] for r in page.rows) == ["Brightline", "Oko Studio"]
    assert [c.name for c in await db.list_collections(user_id)] == ["Leads"]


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
            user_id, collection, [{"invoice_no": "INV-2"}], writer=INTAKE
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
    )
    await db.write_rows(user_id, "Tasks", [{"task": "Plan"}], writer=INTAKE)

    # "Build" fits as the second row, so "Ship" would be a third.
    with pytest.raises(CollectionError, match=refusal):
        await db.write_rows(
            user_id,
            "Tasks",
            [{"task": "Ship", "after": "Build"}],
            writer=INTAKE,
            create_missing_links=True,
        )
    assert (await db.query_rows(user_id, "Tasks", RowQuery())).total == 1


async def test_an_oversized_row_is_refused(user_id: str):
    with pytest.raises(CollectionError, match="at most 8 KB"):
        await db.write_rows(
            user_id,
            "Notes",
            [{f"part{i}": "x" * 1_900 for i in range(5)}],
            writer=INTAKE,
        )


async def test_another_users_collection_answers_as_missing(user_id: str):
    collection = await _invoices(user_id)
    await _upsert(user_id, {"invoice_no": "INV-1", "amount": 5})
    stranger = await _user()

    assert await db.get_collection(stranger, collection) is None
    assert await db.get_collection(stranger, "Invoices") is None
    for call in (
        db.query_rows(stranger, collection, RowQuery()),
        db.get_row(stranger, "Invoices", key="INV-1"),
        db.aggregate_rows(stranger, collection, [Aggregate(op="count")]),
        db.edit_row(stranger, collection, "x", {"amount": 1}, based_on=1),
        db.update_row(stranger, "Invoices", {"amount": 1}, writer=INTAKE, key="INV-1"),
    ):
        with pytest.raises(CollectionNotFoundError):
            await call
    assert await db.delete_collection(stranger, collection) is False
    # Writing to a name the stranger lacks makes them their own collection.
    theirs = await db.write_rows(stranger, "Invoices", [{"x": 1}], writer=INTAKE)
    assert theirs.collection.id != collection
    assert (await db.get_row(user_id, "Invoices", key="INV-1")) is not None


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
    )

    found = await db.query_rows(
        user_id,
        "Odd",
        RowQuery(
            conditions=[Condition(field=name, op="is", value=text)],
            search=text,
            sort=Sort(field=name, direction="desc"),
        ),
    )
    total = await db.aggregate_rows(
        user_id,
        "Odd",
        [Aggregate(op="sum", field="n")],
        [Condition(field=name, op="contains", value=text)],
    )

    assert [row.values["n"] for row in found.rows] == [1]
    assert total == [1.0]
    assert (await db.query_rows(user_id, "Odd", RowQuery())).total == 2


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
    )
    harbour = await db.query_rows(user_id, "Invoices", RowQuery(search="harbour"))
    review = await db.query_rows(
        user_id, "Invoices", RowQuery(chips={"status": ["needs review"]})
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
        await db.change_schema(user_id, collection, SchemaChange(key_field="supplier"))
    changed = await db.change_schema(
        user_id,
        collection,
        SchemaChange(
            rename="Supplier invoices",
            remove_fields=["supplier"],
            add_fields=[FieldSpec(name="received", type=FieldType.DATE)],
            key_field="amount",
        ),
    )

    assert changed.name == "Supplier invoices"
    assert [f.name for f in changed.fields] == [
        "invoice_no",
        "amount",
        "status",
        "received",
    ]
    row = await db.get_row(user_id, "supplier invoices", key="6")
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
    )
    added = await _upsert(user_id, {"invoice_no": "INV-1", "amount": 7})

    assert added.added == 1
    page = await db.query_rows(user_id, "Invoices", RowQuery())
    assert sorted(r.key or "" for r in page.rows) == ["", "INV-1"]


async def test_a_rename_to_only_spaces_is_refused(user_id: str):
    await _invoices(user_id)

    with pytest.raises(CollectionError, match="1 to 80 characters"):
        await db.change_schema(user_id, "Invoices", SchemaChange(rename="   "))

    assert await db.get_collection(user_id, "Invoices") is not None


async def test_only_the_users_own_workflows_count_as_made_by_them(
    user_id: str, server: SpinTestServer
):
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=create_test_graph()), user_id
    )

    assert await db.graph_created_by(user_id, graph.id) is True
    assert await db.graph_created_by(await _user(), graph.id) is False


async def test_a_held_value_names_its_workflow_and_keep_mine_declines_it(
    user_id: str, server: SpinTestServer
):
    graph = await server.agent_server.test_create_graph(
        CreateGraph(graph=create_test_graph()), user_id
    )
    intake = workflow_writer(graph.id)
    collection = await _invoices(user_id)
    row = (await _upsert(user_id, {"invoice_no": "INV-3", "amount": 3400})).rows[0]
    await db.edit_row(user_id, collection, row.id, {"amount": 340}, based_on=1)
    await db.update_row(
        user_id, "Invoices", {"amount": 3700}, writer=intake, key="INV-3"
    )

    held = await db.get_row(user_id, collection, key="INV-3")
    assert held is not None and held.pending == {"amount": 3700}
    where = held.pending_from["amount"]
    assert (where.writer, where.writer_name) == (intake, graph.name)
    with pytest.raises(StaleRowError):
        await db.keep_pending_values(
            user_id, collection, row.id, ["amount"], based_on=held.revision - 1
        )
    kept = await db.keep_pending_values(
        user_id, collection, row.id, ["amount"], based_on=held.revision
    )
    assert (kept.values["amount"], kept.pending, kept.pending_from) == (340, {}, {})
    assert kept.revision == held.revision + 1

    again = await db.update_row(
        user_id, "Invoices", {"amount": 3700}, writer=intake, key="INV-3"
    )
    assert again.pending == {} and again.revision == kept.revision
    newer = await db.update_row(
        user_id, "Invoices", {"amount": 3900}, writer=intake, key="INV-3"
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
        row = await db.get_row(user_id, collection, key=key)
        assert row is not None
        await db.edit_row(user_id, collection, row.id, edit, based_on=row.revision)
    await _upsert(user_id, {"invoice_no": "B", "amount": 5})
    await _upsert(user_id, {"invoice_no": "C", "amount": None, "status": "Paid"})

    everything = await db.query_rows(user_id, collection, RowQuery())
    waiting = await db.query_rows(user_id, collection, RowQuery(waiting_only=True))
    oko = await db.query_rows(
        user_id, collection, RowQuery(search="Oko", waiting_only=True)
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
    await db.edit_row(user_id, collection, row.id, {"amount": 2}, based_on=1)
    await _upsert(user_id, {"invoice_no": "INV-4", "amount": 3})

    await db.change_schema(user_id, collection, SchemaChange(remove_fields=["amount"]))

    stored = await CollectionRow.prisma().find_unique(where={"id": row.id})
    assert stored is not None
    assert (stored.pending, stored.pendingFrom) == ({}, {})
    page = await db.query_rows(user_id, collection, RowQuery(waiting_only=True))
    assert (page.total, page.waiting) == (0, 0)


async def test_renaming_a_field_moves_its_held_value_and_where_it_came_from(
    user_id: str,
):
    collection = await _invoices(user_id)
    row = (await _upsert(user_id, {"invoice_no": "INV-5", "amount": 1})).rows[0]
    await db.edit_row(user_id, collection, row.id, {"amount": 2}, based_on=1)
    await _upsert(user_id, {"invoice_no": "INV-5", "amount": 3})

    await db.change_schema(
        user_id,
        collection,
        SchemaChange(rename_fields=[FieldRename(field="amount", to="total")]),
    )

    after = await db.get_row(user_id, collection, key="INV-5")
    assert after is not None
    assert after.pending == {"total": 3}
    assert after.pending_from["total"].writer == INTAKE
