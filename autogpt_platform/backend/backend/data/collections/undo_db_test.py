"""Taking back writes against a real Postgres: one change put back while its
cells hold what it wrote, a run's rows undone where nothing changed them
since, and the collection's history listed newest first by writer."""

import uuid
from datetime import timedelta
from typing import Any

import pytest
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    CollectionDeletedRow,
    CollectionRow,
    CollectionRowChange,
)

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db, history, undo
from .model import (
    OTTO,
    OWNER,
    CollectionError,
    FieldSpec,
    FieldType,
    expert_writer,
    workflow_writer,
)
from .schema import FieldRename, SchemaChange, TypeChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

TEXT, NUMBER, LINK = FieldType.TEXT, FieldType.NUMBER, FieldType.LINK


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"undo-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    return user.id


@pytest.fixture
async def graph(user_id: str) -> str:
    created = await AgentGraph.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "version": 1,
            "userId": user_id,
            "name": "Ledger sync",
        }
    )
    return created.id


@pytest.fixture
async def deals(user_id: str, graph: str) -> str:
    await db.create_collection(
        user_id,
        "Companies",
        [FieldSpec(name="domain", type=TEXT)],
        key_field="domain",
        writer=OWNER,
        organization_id=ORG,
    )
    created = await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=TEXT),
            FieldSpec(name="amount", type=NUMBER),
            FieldSpec(name="memo", type=TEXT),
            FieldSpec(name="company", type=LINK, target="Companies"),
            FieldSpec(name="weighted", type=NUMBER, formula="amount * 2"),
        ],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Companies",
        [{"domain": "tidewell.com"}, {"domain": "oko.studio"}],
        writer=workflow_writer(graph),
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Deals",
        [
            {"deal": "Annual", "amount": 3400, "company": "tidewell.com"},
            {"deal": "Pilot", "amount": 90},
            {"deal": "Renewal", "amount": 500},
        ],
        writer=workflow_writer(graph),
        organization_id=ORG,
    )
    return created.id


async def test_a_change_is_put_back_while_its_cells_hold_what_it_wrote(
    user_id: str, deals: str, graph: str
):
    await db.update_row(
        user_id,
        "Deals",
        {"amount": 340, "memo": "Typo?", "company": "oko.studio"},
        writer=workflow_writer(graph),
        key="Annual",
        organization_id=ORG,
    )
    row = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert row is not None
    await db.edit_row(
        user_id,
        deals,
        row.id,
        {"memo": "Checked"},
        based_on=row.revision,
        organization_id=ORG,
    )
    (_edit, change, *_) = await db.row_history(
        user_id, deals, row.id, organization_id=ORG
    )

    put = await db.put_back_change(user_id, deals, change.id, organization_id=ORG)

    tidewell = await db.get_row(
        user_id, "Companies", key="tidewell.com", organization_id=ORG
    )
    assert tidewell is not None
    assert (put.put_back, put.skipped) == (["amount", "company"], ["memo"])
    assert put.row.values["amount"] == 3400 and put.row.values["weighted"] == 6800
    assert put.row.values["company"] == tidewell.id
    assert put.row.values["memo"] == "Checked"
    assert set(put.row.manual_fields) == {"amount", "company", "memo"}
    (latest, *_) = await db.row_history(user_id, deals, row.id, organization_id=ORG)
    assert (latest.kind, latest.writer) == ("put_back", "user")
    with pytest.raises(CollectionError, match="changed since"):
        await db.put_back_change(user_id, deals, change.id, organization_id=ORG)


@pytest.mark.parametrize("gone_by", ["a delete", "its field linking elsewhere"])
async def test_a_put_back_skips_a_link_to_a_row_that_is_gone(
    user_id: str, deals: str, graph: str, gone_by: str
):
    await db.update_row(
        user_id,
        "Deals",
        {"company": None},
        writer=workflow_writer(graph),
        key="Annual",
        organization_id=ORG,
    )
    row = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert row is not None
    (change, *_) = await db.row_history(user_id, deals, row.id, organization_id=ORG)
    if gone_by == "a delete":
        await db.delete_rows(
            user_id,
            "Companies",
            keys=["tidewell.com"],
            writer=OTTO,
            organization_id=ORG,
        )
    else:
        vendor = FieldSpec(name="vendor", type=TEXT)
        await db.create_collection(
            user_id, "Vendors", [vendor], "vendor", writer=OWNER, organization_id=ORG
        )
        company = FieldSpec(name="company", type=LINK, target="Vendors")
        await db.change_schema(
            user_id,
            "Deals",
            SchemaChange(remove_fields=["company"], add_fields=[company]),
            writer=OWNER,
            organization_id=ORG,
        )

    with pytest.raises(CollectionError, match="were deleted"):
        await db.put_back_change(user_id, deals, change.id, organization_id=ORG)


async def test_undoing_a_run_takes_back_each_row_nothing_changed_since(
    user_id: str, deals: str, graph: str
):
    run = await _run(user_id, graph)
    writer = workflow_writer(graph)
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Upsell"}, {"deal": "Trial"}],
        writer=writer,
        run=run,
        organization_id=ORG,
    )
    await db.delete_rows(
        user_id, "Deals", keys=["Trial"], writer=writer, run=run, organization_id=ORG
    )
    await db.update_row(
        user_id,
        "Deals",
        {"amount": 1},
        writer=writer,
        key="Annual",
        run=run,
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        "Deals",
        {"amount": 2},
        writer=writer,
        key="Pilot",
        run=run,
        organization_id=ORG,
    )
    await db.delete_rows(
        user_id, "Deals", keys=["Renewal"], writer=writer, run=run, organization_id=ORG
    )
    pilot = await db.get_row(user_id, "Deals", key="Pilot", organization_id=ORG)
    assert pilot is not None
    await db.edit_row(
        user_id,
        deals,
        pilot.id,
        {"memo": "Mine"},
        based_on=pilot.revision,
        organization_id=ORG,
    )

    listed = await db.run_writes(user_id, run)
    assert (listed.total, listed.undoable) == (5, 3)
    assert {(w.row_title, w.did, w.undoable, w.row_gone) for w in listed.rows} == {
        ("Upsell", "added", True, False),
        ("Trial", "added", False, True),
        ("Annual", "changed", True, False),
        ("Pilot", "changed", False, False),
        ("Renewal", "deleted", True, True),
    }

    undone = await db.undo_run(user_id, run, organization_id=ORG)

    assert (undone.deleted, undone.put_back, undone.restored, undone.skipped) == (
        1,
        1,
        1,
        1,
    )
    assert await db.get_row(user_id, "Deals", key="Upsell", organization_id=ORG) is None
    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None
    assert annual.values["amount"] == 3400 and "amount" not in annual.manual_fields
    renewal = await db.get_row(user_id, "Deals", key="Renewal", organization_id=ORG)
    assert renewal is not None and renewal.values["amount"] == 500
    assert (
        await db.get_row(user_id, "Deals", key="Pilot", organization_id=ORG)
    ).values["amount"] == 2
    for title in ("Upsell", "Trial"):
        assert (
            await CollectionDeletedRow.prisma().count(
                where={"collectionId": deals, "rowTitle": title}
            )
            == 1
        )
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual", "amount": 1}],
        writer=writer,
        match_on_key=True,
        organization_id=ORG,
    )
    again = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert again is not None and again.values["amount"] == 1


async def test_undo_skips_a_row_whose_old_key_another_row_has_taken_since(
    user_id: str, deals: str, graph: str
):
    run = await _run(user_id, graph)
    writer = workflow_writer(graph)
    await db.update_row(
        user_id,
        "Deals",
        {"deal": "Renewal 2"},
        writer=writer,
        key="Renewal",
        run=run,
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        "Deals",
        {"amount": 1},
        writer=writer,
        key="Annual",
        run=run,
        organization_id=ORG,
    )
    await db.add_row(user_id, "Deals", {"deal": "Renewal"}, organization_id=ORG)

    undone = await db.undo_run(user_id, run, organization_id=ORG)

    assert (undone.put_back, undone.skipped) == (1, 1)
    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None and annual.values["amount"] == 3400
    assert (
        await db.get_row(user_id, "Deals", key="Renewal 2", organization_id=ORG)
        is not None
    )


@pytest.mark.parametrize("held, renamed", [(1, False), (1, True), (None, False)])
async def test_undoing_a_run_drops_the_value_it_held_and_where_it_came_from(
    user_id: str, deals: str, graph: str, held: int | None, renamed: bool
):
    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None
    await db.edit_row(
        user_id,
        deals,
        annual.id,
        {"amount": 3300},
        based_on=annual.revision,
        organization_id=ORG,
    )
    run = await _run(user_id, graph)
    # A held empty value the run's next write lets go leaves nothing to take back.
    for amount in [held] if held else [held, 3300]:
        await db.update_row(
            user_id,
            "Deals",
            {"amount": amount},
            writer=workflow_writer(graph),
            key="Annual",
            run=run,
            organization_id=ORG,
        )
    if renamed:
        await db.change_schema(
            user_id,
            "Deals",
            SchemaChange(rename_fields=[FieldRename(field="amount", to="total")]),
            writer=OWNER,
            organization_id=ORG,
        )

    before = await CollectionRow.prisma().find_unique(where={"id": annual.id})

    undone = await db.undo_run(user_id, run, organization_id=ORG)

    stored = await CollectionRow.prisma().find_unique(where={"id": annual.id})
    assert before is not None and stored is not None
    assert (stored.pending, stored.pendingFrom) == ({}, {})
    assert undone.put_back == (held is not None)
    assert (stored.revision == before.revision) == (held is None)


async def test_a_run_of_someone_else_lists_and_undoes_nothing(
    user_id: str, deals: str, graph: str
):
    run = await _run(user_id, graph)
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Upsell"}],
        writer=workflow_writer(graph),
        run=run,
        organization_id=ORG,
    )
    stranger = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"s-{uuid.uuid4().hex[:6]}@example.com"}
    )

    assert (await db.run_writes(stranger.id, run)).total == 0
    assert (await db.undo_run(stranger.id, run, organization_id=ORG)).deleted == 0
    assert (
        await db.get_row(user_id, "Deals", key="Upsell", organization_id=ORG)
        is not None
    )


async def test_the_history_lists_newest_first_by_writer_with_what_can_be_undone(
    user_id: str, deals: str, graph: str
):
    expert = expert_writer("exp-1")
    await db.update_row(
        user_id,
        "Deals",
        {"memo": "From Otto"},
        writer=OTTO,
        key="Pilot",
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        "Deals",
        {"memo": "Expert"},
        writer=expert,
        key="Annual",
        organization_id=ORG,
    )
    await db.delete_rows(
        user_id, "Deals", keys=["Renewal"], writer=OTTO, organization_id=ORG
    )

    everything = await db.collection_history(user_id, deals, organization_id=ORG)
    by_otto = await db.collection_history(
        user_id, deals, writer="otto", organization_id=ORG
    )
    by_workflows = await db.collection_history(
        user_id, deals, writer="workflow", organization_id=ORG
    )
    first = await db.collection_history(user_id, deals, limit=2, organization_id=ORG)
    rest = await db.collection_history(
        user_id, deals, cursor=first.next_cursor, organization_id=ORG
    )

    assert [(c.kind, c.row_title) for c in everything.changes[:3]] == [
        ("deleted", "Renewal"),
        ("changed", "Annual"),
        ("changed", "Pilot"),
    ]
    deleted, expert_change, otto_change = everything.changes[:3]
    assert deleted.restorable and not otto_change.restorable
    assert deleted.row_gone and not expert_change.row_gone
    renewal = [c for c in everything.changes if c.row_title == "Renewal"]
    assert all(c.row_gone for c in renewal) and len(renewal) == 2
    assert expert_change.can_put_back == ["memo"]
    assert {c.writer for c in by_otto.changes} == {OTTO}
    assert {c.kind for c in by_workflows.changes} == {"created"}
    assert [c.id for c in first.changes + rest.changes] == [
        c.id for c in everything.changes
    ]
    assert [(w.writer, w.label) for w in everything.writers] == [
        ("otto", "Otto"),
        (expert, "Your expert"),
        (workflow_writer(graph), "Ledger sync"),
    ]


async def test_a_put_back_refuses_a_change_it_cannot_take_back(
    user_id: str, deals: str
):
    row = await db.get_row(user_id, "Deals", key="Pilot", organization_id=ORG)
    assert row is not None
    (created,) = await db.row_history(user_id, deals, row.id, organization_id=ORG)

    with pytest.raises(CollectionError, match="Only a change"):
        await db.put_back_change(user_id, deals, created.id, organization_id=ORG)


async def test_a_change_to_a_field_renamed_since_is_put_back_under_its_new_name(
    user_id: str, deals: str, graph: str
):
    await db.update_row(
        user_id,
        "Deals",
        {"memo": "Typo?"},
        writer=workflow_writer(graph),
        key="Annual",
        organization_id=ORG,
    )
    row = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert row is not None
    (change, *_) = await db.row_history(user_id, deals, row.id, organization_id=ORG)
    await db.change_schema(
        user_id,
        "Deals",
        SchemaChange(rename_fields=[FieldRename(field="memo", to="note")]),
        writer=OWNER,
        organization_id=ORG,
    )

    put = await db.put_back_change(user_id, deals, change.id, organization_id=ORG)

    assert (put.put_back, put.skipped) == (["note"], [])
    assert put.row.values.get("note") is None


async def test_a_put_back_refuses_a_value_its_field_no_longer_takes(
    user_id: str, deals: str, graph: str
):
    writer = workflow_writer(graph)
    await db.update_row(
        user_id,
        "Deals",
        {"memo": "n/a"},
        writer=writer,
        key="Annual",
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        "Deals",
        {"memo": None},
        writer=writer,
        key="Annual",
        organization_id=ORG,
    )
    row = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert row is not None
    (cleared, *_) = await db.row_history(user_id, deals, row.id, organization_id=ORG)
    await db.change_schema(
        user_id,
        "Deals",
        SchemaChange(change_types=[TypeChange(field="memo", type=NUMBER)]),
        writer=OWNER,
        organization_id=ORG,
    )

    with pytest.raises(CollectionError, match="no longer fits"):
        await db.put_back_change(user_id, deals, cleared.id, organization_id=ORG)
    stored = await CollectionRow.prisma().find_unique(where={"id": row.id})
    assert stored is not None and dict(stored.data).get("memo") is None


@pytest.mark.parametrize("edited_after", [False, True])
async def test_undo_puts_back_a_runs_first_value_when_two_writes_share_a_moment(
    user_id: str, deals: str, graph: str, edited_after: bool
):
    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None
    await db.edit_row(
        user_id,
        deals,
        annual.id,
        {"memo": "Mine"},
        based_on=annual.revision,
        organization_id=ORG,
    )
    (mine, *_) = await db.row_history(user_id, deals, annual.id, organization_id=ORG)
    run = await _run(user_id, graph)
    for amount in (1, 2):
        await db.update_row(
            user_id,
            "Deals",
            {"amount": amount},
            writer=workflow_writer(graph),
            key="Annual",
            run=run,
            organization_id=ORG,
        )
    first, second = await CollectionRowChange.prisma().find_many(
        where={"runId": run}, order={"seq": "asc"}
    )
    # One moment for both, and ids that sort the later write first.
    await CollectionRowChange.prisma().update(
        where={"id": second.id},
        data={"id": "0" + str(uuid.uuid4())[1:], "at": first.at},
    )
    await CollectionRowChange.prisma().update(
        where={"id": first.id}, data={"id": "f" + str(uuid.uuid4())[1:]}
    )
    # An edit written before the run, of that same moment, is no change since it.
    await CollectionRowChange.prisma().update(
        where={"id": mine.id}, data={"at": first.at}
    )
    if edited_after:
        # One written after it is, whenever its transaction began.
        now = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
        assert now is not None
        await db.edit_row(
            user_id,
            deals,
            now.id,
            {"memo": "Later"},
            based_on=now.revision,
            organization_id=ORG,
        )
        (later, *_) = await db.row_history(user_id, deals, now.id, organization_id=ORG)
        await CollectionRowChange.prisma().update(
            where={"id": later.id}, data={"at": first.at - timedelta(seconds=1)}
        )

    await db.undo_run(user_id, run, organization_id=ORG)

    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None
    assert annual.values["amount"] == (2 if edited_after else 3400)


async def test_a_row_whose_history_lost_the_runs_first_change_is_left_as_it_is(
    user_id: str, deals: str, graph: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(history, "MAX_CHANGES_PER_ROW", 3)
    monkeypatch.setattr(undo, "MAX_CHANGES_PER_ROW", 3)
    run = await _run(user_id, graph)
    for amount in (1, 2, 3, 4):
        await db.update_row(
            user_id,
            "Deals",
            {"amount": amount},
            writer=workflow_writer(graph),
            key="Annual",
            run=run,
            organization_id=ORG,
        )

    listed = await db.run_writes(user_id, run)
    undone = await db.undo_run(user_id, run, organization_id=ORG)

    assert [(w.row_title, w.undoable) for w in listed.rows] == [("Annual", False)]
    assert (undone.put_back, undone.skipped) == (0, 1)
    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None and annual.values["amount"] == 4


async def test_an_edit_that_lands_as_an_undo_starts_keeps_its_row(
    user_id: str, deals: str, graph: str, monkeypatch: pytest.MonkeyPatch
):
    run = await _run(user_id, graph)
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Upsell"}],
        writer=workflow_writer(graph),
        run=run,
        organization_id=ORG,
    )
    upsell = await db.get_row(user_id, "Deals", key="Upsell", organization_id=ORG)
    assert upsell is not None
    collections = undo.run_collections

    async def then_an_edit(tx: Any, user: str, run_id: str) -> set[str]:
        found = await collections(tx, user, run_id)
        await db.edit_row(
            user,
            deals,
            upsell.id,
            {"memo": "Mine"},
            based_on=upsell.revision,
            organization_id=ORG,
        )
        return found

    monkeypatch.setattr(undo, "run_collections", then_an_edit)

    undone = await db.undo_run(user_id, run, organization_id=ORG)

    assert (undone.deleted, undone.skipped) == (0, 1)
    kept = await db.get_row(user_id, "Deals", key="Upsell", organization_id=ORG)
    assert kept is not None and kept.values["memo"] == "Mine"


async def test_undo_leaves_a_row_it_added_once_the_owner_adds_rows_under_it(
    user_id: str, graph: str
):
    await db.create_collection(
        user_id,
        "Invoices",
        [FieldSpec(name="invoice", type=TEXT)],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.create_collection(
        user_id,
        "Lines",
        [
            FieldSpec(name="line", type=TEXT),
            FieldSpec(name="invoice", type=LINK, target="Invoices", owns=True),
        ],
        key_field="line",
        writer=OWNER,
        organization_id=ORG,
    )
    run = await _run(user_id, graph)
    writer = workflow_writer(graph)
    await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": "INV-9"}, {"invoice": "INV-10"}],
        writer=writer,
        run=run,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Lines",
        [{"line": "Customs", "invoice": "INV-10"}],
        writer=writer,
        run=run,
        organization_id=ORG,
    )
    await db.add_row(
        user_id, "Lines", {"line": "Freight", "invoice": "INV-9"}, organization_id=ORG
    )

    undone = await db.undo_run(user_id, run, organization_id=ORG)

    assert (undone.deleted, undone.skipped) == (2, 1)
    assert (
        await db.get_row(user_id, "Invoices", key="INV-9", organization_id=ORG)
        is not None
    )
    assert (
        await db.get_row(user_id, "Lines", key="Freight", organization_id=ORG)
        is not None
    )
    assert (
        await db.get_row(user_id, "Invoices", key="INV-10", organization_id=ORG) is None
    )
    assert (
        await db.get_row(user_id, "Lines", key="Customs", organization_id=ORG) is None
    )


@pytest.mark.parametrize("line_writes, line_back", [([20], 10), ([20, 21, 22], 22)])
async def test_undo_restores_a_row_the_run_changed_then_deleted_as_it_was(
    user_id: str,
    deals: str,
    graph: str,
    monkeypatch: pytest.MonkeyPatch,
    line_writes: list[int],
    line_back: int,
):
    # Three records a row, so three writes to the line lose its value from before.
    monkeypatch.setattr(history, "MAX_CHANGES_PER_ROW", 3)
    monkeypatch.setattr(undo, "MAX_CHANGES_PER_ROW", 3)
    await db.create_collection(
        user_id,
        "Lines",
        [
            FieldSpec(name="line", type=TEXT),
            FieldSpec(name="deal", type=LINK, target="Deals", owns=True),
            FieldSpec(name="amount", type=NUMBER),
        ],
        key_field="line",
        writer=OWNER,
        organization_id=ORG,
    )
    writer = workflow_writer(graph)
    await db.write_rows(
        user_id,
        "Lines",
        [{"line": "Customs", "deal": "Renewal", "amount": 10}],
        writer=writer,
        organization_id=ORG,
    )
    run = await _run(user_id, graph)
    for amount in line_writes:
        await db.update_row(
            user_id,
            "Lines",
            {"amount": amount},
            writer=writer,
            key="Customs",
            run=run,
            organization_id=ORG,
        )
    await db.update_row(
        user_id,
        "Deals",
        {"amount": 600},
        writer=writer,
        key="Renewal",
        run=run,
        organization_id=ORG,
    )
    await db.delete_rows(
        user_id,
        "Deals",
        keys=["Renewal"],
        with_children=True,
        writer=writer,
        run=run,
        organization_id=ORG,
    )

    undone = await db.undo_run(user_id, run, organization_id=ORG)

    assert (undone.restored, undone.put_back, undone.skipped) == (2, 0, 0)
    renewal = await db.get_row(user_id, "Deals", key="Renewal", organization_id=ORG)
    assert renewal is not None and renewal.values["amount"] == 500
    customs = await db.get_row(user_id, "Lines", key="Customs", organization_id=ORG)
    assert customs is not None and customs.values["amount"] == line_back


@pytest.mark.parametrize(
    "steps, back_to",
    [
        ([("move", "oko.studio"), ("otto", "tidewell.com")], "oko.studio"),
        ([("move", "oko.studio"), ("run", "tidewell.com")], "tidewell.com"),
        ([("move", "oko.studio"), ("run", "oko.studio")], "tidewell.com"),
        (
            [("move", "oko.studio"), ("run", "Annual"), ("run", "tidewell.com")],
            "tidewell.com",
        ),
        ([("run", "Annual"), ("run", "tidewell.com")], "tidewell.com"),
        ([("run", "tidewell.com"), ("run", "Annual")], "tidewell.com"),
    ],
)
async def test_undo_links_back_to_a_row_the_run_deleted_but_not_one_deleted_since(
    user_id: str,
    deals: str,
    graph: str,
    steps: list[tuple[str, str]],
    back_to: str,
):
    run = await _run(user_id, graph)
    writer = workflow_writer(graph)
    for did, key in steps:
        if did == "move":
            await db.update_row(
                user_id,
                "Deals",
                {"company": key, "amount": 1},
                writer=writer,
                key="Annual",
                run=run,
                organization_id=ORG,
            )
            continue
        await db.delete_rows(
            user_id,
            "Deals" if key == "Annual" else "Companies",
            keys=[key],
            writer=writer if did == "run" else OTTO,
            run=run if did == "run" else None,
            organization_id=ORG,
        )

    undone = await db.undo_run(user_id, run, organization_id=ORG)

    company = await db.get_row(user_id, "Companies", key=back_to, organization_id=ORG)
    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert company is not None and annual is not None and undone.skipped == 0
    assert (annual.values["company"], annual.values["amount"]) == (company.id, 3400)


async def test_undo_puts_back_under_a_field_renamed_since_and_skips_one_removed(
    user_id: str, deals: str, graph: str
):
    writer = workflow_writer(graph)
    await db.update_row(
        user_id,
        "Deals",
        {"memo": "Draft"},
        writer=writer,
        key="Annual",
        organization_id=ORG,
    )
    run = await _run(user_id, graph)
    await db.update_row(
        user_id,
        "Deals",
        {"memo": None, "amount": 1},
        writer=writer,
        key="Annual",
        run=run,
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        "Deals",
        {"memo": "Lost"},
        writer=writer,
        key="Pilot",
        run=run,
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        "Deals",
        {"amount": 7},
        writer=writer,
        key="Renewal",
        run=run,
        organization_id=ORG,
    )
    await db.change_schema(
        user_id,
        "Deals",
        SchemaChange(
            remove_fields=["memo"],
            rename_fields=[FieldRename(field="amount", to="total")],
        ),
        writer=OWNER,
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        "Deals",
        {"total": 8},
        writer=writer,
        key="Renewal",
        run=run,
        organization_id=ORG,
    )

    undone = await db.undo_run(user_id, run, organization_id=ORG)

    annual = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert annual is not None
    stored = await CollectionRow.prisma().find_unique(where={"id": annual.id})
    assert stored is not None and (undone.put_back, undone.skipped) == (2, 1)
    data, source = dict(stored.data), dict(stored.sourceData)
    assert "memo" not in data and "memo" not in source and "amount" not in data
    assert data["total"] == 3400
    renewal = await db.get_row(user_id, "Deals", key="Renewal", organization_id=ORG)
    assert renewal is not None and renewal.values["total"] == 500


async def _run(user_id: str, graph: str) -> str:
    run = await AgentGraphExecution.prisma().create(
        data={"agentGraphId": graph, "agentGraphVersion": 1, "userId": user_id}
    )
    return run.id
