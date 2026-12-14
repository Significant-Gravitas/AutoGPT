"""Taking back writes against a real Postgres: one change put back while its
cells hold what it wrote, a run's rows undone where nothing changed them
since, and the collection's history listed newest first by writer."""

import uuid

import pytest
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    CollectionDeletedRow,
    CollectionRow,
)

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db
from .model import (
    OTTO,
    CollectionError,
    FieldSpec,
    FieldType,
    expert_writer,
    workflow_writer,
)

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


async def test_a_put_back_skips_a_link_to_a_row_that_is_gone(
    user_id: str, deals: str, graph: str
):
    await db.update_row(
        user_id,
        "Deals",
        {"company": "oko.studio"},
        writer=workflow_writer(graph),
        key="Annual",
        organization_id=ORG,
    )
    row = await db.get_row(user_id, "Deals", key="Annual", organization_id=ORG)
    assert row is not None
    (change, *_) = await db.row_history(user_id, deals, row.id, organization_id=ORG)
    await db.delete_rows(
        user_id, "Companies", keys=["tidewell.com"], writer=OTTO, organization_id=ORG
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
        [{"deal": "Upsell"}],
        writer=writer,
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
    assert (listed.total, listed.undoable) == (4, 3)
    assert {(w.row_title, w.did, w.undoable, w.row_gone) for w in listed.rows} == {
        ("Upsell", "added", True, False),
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
    assert (
        await CollectionDeletedRow.prisma().count(
            where={"collectionId": deals, "rowTitle": "Upsell"}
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


async def test_undoing_a_run_drops_the_value_it_held_and_where_it_came_from(
    user_id: str, deals: str, graph: str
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
    await db.update_row(
        user_id,
        "Deals",
        {"amount": 1},
        writer=workflow_writer(graph),
        key="Annual",
        run=run,
        organization_id=ORG,
    )

    await db.undo_run(user_id, run, organization_id=ORG)

    stored = await CollectionRow.prisma().find_unique(where={"id": annual.id})
    assert stored is not None
    assert (stored.pending, stored.pendingFrom) == ({}, {})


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


async def _run(user_id: str, graph: str) -> str:
    run = await AgentGraphExecution.prisma().create(
        data={"agentGraphId": graph, "agentGraphVersion": 1, "userId": user_id}
    )
    return run.id
