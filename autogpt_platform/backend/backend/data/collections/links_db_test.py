"""Links between collections against a real Postgres: naming a row by key or
id, the link table kept with the cells, deletes that clear links or take owned
rows with them, ownership cycles, and filters through a link."""

import asyncio
import uuid
from typing import Any
from unittest.mock import AsyncMock

import pytest
from prisma.errors import DataError, RawQueryError
from prisma.models import CollectionRow, CollectionRowLink

from backend.data.db import execute_raw_with_schema, query_raw_with_schema
from backend.data.db_errors import sqlstate_of
from backend.data.user import get_or_create_user
from backend.util.clients import get_database_manager_async_client
from backend.util.test import SpinTestServer

from . import db, limits, links
from .fields import FieldSet, stored_fields
from .model import (
    OTTO,
    OWNER,
    CollectionError,
    Condition,
    FieldSpec,
    FieldType,
    LinkRef,
    OwnedRowsError,
    RowQuery,
    Sort,
    StaleRowError,
    workflow_writer,
)
from .schema import FieldRename, SchemaChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-crm-sync")
TEXT, LINK = FieldType.TEXT, FieldType.LINK


async def _user() -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"links-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    return user.id


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    return await _user()


@pytest.fixture
async def crm(user_id: str) -> dict[str, str]:
    """Companies titled by name and Deals linking to one company and to partners."""
    companies = await db.create_collection(
        user_id,
        "Companies",
        [FieldSpec(name="domain", type=TEXT), FieldSpec(name="name", type=TEXT)],
        key_field="domain",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.change_schema(
        user_id,
        companies.id,
        SchemaChange(title_field="name"),
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Companies",
        [
            {"domain": "tidewell.com", "name": "Tidewell"},
            {"domain": "brightline.io", "name": "Brightline"},
            {"domain": "oko.studio", "name": "Oko Studio"},
        ],
        writer=SYNC,
        organization_id=ORG,
    )
    deals = await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=TEXT),
            FieldSpec(name="company", type=LINK, target="Companies"),
            FieldSpec(name="partners", type=LINK, target="companies", many=True),
        ],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    ids = {row.key: row.id for row in (await _rows(user_id, "Companies"))}
    return {"companies": companies.id, "deals": deals.id, **ids}


async def _rows(user_id: str, collection: str, **query: Any):
    return (
        await db.query_rows(user_id, collection, RowQuery(**query), organization_id=ORG)
    ).rows


async def _deal(user_id: str, values: dict[str, Any], **kw: Any):
    result = await db.write_rows(
        user_id,
        "Deals",
        [values],
        writer=SYNC,
        match_on_key=True,
        **kw,
        organization_id=ORG,
    )
    return result.rows[0]


async def test_a_link_names_its_row_by_key_or_id_and_reads_back_titled(
    user_id: str, crm: dict[str, str]
):
    by_key = await _deal(user_id, {"deal": "Annual plan", "company": "tidewell.com"})
    by_id = await _deal(
        user_id,
        {"deal": "Pilot", "company": crm["brightline.io"], "partners": ["oko.studio"]},
    )

    assert by_key.values["company"] == crm["tidewell.com"]
    assert by_key.links == {
        "company": [LinkRef(id=crm["tidewell.com"], title="Tidewell")]
    }
    assert by_id.values["partners"] == [crm["oko.studio"]]
    assert by_id.links["partners"] == [
        LinkRef(id=crm["oko.studio"], title="Oko Studio")
    ]
    read = await db.get_row(user_id, "Deals", key="Pilot", organization_id=ORG)
    assert read is not None and read.links["company"][0].title == "Brightline"


async def test_a_row_naming_a_missing_row_refuses_the_whole_write(
    user_id: str, crm: dict[str, str]
):
    with pytest.raises(CollectionError, match="'Companies' has no row .* 'acme.com'"):
        await db.write_rows(
            user_id,
            "Deals",
            [
                {"deal": "Renewal", "company": "tidewell.com"},
                {"deal": "Upsell", "company": "acme.com"},
            ],
            writer=SYNC,
            organization_id=ORG,
        )

    assert await _rows(user_id, "Deals") == []


async def test_two_writers_naming_one_missing_key_at_once_add_one_row(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    await db.create_collection(
        user_id,
        "Contacts",
        [
            FieldSpec(name="email", type=TEXT),
            FieldSpec(name="employer", type=LINK, target="Companies"),
        ],
        key_field="email",
        writer=OWNER,
        organization_id=ORG,
    )
    barrier = asyncio.Barrier(2)
    real = links._add_by_key

    async def both_find_it_missing(*args: Any, **kwargs: Any):
        await asyncio.wait_for(barrier.wait(), timeout=10)
        return await real(*args, **kwargs)

    async def both_writers():
        # A TaskGroup cancels and awaits the other writer when one fails.
        async with asyncio.TaskGroup() as group:
            deal = group.create_task(
                db.write_rows(
                    user_id,
                    "Deals",
                    [{"deal": "Intro", "company": "acme.com"}],
                    writer=SYNC,
                    create_missing_links=True,
                    organization_id=ORG,
                )
            )
            contact = group.create_task(
                db.write_rows(
                    user_id,
                    "Contacts",
                    [{"email": "ana@acme.com", "employer": "acme.com"}],
                    writer=SYNC,
                    create_missing_links=True,
                    organization_id=ORG,
                )
            )
        return deal.result(), contact.result()

    monkeypatch.setattr(links, "_add_by_key", both_find_it_missing)
    deal, contact = await asyncio.wait_for(both_writers(), timeout=60)

    acme = [r for r in await _rows(user_id, "Companies") if r.key == "acme.com"]
    assert len(acme) == 1
    assert deal.rows[0].values["company"] == acme[0].id
    assert contact.rows[0].values["employer"] == acme[0].id
    assert acme[0].values == {"domain": "acme.com"}


async def test_a_link_finds_or_adds_an_email_keyed_row_in_any_case(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    await db.create_collection(
        user_id,
        "People",
        [FieldSpec(name="email", type=FieldType.EMAIL)],
        key_field="email",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id, "People", [{"email": "Ana@Acme.com"}], writer=SYNC, organization_id=ORG
    )
    await db.create_collection(
        user_id,
        "Tasks",
        [
            FieldSpec(name="task", type=TEXT),
            FieldSpec(name="owner", type=LINK, target="People"),
            FieldSpec(name="watchers", type=LINK, target="People", many=True),
        ],
        key_field="task",
        writer=OWNER,
        organization_id=ORG,
    )
    (ana,) = await _rows(user_id, "People")

    result = await db.write_rows(
        user_id,
        "Tasks",
        [{"task": "Call back", "owner": "ANA@acme.COM"}],
        writer=SYNC,
        organization_id=ORG,
    )

    assert result.rows[0].values["owner"] == ana.id
    assert [row.key for row in await _rows(user_id, "People")] == ["ana@acme.com"]

    # One row left: two spellings of a new address in one cell add one row.
    monkeypatch.setattr(limits, "MAX_ROWS", 2)
    result = await db.write_rows(
        user_id,
        "Tasks",
        [{"task": "Send deck", "watchers": ["Bo@Acme.com", "BO@acme.COM"]}],
        writer=SYNC,
        create_missing_links=True,
        organization_id=ORG,
    )
    bo = [row for row in await _rows(user_id, "People") if row.key == "bo@acme.com"]
    assert len(bo) == 1 and result.rows[0].values["watchers"] == [bo[0].id]


@pytest.mark.parametrize(
    "writer,outside", [(OWNER, False), (OTTO, True)], ids=["the owner's", "Otto's"]
)
async def test_fields_declared_beside_a_link_are_named_by_who_declared_them(
    user_id: str, crm: dict[str, str], writer: str, outside: bool
):
    created = await db.create_collection(
        user_id,
        "Referrals",
        [
            FieldSpec(name="note", type=TEXT),
            FieldSpec(name="from", type=LINK, target="Companies"),
        ],
        writer=writer,
        organization_id=ORG,
    )
    changed = await db.change_schema(
        user_id,
        created.id,
        SchemaChange(
            add_fields=[
                FieldSpec(name="stage", type=TEXT),
                FieldSpec(name="to", type=LINK, target="Companies"),
            ]
        ),
        writer=writer,
        organization_id=ORG,
    )

    assert {f.name: f.named_from_outside for f in changed.fields} == {
        "note": outside,
        "from": outside,
        "stage": outside,
        "to": outside,
    }


async def test_deleting_a_linked_row_clears_its_links_and_keeps_the_rows(
    user_id: str, crm: dict[str, str]
):
    annual = await _deal(
        user_id,
        {
            "deal": "Annual plan",
            "company": "tidewell.com",
            "partners": ["tidewell.com", "oko.studio"],
        },
    )

    assert (
        await db.delete_rows(
            user_id,
            "Companies",
            keys=["tidewell.com"],
            writer=SYNC,
            organization_id=ORG,
        )
        == 1
    )

    after = await db.get_row(user_id, "Deals", row_id=annual.id, organization_id=ORG)
    assert after is not None
    assert after.values["company"] is None
    assert after.values["partners"] == [crm["oko.studio"]]
    assert list(after.links) == ["partners"]
    assert after.revision == annual.revision + 1
    assert await _link_triples(crm["deals"]) == {
        (annual.id, "partners", crm["oko.studio"])
    }


async def test_an_edit_committed_while_a_linked_row_is_deleted_is_kept(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    deal = await _deal(
        user_id, {"deal": "Annual plan", "company": "tidewell.com", "stage": "Lead"}
    )
    real = db._store_fields
    deleting: list[asyncio.Task[int]] = []

    async def delete_while_the_edit_holds_the_row(tx: Any, *args: Any):
        # The edit has written the deal and not committed; the delete starts now.
        (me,) = await query_raw_with_schema("SELECT pg_backend_pid() AS pid", client=tx)
        deleting.append(
            asyncio.create_task(
                db.delete_rows(
                    user_id,
                    "Companies",
                    keys=["tidewell.com"],
                    writer=SYNC,
                    organization_id=ORG,
                )
            )
        )
        await asyncio.wait_for(_blocked_by(me["pid"], deleting[0]), timeout=10)
        return await real(tx, *args)

    monkeypatch.setattr(db, "_store_fields", delete_while_the_edit_holds_the_row)
    try:
        await db.edit_row(
            user_id,
            crm["deals"],
            deal.id,
            {"stage": "Won"},
            based_on=deal.revision,
            organization_id=ORG,
        )
        assert await asyncio.wait_for(deleting[0], timeout=10) == 1
    finally:
        await _settle(deleting)

    after = await db.get_row(user_id, "Deals", row_id=deal.id, organization_id=ORG)
    assert after is not None
    assert after.values["stage"] == "Won"
    assert after.values["company"] is None
    assert after.revision == deal.revision + 2


async def test_a_parent_goes_with_the_rows_it_owns_only_when_asked_and_nothing_else(
    user_id: str,
):
    await _invoices_with_lines(user_id)

    with pytest.raises(OwnedRowsError) as refused:
        await db.delete_rows(
            user_id, "Invoices", keys=["INV-1"], writer=SYNC, organization_id=ORG
        )
    assert refused.value.children == 2
    assert len(await _rows(user_id, "Lines")) == 3

    assert (
        await db.delete_rows(
            user_id,
            "Invoices",
            keys=["INV-1"],
            with_children=True,
            writer=SYNC,
            organization_id=ORG,
        )
        == 3
    )
    assert [r.key for r in await _rows(user_id, "Invoices")] == ["INV-2"]
    assert [r.key for r in await _rows(user_id, "Lines")] == ["2a"]


async def test_a_row_can_belong_to_neither_itself_nor_a_row_below_it(user_id: str):
    tasks = await db.create_collection(
        user_id,
        "Tasks",
        [
            FieldSpec(name="task", type=TEXT),
            FieldSpec(name="parent", type=LINK, target="Tasks", owns=True),
            FieldSpec(name="related", type=LINK, target="Tasks", many=True),
        ],
        "task",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id, "Tasks", [{"task": "Launch"}], writer=SYNC, organization_id=ORG
    )
    await db.write_rows(
        user_id,
        "Tasks",
        [{"task": "Brief", "parent": "Launch"}, {"task": "Copy", "parent": "Brief"}],
        writer=SYNC,
        organization_id=ORG,
    )
    launch = await db.get_row(user_id, tasks.id, key="Launch", organization_id=ORG)
    assert launch is not None

    for parent in ("Copy", "Launch"):
        with pytest.raises(CollectionError, match="can't belong to itself"):
            await db.update_row(
                user_id,
                "Tasks",
                {"parent": parent},
                writer=SYNC,
                key="Launch",
                organization_id=ORG,
            )
    related = await db.update_row(
        user_id,
        "Tasks",
        {"related": ["Launch"]},
        writer=SYNC,
        key="Launch",
        organization_id=ORG,
    )
    assert related.values["related"] == [launch.id]
    # Copy moves under Launch and Brief under Copy, so Copy can't go back under Brief.
    copy = await db.update_row(
        user_id,
        "Tasks",
        {"parent": "Launch"},
        writer=SYNC,
        key="Copy",
        organization_id=ORG,
    )
    (moved, *_) = await db.row_history(user_id, tasks.id, copy.id, organization_id=ORG)
    brief = await db.get_row(user_id, tasks.id, key="Brief", organization_id=ORG)
    assert brief is not None
    await db.edit_row(
        user_id,
        tasks.id,
        brief.id,
        {"parent": copy.id},
        based_on=brief.revision,
        organization_id=ORG,
    )
    with pytest.raises(CollectionError, match="can't belong to itself"):
        await db.put_back_change(user_id, tasks.id, moved.id, organization_id=ORG)

    assert (
        await db.delete_rows(
            user_id,
            "Tasks",
            keys=["Launch"],
            with_children=True,
            writer=SYNC,
            organization_id=ORG,
        )
        == 3
    )


async def test_an_ownership_chain_deeper_than_fifty_rows_is_walked_to_its_end(
    user_id: str,
):
    await db.create_collection(
        user_id,
        "Steps",
        [
            FieldSpec(name="step", type=TEXT),
            FieldSpec(name="after", type=LINK, target="Steps", owns=True),
        ],
        "step",
        writer=OWNER,
        organization_id=ORG,
    )
    chain = [{"step": "s0"}] + [
        {"step": f"s{i}", "after": f"s{i - 1}"} for i in range(1, 52)
    ]
    await db.write_rows(user_id, "Steps", chain, writer=SYNC, organization_id=ORG)

    with pytest.raises(CollectionError, match="can't belong to itself"):
        await db.update_row(
            user_id,
            "Steps",
            {"after": "s51"},
            writer=SYNC,
            key="s0",
            organization_id=ORG,
        )
    assert (
        await db.delete_rows(
            user_id,
            "Steps",
            keys=["s0"],
            with_children=True,
            writer=SYNC,
            organization_id=ORG,
        )
        == 52
    )
    assert await _rows(user_id, "Steps") == []


async def test_a_row_a_missing_self_link_adds_counts_toward_the_row_limit(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(limits, "MAX_ROWS", 2)
    await db.create_collection(
        user_id,
        "Tasks",
        [
            FieldSpec(name="task", type=TEXT),
            FieldSpec(name="after", type=LINK, target="Tasks"),
        ],
        "task",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id, "Tasks", [{"task": "Plan"}], writer=SYNC, organization_id=ORG
    )

    # "Build" fits as the second row, so "Ship" would be a third.
    with pytest.raises(CollectionError, match="most rows a collection takes"):
        await db.write_rows(
            user_id,
            "Tasks",
            [{"task": "Ship", "after": "Build"}],
            writer=SYNC,
            create_missing_links=True,
            organization_id=ORG,
        )
    assert [r.key for r in await _rows(user_id, "Tasks")] == ["Plan"]

    # A match adds no row, so it goes ahead and reports the row its link added.
    matched = await db.write_rows(
        user_id,
        "Tasks",
        [{"task": "Plan", "after": "Build"}],
        writer=SYNC,
        match_on_key=True,
        create_missing_links=True,
        organization_id=ORG,
    )
    assert matched.collection.row_count == 2


async def test_another_users_collection_and_rows_are_no_link_target(
    user_id: str, crm: dict[str, str]
):
    other = await _user()
    theirs = await db.create_collection(
        other,
        "Vendors",
        [FieldSpec(name="vendor", type=TEXT)],
        "vendor",
        writer=OWNER,
        organization_id=ORG,
    )
    written = await db.write_rows(
        other,
        "Vendors",
        [{"vendor": "Nordkai"}],
        writer=SYNC,
        organization_id=ORG,
    )

    for target in (theirs.id, "Vendors"):
        with pytest.raises(CollectionError, match=f"no collection named '{target}'"):
            await db.change_schema(
                user_id,
                "Deals",
                SchemaChange(
                    add_fields=[FieldSpec(name="vendor", type=LINK, target=target)]
                ),
                writer=OWNER,
                organization_id=ORG,
            )
    with pytest.raises(CollectionError, match="has no row"):
        await _deal(user_id, {"deal": "Pilot", "company": written.rows[0].id})


async def test_the_link_table_follows_the_cells_through_every_write(
    user_id: str, crm: dict[str, str]
):
    deals = crm["deals"]
    first = await _deal(user_id, {"deal": "Annual plan", "company": "tidewell.com"})
    assert await _link_triples(deals) == await _cell_triples(deals)

    await _deal(user_id, {"deal": "Annual plan", "partners": ["oko.studio"]})
    await db.update_row(
        user_id,
        "Deals",
        {"company": "brightline.io"},
        writer=SYNC,
        key="Annual plan",
        organization_id=ORG,
    )
    assert await _link_triples(deals) == await _cell_triples(deals)

    row = await db.get_row(user_id, "Deals", key="Annual plan", organization_id=ORG)
    assert row is not None
    edited = await db.edit_row(
        user_id,
        deals,
        row.id,
        {"company": "oko.studio"},
        based_on=row.revision,
        organization_id=ORG,
    )
    held = await db.update_row(
        user_id,
        "Deals",
        {"company": "tidewell.com"},
        writer=SYNC,
        key="Annual plan",
        organization_id=ORG,
    )
    assert held.pending == {"company": crm["tidewell.com"]}
    assert await _link_triples(deals) == {
        (first.id, "company", crm["oko.studio"]),
        (first.id, "partners", crm["oko.studio"]),
    }

    await db.accept_pending_values(
        user_id,
        deals,
        row.id,
        ["company"],
        based_on=edited.revision + 1,
        organization_id=ORG,
    )
    added = await db.add_row(
        user_id, deals, {"deal": "Pilot", "company": "oko.studio"}, organization_id=ORG
    )
    assert await _link_triples(deals) == await _cell_triples(deals)
    assert (added.id, "company", crm["oko.studio"]) in await _link_triples(deals)

    await db.change_schema(
        user_id,
        deals,
        SchemaChange(rename_fields=[FieldRename(field="company", to="account")]),
        writer=OWNER,
        organization_id=ORG,
    )
    assert await _link_triples(deals) == await _cell_triples(deals)
    await db.change_schema(
        user_id,
        deals,
        SchemaChange(remove_fields=["account"]),
        writer=OWNER,
        organization_id=ORG,
    )
    assert {t[1] for t in await _link_triples(deals)} == {"partners"}


async def test_a_collection_others_link_to_is_kept_until_they_stop(
    user_id: str, crm: dict[str, str]
):
    with pytest.raises(CollectionError, match="Deals.company, Deals.partners link to"):
        await db.delete_collection(user_id, "Companies", organization_id=ORG)

    await db.change_schema(
        user_id,
        "Deals",
        SchemaChange(remove_fields=["company", "partners"]),
        writer=OWNER,
        organization_id=ORG,
    )
    assert await db.delete_collection(user_id, "Companies", organization_id=ORG) is True


async def test_filters_reach_rows_through_the_linked_rows_title_key_or_id(
    user_id: str, crm: dict[str, str]
):
    await _deal(user_id, {"deal": "Annual plan", "company": "tidewell.com"})
    await _deal(user_id, {"deal": "Pilot", "company": "brightline.io"})
    await _deal(user_id, {"deal": "Scoping"})

    async def deals(*conditions: Condition, **query: Any) -> list[str]:
        rows = await _rows(user_id, "Deals", conditions=list(conditions), **query)
        return sorted(str(r.key) for r in rows)

    for named in ("Tidewell", "tidewell.com", crm["tidewell.com"]):
        assert await deals(Condition(field="company", op="is", value=named)) == [
            "Annual plan"
        ]
    assert await deals(Condition(field="company", op="is_not", value="Tidewell")) == [
        "Pilot",
        "Scoping",
    ]
    assert await deals(Condition(field="company", op="empty")) == ["Scoping"]
    assert await deals(links_to=crm["brightline.io"]) == ["Pilot"]
    with pytest.raises(CollectionError, match="sorted by a link"):
        await deals(sort=Sort(field="company"))


async def test_a_page_reads_a_field_one_link_away_and_a_picker_finds_titles(
    user_id: str, crm: dict[str, str]
):
    await _deal(user_id, {"deal": "Annual plan", "company": "tidewell.com"})

    (row,) = await _rows(user_id, "Deals", hops=["company.domain", "company.nope"])
    found = await db.search_titles(
        user_id, crm["companies"], "bright", organization_id=ORG
    )

    assert row.hops == {"company.domain": "tidewell.com"}
    assert found == [LinkRef(id=crm["brightline.io"], title="Brightline")]


async def test_a_field_whose_name_has_a_dot_is_read_as_itself_not_through_a_link(
    user_id: str, crm: dict[str, str]
):
    await _deal(
        user_id,
        {"deal": "Annual plan", "company": "tidewell.com", "company.domain": None},
    )

    (row,) = await _rows(user_id, "Deals", hops=["company.domain"])

    assert row.hops == {}
    assert row.values["company.domain"] is None


async def _link_triples(collection_id: str) -> set[tuple[str, str, str]]:
    found = await CollectionRowLink.prisma().find_many(
        where={"fromCollectionId": collection_id}
    )
    return {(link.fromRowId, link.field, link.toRowId) for link in found}


async def _cell_triples(collection_id: str) -> set[tuple[str, str, str]]:
    rows = await CollectionRow.prisma().find_many(where={"collectionId": collection_id})
    collection = (
        await db._find(rows[0].userId, collection_id, organization_id=ORG)
        if rows
        else None
    )
    names = (
        [f.name for f in db._fields(collection) if f.type is LINK] if collection else []
    )
    return {
        (row.id, name, to_id)
        for row in rows
        for name in names
        for to_id in links._as_list(dict(row.data).get(name))
    }


async def _blocked_by(pid: int, task: asyncio.Task[Any]) -> None:
    """Returns once some session waits on *pid*'s locks, or *task* has ended."""
    while not task.done() and not await query_raw_with_schema(
        "SELECT 1 FROM pg_stat_activity WHERE $1::int = ANY(pg_blocking_pids(pid))",
        pid,
    ):
        await asyncio.sleep(0.02)


async def test_a_held_link_value_reads_back_by_its_rows_titles(
    user_id: str, crm: dict[str, str]
):
    deal = await _deal(user_id, {"deal": "Renewal", "company": "tidewell.com"})
    await db.edit_row(
        user_id,
        crm["deals"],
        deal.id,
        {"company": crm["brightline.io"]},
        based_on=deal.revision,
        organization_id=ORG,
    )
    await _deal(user_id, {"deal": "Renewal", "company": "oko.studio"})

    held = await db.get_row(user_id, "Deals", key="Renewal", organization_id=ORG)

    assert held is not None
    assert held.links["company"][0].title == "Brightline"
    assert held.pending == {"company": crm["oko.studio"]}
    assert held.pending_from["company"].titles == ["Oko Studio"]


async def test_accepting_a_held_parent_cannot_close_an_ownership_cycle(user_id: str):
    tasks = await db.create_collection(
        user_id,
        "Tasks",
        [
            FieldSpec(name="task", type=TEXT),
            FieldSpec(name="parent", type=LINK, target="Tasks", owns=True),
        ],
        "task",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Tasks",
        [{"task": "Launch"}, {"task": "Brief"}],
        writer=SYNC,
        organization_id=ORG,
    )
    launch = await db.get_row(user_id, tasks.id, key="Launch", organization_id=ORG)
    assert launch is not None
    await db.edit_row(
        user_id,
        tasks.id,
        launch.id,
        {"parent": None},
        based_on=launch.revision,
        organization_id=ORG,
    )
    held = await db.update_row(
        user_id,
        "Tasks",
        {"parent": "Brief"},
        writer=SYNC,
        key="Launch",
        organization_id=ORG,
    )
    brief = await db.update_row(
        user_id,
        "Tasks",
        {"parent": "Launch"},
        writer=SYNC,
        key="Brief",
        organization_id=ORG,
    )
    assert held.pending == {"parent": brief.id}

    with pytest.raises(CollectionError, match="can't belong to itself"):
        await db.accept_pending_values(
            user_id,
            tasks.id,
            launch.id,
            ["parent"],
            based_on=held.revision,
            organization_id=ORG,
        )
    after = await db.get_row(user_id, tasks.id, row_id=launch.id, organization_id=ORG)
    assert after is not None and after.values["parent"] is None


async def test_a_held_link_to_a_row_deleted_since_is_refused_and_can_be_declined(
    user_id: str, crm: dict[str, str]
):
    deal = await _deal(user_id, {"deal": "Renewal", "company": "tidewell.com"})
    await db.edit_row(
        user_id,
        crm["deals"],
        deal.id,
        {"company": crm["oko.studio"]},
        based_on=deal.revision,
        organization_id=ORG,
    )
    held = await _deal(user_id, {"deal": "Renewal", "company": "brightline.io"})
    await db.delete_rows(
        user_id, "Companies", keys=["brightline.io"], writer=SYNC, organization_id=ORG
    )

    with pytest.raises(CollectionError, match="has no row with the key or id"):
        await db.accept_pending_values(
            user_id,
            crm["deals"],
            deal.id,
            ["company"],
            based_on=held.revision,
            organization_id=ORG,
        )
    kept = await db.keep_pending_values(
        user_id,
        crm["deals"],
        deal.id,
        ["company"],
        based_on=held.revision,
        organization_id=ORG,
    )
    assert kept.values["company"] == crm["oko.studio"]
    assert kept.pending == {}


async def test_an_edit_started_after_a_linked_row_is_cleared_says_the_row_changed(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    deal = await _deal(
        user_id, {"deal": "Annual plan", "company": "tidewell.com", "stage": "Lead"}
    )
    real = links._clear_links_to
    editing: list[asyncio.Task[Any]] = []

    async def edit_while_the_delete_holds_the_row(tx: Any, *args: Any):
        cleared = await real(tx, *args)
        # The delete has cleared the deal's link and not committed; the edit starts now.
        (me,) = await query_raw_with_schema("SELECT pg_backend_pid() AS pid", client=tx)
        editing.append(
            asyncio.create_task(
                db.edit_row(
                    user_id,
                    crm["deals"],
                    deal.id,
                    {"stage": "Won"},
                    based_on=deal.revision,
                    organization_id=ORG,
                )
            )
        )
        await asyncio.wait_for(_blocked_by(me["pid"], editing[0]), timeout=10)
        return cleared

    monkeypatch.setattr(links, "_clear_links_to", edit_while_the_delete_holds_the_row)
    try:
        assert (
            await db.delete_rows(
                user_id,
                "Companies",
                keys=["tidewell.com"],
                writer=SYNC,
                organization_id=ORG,
            )
            == 1
        )
        with pytest.raises(StaleRowError):
            await asyncio.wait_for(editing[0], timeout=10)
    finally:
        await _settle(editing)

    after = await db.get_row(user_id, "Deals", row_id=deal.id, organization_id=ORG)
    assert after is not None
    assert (after.values["company"], after.values["stage"]) == (None, "Lead")


async def test_a_child_moved_to_another_parent_while_its_old_parent_is_deleted_is_kept(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    invoices = await _invoices_with_lines(user_id)
    real = db._store_fields
    deleting: list[asyncio.Task[int]] = []

    async def delete_while_the_move_holds_the_line(tx: Any, *args: Any):
        # Line 1a now belongs to INV-2, uncommitted; INV-1's delete starts now.
        (me,) = await query_raw_with_schema("SELECT pg_backend_pid() AS pid", client=tx)
        deleting.append(
            asyncio.create_task(
                db.delete_rows(
                    user_id,
                    "Invoices",
                    keys=["INV-1"],
                    with_children=True,
                    writer=SYNC,
                    organization_id=ORG,
                )
            )
        )
        await asyncio.wait_for(_blocked_by(me["pid"], deleting[0]), timeout=10)
        return await real(tx, *args)

    monkeypatch.setattr(db, "_store_fields", delete_while_the_move_holds_the_line)
    try:
        await db.update_row(
            user_id,
            "Lines",
            {"invoice": "INV-2"},
            writer=SYNC,
            key="1a",
            organization_id=ORG,
        )
        assert await asyncio.wait_for(deleting[0], timeout=10) == 2
    finally:
        await _settle(deleting)

    lines = {r.key: r.values["invoice"] for r in await _rows(user_id, "Lines")}
    assert lines == {"1a": invoices["INV-2"], "2a": invoices["INV-2"]}
    assert [r.key for r in await _rows(user_id, "Invoices")] == ["INV-2"]
    activity = await db.collection_activity(user_id, "Lines", organization_id=ORG)
    assert [c.row_title for c in activity if c.kind == "deleted"] == ["1b"]


async def test_a_child_that_joins_then_leaves_while_its_parent_is_deleted_is_kept(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    invoices = await _invoices_with_lines(user_id)
    real_read, real_store = links._links_into, db._store_fields
    deleting = asyncio.current_task()
    assert deleting is not None
    moving: list[asyncio.Task[Any]] = []
    holds_the_line = asyncio.Event()

    async def join_after_the_first_look(tx: Any, *args: Any):
        found = await real_read(tx, *args)
        if not moving:
            # 2a joins INV-1 after the delete's first look; a second edit takes it back.
            await db.update_row(
                user_id,
                "Lines",
                {"invoice": "INV-1"},
                writer=SYNC,
                key="2a",
                organization_id=ORG,
            )
            moving.append(
                asyncio.create_task(
                    db.update_row(
                        user_id,
                        "Lines",
                        {"invoice": "INV-2"},
                        writer=SYNC,
                        key="2a",
                        organization_id=ORG,
                    )
                )
            )
            await asyncio.wait_for(holds_the_line.wait(), timeout=10)
        return found

    async def hold_the_line_until_the_delete_waits(tx: Any, *args: Any):
        if moving and asyncio.current_task() is moving[0]:
            (me,) = await query_raw_with_schema(
                "SELECT pg_backend_pid() AS pid", client=tx
            )
            holds_the_line.set()
            await asyncio.wait_for(_blocked_by(me["pid"], deleting), timeout=10)
        return await real_store(tx, *args)

    monkeypatch.setattr(links, "_links_into", join_after_the_first_look)
    monkeypatch.setattr(db, "_store_fields", hold_the_line_until_the_delete_waits)
    try:
        deleted = db.delete_rows(
            user_id,
            "Invoices",
            keys=["INV-1"],
            with_children=True,
            writer=SYNC,
            organization_id=ORG,
        )
        assert await asyncio.wait_for(deleted, timeout=30) == 3
        await asyncio.wait_for(moving[0], timeout=10)
    finally:
        await _settle(moving)

    lines = {r.key: r.values["invoice"] for r in await _rows(user_id, "Lines")}
    assert lines == {"2a": invoices["INV-2"]}


async def test_a_link_written_while_its_row_is_deleted_is_refused(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    await _deal(user_id, {"deal": "Pilot"})
    real = links._lock_rows
    writing: list[asyncio.Task[Any]] = []

    async def write_once_the_company_is_locked(tx: Any, ids: set[str]):
        await real(tx, ids)
        if crm["tidewell.com"] not in ids or writing:
            return
        (me,) = await query_raw_with_schema("SELECT pg_backend_pid() AS pid", client=tx)
        writing.append(
            asyncio.create_task(
                db.update_row(
                    user_id,
                    "Deals",
                    {"company": "tidewell.com"},
                    writer=SYNC,
                    key="Pilot",
                    organization_id=ORG,
                )
            )
        )
        await asyncio.wait_for(_blocked_by(me["pid"], writing[0]), timeout=10)

    monkeypatch.setattr(links, "_lock_rows", write_once_the_company_is_locked)
    try:
        assert (
            await db.delete_rows(
                user_id,
                "Companies",
                keys=["tidewell.com"],
                writer=SYNC,
                organization_id=ORG,
            )
            == 1
        )
        with pytest.raises(CollectionError, match="was deleted while"):
            await asyncio.wait_for(writing[0], timeout=10)
    finally:
        await _settle(writing)

    pilot = await db.get_row(user_id, "Deals", key="Pilot", organization_id=ORG)
    assert pilot is not None and pilot.values.get("company") is None


async def test_a_delete_deadlocked_by_a_row_that_starts_linking_in_is_tried_again(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    pilot = await _deal(user_id, {"deal": "Pilot"})
    real_read, real_one, real_delete = links._links_into, db._one, links.delete_rows
    deleting: asyncio.Task[Any] | None = None
    editing: list[asyncio.Task[Any]] = []
    holds_the_deal = asyncio.Event()
    reads = 0
    tries: list[Exception | None] = []

    async def link_the_deal_between_the_reads(tx: Any, *args: Any):
        nonlocal reads
        found = await real_read(tx, *args)
        if asyncio.current_task() is not deleting:
            return found
        reads += 1
        if reads == 1:
            # The delete closes the cycle and checks it at once; the edit waits a
            # minute first, so Postgres stops the delete, never the edit.
            await tx.execute_raw("SET LOCAL deadlock_timeout = '50ms'")
            # A link from Pilot commits after the first read; a second edit takes Pilot.
            await db.update_row(
                user_id,
                "Deals",
                {"company": "tidewell.com"},
                writer=SYNC,
                key="Pilot",
                organization_id=ORG,
            )
            editing.append(
                asyncio.create_task(
                    db.update_row(
                        user_id,
                        "Deals",
                        {"partners": ["tidewell.com"]},
                        writer=SYNC,
                        key="Pilot",
                        organization_id=ORG,
                    )
                )
            )
            await asyncio.wait_for(holds_the_deal.wait(), timeout=10)
        elif reads == 2:
            # The edit waits on this delete before the delete reaches Pilot.
            (me,) = await query_raw_with_schema(
                "SELECT pg_backend_pid() AS pid", client=tx
            )
            await asyncio.wait_for(_blocked_by(me["pid"], editing[0]), timeout=10)
        return found

    async def take_the_deal_and_go_on(tx: Any, *args: Any, **kw: Any):
        row = await real_one(tx, *args, **kw)
        if editing and asyncio.current_task() is editing[0]:
            await tx.execute_raw("SET LOCAL deadlock_timeout = '1min'")
            holds_the_deal.set()
        return row

    async def delete_noting_tries(*args: Any, **kwargs: Any) -> int:
        nonlocal deleting
        # Python 3.11's wait_for runs the delete in a task of its own.
        deleting = asyncio.current_task()
        try:
            deleted = await real_delete(*args, **kwargs)
        except Exception as e:
            tries.append(e)
            raise
        tries.append(None)
        return deleted

    monkeypatch.setattr(links, "_links_into", link_the_deal_between_the_reads)
    monkeypatch.setattr(db, "_one", take_the_deal_and_go_on)
    monkeypatch.setattr(links, "delete_rows", delete_noting_tries)
    try:
        deleted = db.delete_rows(
            user_id,
            "Companies",
            keys=["tidewell.com"],
            writer=SYNC,
            organization_id=ORG,
        )
        assert await asyncio.wait_for(deleted, timeout=30) == 1
        (edited,) = await asyncio.wait_for(
            asyncio.gather(*editing, return_exceptions=True), timeout=10
        )
    finally:
        await _settle(editing)

    stopped, retried = tries
    assert isinstance(stopped, DataError) and sqlstate_of(stopped) == "40P01"
    assert retried is None and not isinstance(edited, BaseException)
    assert (
        await db.get_row(user_id, "Companies", key="tidewell.com", organization_id=ORG)
        is None
    )
    after = await db.get_row(user_id, "Deals", row_id=pilot.id, organization_id=ORG)
    assert after is not None
    # The edit landed while the delete waited to try again, which then cleared it.
    assert (after.values["company"], after.values["partners"]) == (None, [])
    assert await _link_triples(crm["deals"]) == set()


async def test_a_delete_deadlocked_on_its_history_insert_is_tried_again(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    await _deal(user_id, {"deal": "Pilot"})
    await _deal(user_id, {"deal": "Annual"})
    real_read, real_one, real_delete = links._links_into, db._one, links.delete_rows
    deleting = asyncio.current_task()
    assert deleting is not None
    editing: list[asyncio.Task[Any]] = []
    holds_the_deals = asyncio.Event()
    failed: list[Exception] = []

    async def link_a_deal_after_the_first_read(tx: Any, *args: Any):
        found = await real_read(tx, *args)
        if not editing:
            # Pilot's link commits after the first read; a second edit takes Annual.
            await db.update_row(
                user_id,
                "Deals",
                {"company": "tidewell.com"},
                writer=SYNC,
                key="Pilot",
                organization_id=ORG,
            )
            editing.append(
                asyncio.create_task(
                    db.update_row(
                        user_id,
                        "Deals",
                        {"company": "tidewell.com"},
                        writer=SYNC,
                        key="Annual",
                        organization_id=ORG,
                    )
                )
            )
            await asyncio.wait_for(holds_the_deals.wait(), timeout=10)
        return found

    async def link_annual_once_the_history_insert_waits_on_deals(
        tx: Any, *args: Any, **kw: Any
    ):
        row = await real_one(tx, *args, **kw)
        if editing and asyncio.current_task() is editing[0]:
            (me,) = await query_raw_with_schema(
                "SELECT pg_backend_pid() AS pid", client=tx
            )
            holds_the_deals.set()
            await asyncio.wait_for(_blocked_by(me["pid"], deleting), timeout=10)
        return row

    async def delete_noting_failures(*args: Any, **kwargs: Any) -> int:
        try:
            return await real_delete(*args, **kwargs)
        except Exception as e:
            failed.append(e)
            raise

    monkeypatch.setattr(links, "_links_into", link_a_deal_after_the_first_read)
    monkeypatch.setattr(db, "_one", link_annual_once_the_history_insert_waits_on_deals)
    monkeypatch.setattr(links, "delete_rows", delete_noting_failures)
    try:
        deleted = db.delete_rows(
            user_id,
            "Companies",
            keys=["tidewell.com"],
            writer=SYNC,
            organization_id=ORG,
        )
        assert await asyncio.wait_for(deleted, timeout=30) == 1
        await asyncio.wait_for(editing[0], timeout=10)
    finally:
        await _settle(editing)

    # A model query reports the deadlock as a DataError, not as a raw query's error.
    (deadlocked,) = failed
    assert isinstance(deadlocked, DataError)
    assert not isinstance(deadlocked, RawQueryError)
    assert sqlstate_of(deadlocked) == "40P01"
    assert (
        await db.get_row(user_id, "Companies", key="tidewell.com", organization_id=ORG)
        is None
    )
    deals = {row.key: row.values["company"] for row in await _rows(user_id, "Deals")}
    assert deals == {"Pilot": None, "Annual": None}
    assert await _link_triples(crm["deals"]) == set()


async def test_two_rows_that_link_to_each_other_are_edited_at_once(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    lead = SchemaChange(add_fields=[FieldSpec(name="lead", type=LINK, target="Deals")])
    await db.change_schema(
        user_id, "Companies", lead, writer=OWNER, organization_id=ORG
    )
    pilot = await _deal(user_id, {"deal": "Pilot", "company": "tidewell.com"})
    await db.update_row(
        user_id,
        "Companies",
        {"lead": "Pilot"},
        writer=SYNC,
        key="tidewell.com",
        organization_id=ORG,
    )
    real = db._one
    both_hold_their_row = asyncio.Barrier(2)

    async def wait_until_both_hold_their_row(tx: Any, *args: Any, **kw: Any):
        row = await real(tx, *args, **kw)
        await asyncio.wait_for(both_hold_their_row.wait(), timeout=10)
        return row

    monkeypatch.setattr(db, "_one", wait_until_both_hold_their_row)
    edits = [
        asyncio.create_task(
            db.update_row(
                user_id,
                "Companies",
                {"name": "Tidewell Ltd"},
                writer=SYNC,
                key="tidewell.com",
                organization_id=ORG,
            )
        ),
        asyncio.create_task(
            db.update_row(
                user_id,
                "Deals",
                {"stage": "Won"},
                writer=SYNC,
                key="Pilot",
                organization_id=ORG,
            )
        ),
    ]
    try:
        company, deal = await asyncio.wait_for(asyncio.gather(*edits), timeout=30)
    finally:
        await _settle(edits)

    assert (company.values["name"], deal.values["stage"]) == ("Tidewell Ltd", "Won")
    tidewell = crm["tidewell.com"]
    assert await _link_triples(crm["deals"]) == {(pilot.id, "company", tidewell)}
    assert await _link_triples(crm["companies"]) == {(tidewell, "lead", pilot.id)}


@pytest.mark.parametrize("lines_link_each_other", [False, True])
async def test_a_line_linking_to_its_invoice_while_the_invoice_is_deleted_does_not_deadlock(
    user_id: str, monkeypatch: pytest.MonkeyPatch, lines_link_each_other: bool
):
    await _invoices_with_lines(user_id)
    corrects = FieldSpec(name="corrects", type=LINK, target="Invoices")
    await db.change_schema(
        user_id,
        "Lines",
        SchemaChange(add_fields=[corrects]),
        writer=OWNER,
        organization_id=ORG,
    )
    # Both lines' ids sort after their invoice's, so an id-order lock takes INV-1 first.
    for line, line_id in (("1a", "fffffffe"), ("1b", "ffffffff")):
        await execute_raw_with_schema(
            'UPDATE {schema_prefix}"CollectionRow" SET "id" = $1 '
            'WHERE "userId" = $2 AND "key" = $3',
            f"{line_id}-ffff-4fff-bfff-{uuid.uuid4().hex[:12]}",
            user_id,
            line,
        )
    if lines_link_each_other:
        # A loop no order covers, among the lines; INV-1 still goes after it.
        related = FieldSpec(name="related", type=LINK, target="Lines")
        await db.change_schema(
            user_id,
            "Lines",
            SchemaChange(add_fields=[related]),
            writer=OWNER,
            organization_id=ORG,
        )
        for line, other in (("1a", "1b"), ("1b", "1a")):
            await db.update_row(
                user_id,
                "Lines",
                {"related": other},
                writer=SYNC,
                key=line,
                organization_id=ORG,
            )
    real_one, real_delete = db._one, links.delete_rows
    deleting: list[asyncio.Task[int]] = []
    failed: list[Exception] = []

    async def delete_once_the_edit_holds_the_line(tx: Any, *args: Any, **kw: Any):
        row = await real_one(tx, *args, **kw)
        (me,) = await query_raw_with_schema("SELECT pg_backend_pid() AS pid", client=tx)
        deleting.append(
            asyncio.create_task(
                db.delete_rows(
                    user_id,
                    "Invoices",
                    keys=["INV-1"],
                    with_children=True,
                    writer=SYNC,
                    organization_id=ORG,
                )
            )
        )
        await asyncio.wait_for(_blocked_by(me["pid"], deleting[0]), timeout=10)
        return row

    async def delete_noting_failures(*args: Any, **kwargs: Any) -> int:
        try:
            return await real_delete(*args, **kwargs)
        except Exception as e:
            failed.append(e)
            raise

    monkeypatch.setattr(db, "_one", delete_once_the_edit_holds_the_line)
    monkeypatch.setattr(links, "delete_rows", delete_noting_failures)
    try:
        await db.update_row(
            user_id,
            "Lines",
            {"corrects": "INV-1"},
            writer=SYNC,
            key="1b",
            organization_id=ORG,
        )
        assert await asyncio.wait_for(deleting[0], timeout=10) == 3
    finally:
        await _settle(deleting)

    assert failed == []
    assert [r.key for r in await _rows(user_id, "Lines")] == ["2a"]
    assert [r.key for r in await _rows(user_id, "Invoices")] == ["INV-2"]


@pytest.mark.parametrize(
    "linked_from, first",
    [
        # Lines a↔b and c↔d each link to the invoice, and c also links to a.
        (
            {
                "inv": {"line-a", "line-b", "line-c", "line-d"},
                "line-a": {"line-b", "line-c"},
                "line-b": {"line-a"},
                "line-c": {"line-d"},
                "line-d": {"line-c"},
            },
            "line-c",
        ),
        # a↔b and b↔c are one loop, though the walk back meets only a↔b.
        (
            {
                "inv": {"line-a", "line-b", "line-c"},
                "line-a": {"line-b"},
                "line-b": {"line-a", "line-c"},
                "line-c": {"line-b"},
            },
            "line-a",
        ),
    ],
    ids=["a loop linking into another", "a loop the walk meets in part"],
)
async def test_a_deletes_lock_order_starts_at_a_loop_no_other_row_links_into(
    linked_from: dict[str, set[str]], first: str
):
    assert links._on_a_loop(linked_from) == first


async def test_a_link_field_renamed_during_a_delete_is_still_cleared(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    deal = await _deal(user_id, {"deal": "Annual plan", "company": "tidewell.com"})
    real = links._links_into
    renamed: list[bool] = []

    async def rename_before_the_first_look_returns(tx: Any, *args: Any):
        found = await real(tx, *args)
        if not renamed:
            renamed.append(True)
            rename = SchemaChange(
                rename_fields=[FieldRename(field="company", to="account")]
            )
            await asyncio.wait_for(
                asyncio.create_task(
                    db.change_schema(
                        user_id, "Deals", rename, writer=OWNER, organization_id=ORG
                    )
                ),
                timeout=10,
            )
        return found

    monkeypatch.setattr(links, "_links_into", rename_before_the_first_look_returns)
    assert (
        await db.delete_rows(
            user_id,
            "Companies",
            keys=["tidewell.com"],
            writer=SYNC,
            organization_id=ORG,
        )
        == 1
    )

    after = await db.get_row(user_id, "Deals", row_id=deal.id, organization_id=ORG)
    assert after is not None
    assert after.values["account"] is None and "company" not in after.values


async def test_an_owned_rows_edit_and_its_parents_delete_do_not_deadlock(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    invoices = await _invoices_with_lines(user_id)
    real = db._one
    deleting: list[asyncio.Task[int]] = []

    async def delete_while_the_edit_holds_lines(tx: Any, locked: Any, **kw: Any):
        # The edit holds Lines' collection, not yet line 1b; INV-1's delete starts now.
        if not deleting:
            (me,) = await query_raw_with_schema(
                "SELECT pg_backend_pid() AS pid", client=tx
            )
            deleting.append(
                asyncio.create_task(
                    db.delete_rows(
                        user_id,
                        "Invoices",
                        keys=["INV-1"],
                        with_children=True,
                        writer=SYNC,
                        organization_id=ORG,
                    )
                )
            )
            await asyncio.wait_for(_blocked_by(me["pid"], deleting[0]), timeout=10)
        return await real(tx, locked, **kw)

    monkeypatch.setattr(db, "_one", delete_while_the_edit_holds_lines)
    try:
        await db.update_row(
            user_id,
            "Lines",
            {"invoice": "INV-2"},
            writer=SYNC,
            key="1b",
            organization_id=ORG,
        )
        assert await asyncio.wait_for(deleting[0], timeout=10) == 2
    finally:
        await _settle(deleting)

    lines = {r.key: r.values["invoice"] for r in await _rows(user_id, "Lines")}
    assert lines == {"1b": invoices["INV-2"], "2a": invoices["INV-2"]}
    assert [r.key for r in await _rows(user_id, "Invoices")] == ["INV-2"]


async def test_an_edit_of_a_linking_row_and_its_targets_delete_do_not_deadlock(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    deal = await _deal(
        user_id, {"deal": "Pilot", "company": "tidewell.com", "stage": "Lead"}
    )
    real = db._one
    deleting: list[asyncio.Task[int]] = []

    async def delete_while_the_edit_holds_deals(tx: Any, locked: Any, **kw: Any):
        # The edit holds Deals' collection, not yet the deal; Tidewell's delete starts.
        if not deleting:
            (me,) = await query_raw_with_schema(
                "SELECT pg_backend_pid() AS pid", client=tx
            )
            deleting.append(
                asyncio.create_task(
                    db.delete_rows(
                        user_id,
                        "Companies",
                        keys=["tidewell.com"],
                        writer=SYNC,
                        organization_id=ORG,
                    )
                )
            )
            await asyncio.wait_for(_blocked_by(me["pid"], deleting[0]), timeout=10)
        return await real(tx, locked, **kw)

    monkeypatch.setattr(db, "_one", delete_while_the_edit_holds_deals)
    try:
        await db.update_row(
            user_id,
            "Deals",
            {"stage": "Won"},
            writer=SYNC,
            key="Pilot",
            organization_id=ORG,
        )
        assert await asyncio.wait_for(deleting[0], timeout=10) == 1
    finally:
        await _settle(deleting)

    after = await db.get_row(user_id, "Deals", row_id=deal.id, organization_id=ORG)
    assert after is not None
    assert (after.values["company"], after.values["stage"]) == (None, "Won")


async def test_two_deletes_whose_rows_link_into_each_other_s_collection_both_finish(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    await db.create_collection(
        user_id,
        "Alpha",
        [FieldSpec(name="a", type=TEXT)],
        "a",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.create_collection(
        user_id,
        "Beta",
        [
            FieldSpec(name="b", type=TEXT),
            FieldSpec(name="alpha", type=LINK, target="Alpha"),
        ],
        "b",
        writer=OWNER,
        organization_id=ORG,
    )
    beta = SchemaChange(add_fields=[FieldSpec(name="beta", type=LINK, target="Beta")])
    await db.change_schema(user_id, "Alpha", beta, writer=OWNER, organization_id=ORG)
    await db.write_rows(
        user_id, "Alpha", [{"a": "A1"}, {"a": "A2"}], writer=SYNC, organization_id=ORG
    )
    await db.write_rows(
        user_id,
        "Beta",
        [{"b": "B1", "alpha": "A1"}, {"b": "B2"}],
        writer=SYNC,
        organization_id=ORG,
    )
    await db.update_row(
        user_id, "Alpha", {"beta": "B2"}, writer=SYNC, key="A2", organization_id=ORG
    )
    real_share, real_delete = links._share_collections, links.delete_rows
    both_hold_their_own = asyncio.Barrier(2)
    shared: list[set[str]] = []
    failed: list[Exception] = []

    async def share_once_both_hold_their_own(tx: Any, row_ids: set[str]) -> None:
        # Each delete holds its own collection, then asks for the other's.
        shared.append(row_ids)
        if len(shared) <= 2:
            await asyncio.wait_for(both_hold_their_own.wait(), timeout=10)
        await real_share(tx, row_ids)

    async def delete_noting_failures(*args: Any, **kwargs: Any) -> int:
        try:
            return await real_delete(*args, **kwargs)
        except Exception as e:
            failed.append(e)
            raise

    monkeypatch.setattr(links, "_share_collections", share_once_both_hold_their_own)
    monkeypatch.setattr(links, "delete_rows", delete_noting_failures)
    deletes = [
        asyncio.create_task(
            db.delete_rows(user_id, name, keys=[key], writer=SYNC, organization_id=ORG)
        )
        for name, key in (("Alpha", "A1"), ("Beta", "B2"))
    ]
    try:
        assert await asyncio.wait_for(asyncio.gather(*deletes), timeout=30) == [1, 1]
    finally:
        await _settle(deletes)

    (deadlocked,) = failed
    assert isinstance(deadlocked, RawQueryError) and deadlocked.meta["code"] == "40P01"
    b1 = await db.get_row(user_id, "Beta", key="B1", organization_id=ORG)
    a2 = await db.get_row(user_id, "Alpha", key="A2", organization_id=ORG)
    assert b1 is not None and a2 is not None
    assert (b1.values["alpha"], a2.values["beta"]) == (None, None)


async def test_a_hop_whose_collection_is_gone_is_left_out(
    user_id: str, crm: dict[str, str], monkeypatch: pytest.MonkeyPatch
):
    deal = await _deal(user_id, {"deal": "Annual plan", "company": "tidewell.com"})
    row = await CollectionRow.prisma().find_unique(where={"id": deal.id})
    deals = await db._find(user_id, crm["deals"], organization_id=ORG)
    assert row is not None and deals is not None
    monkeypatch.setattr(links, "collections_by_id", AsyncMock(return_value={}))

    hops = await links.hop_values(
        user_id, [row], FieldSet(stored_fields(deals.fields)), ["company.name"]
    )

    assert hops == {}


@pytest.mark.parametrize(
    "key_type,ref,expected",
    [
        (FieldType.EMAIL, "Ana@Acme.com", "ana@acme.com"),
        (FieldType.NUMBER, "ABC-1", "Field 'ref'"),
    ],
    ids=["an email key", "a number key"],
)
async def test_a_row_added_for_a_missing_link_keeps_its_key_type(
    user_id: str, key_type: FieldType, ref: str, expected: str
):
    await db.create_collection(
        user_id,
        "Targets",
        [FieldSpec(name="ref", type=key_type)],
        "ref",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.create_collection(
        user_id,
        "Sources",
        [
            FieldSpec(name="name", type=TEXT),
            FieldSpec(name="target", type=LINK, target="Targets"),
        ],
        "name",
        writer=OWNER,
        organization_id=ORG,
    )
    write = db.write_rows(
        user_id,
        "Sources",
        [{"name": "S1", "target": ref}],
        writer=SYNC,
        create_missing_links=True,
        organization_id=ORG,
    )

    if key_type is FieldType.NUMBER:
        with pytest.raises(CollectionError, match=expected):
            await write
        assert await _rows(user_id, "Targets") == []
        return
    (source,) = (await write).rows
    (target,) = await _rows(user_id, "Targets")
    assert source.values["target"] == target.id
    assert (target.key, target.values) == (expected, {"ref": expected})


async def test_a_link_target_is_found_by_any_spacing_of_its_name(user_id: str):
    leads = await db.create_collection(
        user_id,
        "Sales Leads",
        [FieldSpec(name="lead", type=TEXT)],
        writer=OWNER,
        organization_id=ORG,
    )
    calls = await db.create_collection(
        user_id,
        "Calls",
        [
            FieldSpec(name="call", type=TEXT),
            FieldSpec(name="lead", type=LINK, target="Sales   Leads"),
        ],
        writer=OWNER,
        organization_id=ORG,
    )
    pipeline = await db.create_collection(
        user_id,
        "Sales   Pipeline",
        [
            FieldSpec(name="stage", type=TEXT),
            FieldSpec(name="next", type=LINK, target="sales  pipeline"),
        ],
        writer=OWNER,
        organization_id=ORG,
    )

    assert {f.name: f.target for f in calls.fields}["lead"] == leads.id
    assert {f.name: f.target for f in pipeline.fields}["next"] == pipeline.id


async def test_a_link_field_cant_be_the_title(user_id: str, crm: dict[str, str]):
    with pytest.raises(CollectionError, match="can't be the title"):
        await db.change_schema(
            user_id,
            "Deals",
            SchemaChange(title_field="company"),
            writer=OWNER,
            organization_id=ORG,
        )


async def test_an_owned_row_refusal_crosses_the_rpc_with_its_count(user_id: str):
    client = get_database_manager_async_client()
    # Untimed: the server may still be starting, and that is not what is measured.
    await client.health_check_async()
    await _invoices_with_lines(user_id)

    with pytest.raises(OwnedRowsError) as refused:
        await asyncio.wait_for(
            client.delete_rows(
                user_id, "Invoices", keys=["INV-1"], writer=SYNC, organization_id=ORG
            ),
            timeout=20,
        )

    assert refused.value.children == 2
    assert str(refused.value) == (
        "Deleting the row would also delete the 2 rows that belong to it"
    )


async def _invoices_with_lines(user_id: str) -> dict[str, str]:
    """Invoices INV-1 and INV-2; Lines 1a and 1b owned by INV-1, 2a by INV-2."""
    await db.create_collection(
        user_id,
        "Invoices",
        [FieldSpec(name="invoice_no", type=TEXT)],
        "invoice_no",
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
        "line",
        writer=OWNER,
        organization_id=ORG,
    )
    added = await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice_no": "INV-1"}, {"invoice_no": "INV-2"}],
        writer=SYNC,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Lines",
        [
            {"line": "1a", "invoice": "INV-1"},
            {"line": "1b", "invoice": "INV-1"},
            {"line": "2a", "invoice": "INV-2"},
        ],
        writer=SYNC,
        organization_id=ORG,
    )
    return {row.key or "": row.id for row in added.rows}


async def _settle(tasks: list[asyncio.Task[Any]]) -> None:
    """A task a failed test left running stops before the next test starts."""
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
