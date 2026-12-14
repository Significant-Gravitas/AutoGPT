"""Links between collections against a real Postgres: naming a row by key or
id, the link table kept with the cells, deletes that clear links or take owned
rows with them, ownership cycles, and filters through a link."""

import asyncio
import uuid
from typing import Any

import pytest
from prisma.models import CollectionRow, CollectionRowLink

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db, links
from .model import (
    CollectionError,
    Condition,
    FieldSpec,
    FieldType,
    LinkRef,
    OwnedRowsError,
    RowQuery,
    Sort,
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
        organization_id=ORG,
    )
    await db.change_schema(
        user_id, companies.id, SchemaChange(title_field="name"), organization_id=ORG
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
        organization_id=ORG,
    )
    barrier = asyncio.Barrier(2)
    real = links._add_by_key

    async def both_find_it_missing(*args: Any, **kwargs: Any):
        await asyncio.wait_for(barrier.wait(), timeout=10)
        return await real(*args, **kwargs)

    monkeypatch.setattr(links, "_add_by_key", both_find_it_missing)
    deal, contact = await asyncio.wait_for(
        asyncio.gather(
            db.write_rows(
                user_id,
                "Deals",
                [{"deal": "Intro", "company": "acme.com"}],
                writer=SYNC,
                create_missing_links=True,
                organization_id=ORG,
            ),
            db.write_rows(
                user_id,
                "Contacts",
                [{"email": "ana@acme.com", "employer": "acme.com"}],
                writer=SYNC,
                create_missing_links=True,
                organization_id=ORG,
            ),
        ),
        timeout=60,
    )

    acme = [r for r in await _rows(user_id, "Companies") if r.key == "acme.com"]
    assert len(acme) == 1
    assert deal.rows[0].values["company"] == acme[0].id
    assert contact.rows[0].values["employer"] == acme[0].id
    assert acme[0].values == {"domain": "acme.com"}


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


async def test_deleting_a_parent_deletes_the_rows_it_owns_and_nothing_else(
    user_id: str,
):
    await db.create_collection(
        user_id,
        "Invoices",
        [FieldSpec(name="invoice_no", type=TEXT)],
        "invoice_no",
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
        organization_id=ORG,
    )
    await db.write_rows(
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

    with pytest.raises(OwnedRowsError) as refused:
        await db.delete_rows(
            user_id,
            "Invoices",
            keys=["INV-1"],
            with_children=False,
            writer=SYNC,
            organization_id=ORG,
        )
    assert refused.value.children == 2
    assert len(await _rows(user_id, "Lines")) == 3

    assert (
        await db.delete_rows(
            user_id, "Invoices", keys=["INV-1"], writer=SYNC, organization_id=ORG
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

    assert (
        await db.delete_rows(
            user_id, "Tasks", keys=["Launch"], writer=SYNC, organization_id=ORG
        )
        == 3
    )


async def test_another_users_collection_and_rows_are_no_link_target(
    user_id: str, crm: dict[str, str]
):
    other = await _user()
    theirs = await db.create_collection(
        other,
        "Vendors",
        [FieldSpec(name="vendor", type=TEXT)],
        "vendor",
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
        organization_id=ORG,
    )
    assert await _link_triples(deals) == await _cell_triples(deals)
    await db.change_schema(
        user_id, deals, SchemaChange(remove_fields=["account"]), organization_id=ORG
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
