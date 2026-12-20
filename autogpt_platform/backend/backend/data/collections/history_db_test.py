"""Row history and notes against a real Postgres: the kind and the old and new
values each write path records, the cap on both, and what a delete leaves."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from prisma.models import CollectionDeletedRow, CollectionRowChange

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db, history, links, notes, trash
from .model import (
    OWNER,
    CollectionError,
    CollectionNotFoundError,
    FieldSpec,
    FieldType,
    RowChange,
    StoredChange,
    workflow_writer,
)
from .schema import SchemaChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-ledger-sync")
TEXT, NUMBER, LINK = FieldType.TEXT, FieldType.NUMBER, FieldType.LINK


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    return await _user()


@pytest.fixture
async def ledger(user_id: str) -> str:
    created = await db.create_collection(
        user_id,
        "Invoices",
        [
            FieldSpec(name="invoice", type=TEXT),
            FieldSpec(name="amount", type=NUMBER),
            FieldSpec(name="memo", type=TEXT),
        ],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": "INV-7", "amount": 3400}],
        writer=SYNC,
        organization_id=ORG,
    )
    return created.id


async def test_each_write_path_records_its_kind_with_the_old_and_new_values(
    user_id: str, ledger: str
):
    row = await db.get_row(user_id, ledger, key="INV-7", organization_id=ORG)
    assert row is not None
    edited = await db.edit_row(
        user_id,
        ledger,
        row.id,
        {"amount": 340},
        based_on=row.revision,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": "INV-7", "amount": 3500}],
        writer=SYNC,
        match_on_key=True,
        organization_id=ORG,
    )
    held = await db.get_row(user_id, ledger, row_id=row.id, organization_id=ORG)
    assert held is not None and held.pending == {"amount": 3500}
    await db.accept_pending_values(
        user_id,
        ledger,
        row.id,
        ["amount"],
        based_on=held.revision,
        organization_id=ORG,
    )

    changes = await db.row_history(user_id, ledger, row.id, organization_id=ORG)
    assert [(c.kind, c.writer) for c in changes] == [
        ("accepted", "user"),
        ("held", SYNC),
        ("changed", "user"),
        ("created", SYNC),
    ]
    assert _values(changes[0]) == {"amount": (340, 3500)}
    assert _values(changes[1]) == {"amount": (340, 3500)}
    assert _values(changes[2]) == {"amount": (3400, 340)}
    assert _values(changes[3]) == {"invoice": (None, "INV-7"), "amount": (None, 3400)}
    assert {c.row_title for c in changes} == {"INV-7"}
    assert edited.revision > row.revision


async def test_the_first_write_to_a_new_collection_names_its_rows_in_history(
    user_id: str,
):
    written = await db.write_rows(
        user_id, "Leads", [{"name": "Acme"}], writer=SYNC, organization_id=ORG
    )

    (created,) = await db.row_history(
        user_id, written.collection.id, written.rows[0].id, organization_id=ORG
    )
    assert (created.kind, created.row_title) == ("created", "Acme")


async def test_an_update_that_adds_the_first_text_field_names_its_row_in_history(
    user_id: str,
):
    written = await db.write_rows(
        user_id, "Deals", [{"amount": 900}], writer=SYNC, organization_id=ORG
    )
    row_id = written.rows[0].id

    await db.update_row(
        user_id,
        "Deals",
        {"name": "Acme"},
        writer=SYNC,
        row_id=row_id,
        organization_id=ORG,
    )

    changed, created = await db.row_history(
        user_id, written.collection.id, row_id, organization_id=ORG
    )
    assert (changed.kind, changed.row_title) == ("changed", "Acme")
    assert created.row_title == "Untitled"


async def test_keeping_my_value_records_kept_with_mine_and_the_declined_one(
    user_id: str, ledger: str
):
    row = await db.get_row(user_id, ledger, key="INV-7", organization_id=ORG)
    assert row is not None
    await db.edit_row(
        user_id,
        ledger,
        row.id,
        {"amount": 340},
        based_on=row.revision,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": "INV-7", "amount": 3700}],
        writer=SYNC,
        match_on_key=True,
        organization_id=ORG,
    )
    held = await db.get_row(user_id, ledger, row_id=row.id, organization_id=ORG)
    assert held is not None

    await db.keep_pending_values(
        user_id,
        ledger,
        row.id,
        ["amount"],
        based_on=held.revision,
        organization_id=ORG,
    )

    newest = (await db.row_history(user_id, ledger, row.id, organization_id=ORG))[0]
    assert (newest.kind, newest.writer) == ("kept", "user")
    assert _values(newest) == {"amount": (340, 3700)}


async def test_a_newer_empty_value_held_over_mine_is_recorded(
    user_id: str, ledger: str
):
    row = await db.get_row(user_id, ledger, key="INV-7", organization_id=ORG)
    assert row is not None
    await db.edit_row(
        user_id,
        ledger,
        row.id,
        {"amount": 340},
        based_on=row.revision,
        organization_id=ORG,
    )

    held = await db.update_row(
        user_id,
        "Invoices",
        {"amount": None},
        writer=SYNC,
        key="INV-7",
        organization_id=ORG,
    )

    assert held.pending == {"amount": None}
    recorded = await db.row_history(user_id, ledger, row.id, organization_id=ORG)
    (newer,) = [c for c in recorded if c.kind == "held"]
    assert newer.writer == SYNC
    assert _values(newer) == {"amount": (340, None)}


async def test_a_write_that_changes_nothing_records_nothing(user_id: str, ledger: str):
    for _ in range(3):
        await db.write_rows(
            user_id,
            "Invoices",
            [{"invoice": "INV-7", "amount": 3400}],
            writer=SYNC,
            match_on_key=True,
            organization_id=ORG,
        )
    row = await db.get_row(user_id, ledger, key="INV-7", organization_id=ORG)
    assert row is not None
    await db.edit_row(
        user_id,
        ledger,
        row.id,
        {"amount": 3400},
        based_on=row.revision,
        organization_id=ORG,
    )

    changes = await db.row_history(user_id, ledger, row.id, organization_id=ORG)
    assert [c.kind for c in changes] == ["created"]


async def test_a_row_keeps_its_newest_changes_and_drops_the_oldest(
    user_id: str, ledger: str, monkeypatch: pytest.MonkeyPatch
):
    cap = 4
    monkeypatch.setattr(history, "MAX_CHANGES_PER_ROW", cap)
    for n in range(cap):
        await db.update_row(
            user_id,
            "Invoices",
            {"memo": f"pass {n}"},
            writer=SYNC,
            key="INV-7",
            organization_id=ORG,
        )

    row = await db.get_row(user_id, ledger, key="INV-7", organization_id=ORG)
    assert row is not None
    changes = await db.row_history(user_id, ledger, row.id, organization_id=ORG)
    assert len(changes) == cap
    assert "created" not in {c.kind for c in changes}
    assert _values(changes[0]) == {"memo": (f"pass {cap - 2}", f"pass {cap - 1}")}
    stored = await CollectionRowChange.prisma().count(where={"rowId": row.id})
    assert stored == cap
    # Records of one moment, with ids that sort the newest first, go by write order.
    kept = await CollectionRowChange.prisma().find_many(
        where={"rowId": row.id}, order={"seq": "asc"}
    )
    for rank, record in enumerate(kept):
        await CollectionRowChange.prisma().update(
            where={"id": record.id},
            data={"id": f"{9 - rank}{str(uuid.uuid4())[1:]}", "at": kept[0].at},
        )
    await db.update_row(
        user_id,
        "Invoices",
        {"memo": f"pass {cap}"},
        writer=SYNC,
        key="INV-7",
        organization_id=ORG,
    )
    left = await CollectionRowChange.prisma().find_many(
        where={"rowId": row.id}, order={"seq": "asc"}
    )
    assert [r.seq for r in left[:-1]] == [r.seq for r in kept[1:]]


async def test_a_record_keeps_long_text_whole(user_id: str, ledger: str):
    memo = "x" * 2_000
    row = await db.update_row(
        user_id,
        "Invoices",
        {"memo": memo},
        writer=SYNC,
        key="INV-7",
        organization_id=ORG,
    )

    (latest, *_) = await db.row_history(user_id, ledger, row.id, organization_id=ORG)
    assert row.values["memo"] == latest.changes["memo"].new == memo
    assert latest.changes["memo"].stored is None


async def test_a_deleted_row_keeps_its_history_for_30_days(user_id: str, ledger: str):
    await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": "INV-8", "amount": 90}],
        writer=SYNC,
        organization_id=ORG,
    )
    row = await db.get_row(user_id, ledger, key="INV-7", organization_id=ORG)
    assert row is not None
    assert (
        await db.delete_rows(
            user_id, "Invoices", keys=["INV-7"], writer=SYNC, organization_id=ORG
        )
        == 1
    )

    kept = await CollectionRowChange.prisma().find_many(where={"rowId": row.id})
    assert sorted(c.kind for c in kept) == ["created", "deleted"]
    activity = await db.collection_activity(user_id, ledger, organization_id=ORG)
    assert [(c.kind, c.row_title, c.row_id, c.writer, c.row_gone) for c in activity][
        :1
    ] == [("deleted", "INV-7", row.id, SYNC, True)]
    assert [c.row_gone for c in activity if c.row_title == "INV-8"] == [False]
    assert {c.row_title for c in activity} == {"INV-7", "INV-8"}

    month_ago = datetime.now(UTC) - timedelta(days=31)
    await CollectionDeletedRow.prisma().update_many(
        where={"id": row.id}, data={"deletedAt": month_ago}
    )
    await CollectionRowChange.prisma().update_many(
        where={"rowId": row.id}, data={"at": month_ago}
    )
    await trash.purge_collection_trash()
    activity = await db.collection_activity(user_id, ledger, organization_id=ORG)
    assert [(c.kind, c.row_title) for c in activity] == [("created", "INV-8")]


async def test_a_link_records_the_title_it_named_and_its_clearing(user_id: str):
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
        [{"domain": "tidewell.com", "name": "Tidewell"}],
        writer=SYNC,
        organization_id=ORG,
    )
    deals = await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=TEXT),
            FieldSpec(name="company", type=LINK, target=companies.id),
        ],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual plan", "company": "tidewell.com"}],
        writer=SYNC,
        organization_id=ORG,
    )
    deal = await db.get_row(user_id, deals.id, key="Annual plan", organization_id=ORG)
    assert deal is not None

    await db.delete_rows(
        user_id,
        "Companies",
        keys=["tidewell.com"],
        writer=SYNC,
        session="chat-9",
        organization_id=ORG,
    )

    cleared, created = await db.row_history(
        user_id, deals.id, deal.id, organization_id=ORG
    )
    assert (cleared.kind, cleared.writer) == ("link_cleared", SYNC)
    assert cleared.session_id == "chat-9"
    assert _values(cleared) == {"company": ("Tidewell", None)}
    assert _values(created)["company"] == (None, "Tidewell")
    company_id = deal.values["company"]
    assert cleared.changes["company"].stored == StoredChange(old=company_id, new=None)
    assert created.changes["company"].stored == StoredChange(old=None, new=company_id)


@pytest.mark.parametrize("meanwhile", [False, True], ids=["before", "meanwhile"])
async def test_a_row_a_missing_link_adds_records_its_creation_once_with_its_formulas(
    user_id: str, monkeypatch: pytest.MonkeyPatch, meanwhile: bool
):
    """*meanwhile*, the formula is added after the write read Companies and
    before it adds the row."""
    label = FieldSpec(name="label", type=TEXT, formula='domain & "!"')
    companies = await db.create_collection(
        user_id,
        "Companies",
        [FieldSpec(name="domain", type=TEXT), *([] if meanwhile else [label])],
        key_field="domain",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=TEXT),
            FieldSpec(name="company", type=LINK, target=companies.id),
        ],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    real = links._collection
    added: list[bool] = []

    async def label_added_once_read(tx: Any, *args: Any) -> Any:
        found = await real(tx, *args)
        if meanwhile and found and found.id == companies.id and not added:
            added.append(True)
            add = SchemaChange(add_fields=[label])
            await db.change_schema(
                user_id, companies.id, add, writer=OWNER, organization_id=ORG
            )
        return found

    monkeypatch.setattr(links, "_collection", label_added_once_read)
    for deal in ("Annual plan", "Pilot"):
        await db.write_rows(
            user_id,
            "Deals",
            [{"deal": deal, "company": "acme.com"}],
            writer=SYNC,
            create_missing_links=True,
            organization_id=ORG,
        )

    acme = await db.get_row(user_id, companies.id, key="acme.com", organization_id=ORG)
    assert acme is not None
    changes = await db.row_history(user_id, companies.id, acme.id, organization_id=ORG)
    assert [(c.kind, c.writer, c.row_title) for c in changes] == [
        ("created", SYNC, "acme.com")
    ]
    assert _values(changes[0])["label"] == (None, "acme.com!")


async def test_a_row_a_missing_link_adds_carries_the_cause_of_the_write(user_id: str):
    # A rule's loop guard rides on the cause; a row the write created must keep it.
    companies = await db.create_collection(
        user_id,
        "Companies",
        [FieldSpec(name="domain", type=TEXT)],
        key_field="domain",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=TEXT),
            FieldSpec(name="company", type=LINK, target=companies.id),
        ],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Deals",
        [{"deal": "Annual plan", "company": "acme.com"}],
        writer=SYNC,
        create_missing_links=True,
        session="chat-7",
        organization_id=ORG,
    )

    acme = await db.get_row(user_id, companies.id, key="acme.com", organization_id=ORG)
    assert acme is not None
    (created,) = await CollectionRowChange.prisma().find_many(
        where={"rowId": acme.id, "kind": "created"}
    )
    assert created.sessionId == "chat-7"


async def test_the_row_view_counts_and_lists_the_rows_linking_here(user_id: str):
    invoices = await db.create_collection(
        user_id,
        "Invoices",
        [FieldSpec(name="invoice", type=TEXT)],
        key_field="invoice",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Invoices",
        [{"invoice": "INV-7"}, {"invoice": "INV-8"}],
        writer=SYNC,
        organization_id=ORG,
    )
    lines = await db.create_collection(
        user_id,
        "Invoice lines",
        [
            FieldSpec(name="line", type=TEXT),
            FieldSpec(name="invoice", type=LINK, target=invoices.id, owns=True),
        ],
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Invoice lines",
        [
            {"line": "Customs fee", "invoice": "INV-7"},
            {"line": "Freight", "invoice": "INV-7"},
            {"line": "Handling", "invoice": "INV-8"},
        ],
        writer=SYNC,
        organization_id=ORG,
    )

    detail = await db.row_detail(user_id, invoices.id, key="INV-7", organization_id=ORG)
    assert detail is not None
    (related,) = detail.related
    assert (
        related.collection_name,
        related.field,
        related.count,
        related.title_field,
    ) == (
        "Invoice lines",
        "invoice",
        2,
        "line",
    )
    page = await db.related_rows(
        user_id,
        invoices.id,
        detail.row.id,
        linking=lines.id,
        field="invoice",
        organization_id=ORG,
    )
    assert sorted(r.values["line"] for r in page.rows) == ["Customs fee", "Freight"]


async def test_a_row_named_by_id_is_read_even_with_a_key_its_collection_lacks(
    user_id: str,
):
    notes = await db.create_collection(
        user_id,
        "Notes",
        [FieldSpec(name="note", type=TEXT)],
        writer=OWNER,
        organization_id=ORG,
    )
    row = await db.add_row(
        user_id, notes.id, {"note": "Call the bank"}, organization_id=ORG
    )

    detail = await db.row_detail(
        user_id, notes.id, key="N-1", row_id=row.id, organization_id=ORG
    )

    assert detail is not None and detail.row.id == row.id


async def test_notes_are_kept_newest_first_capped_and_only_the_owners(
    user_id: str, ledger: str, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(notes, "MAX_NOTES_PER_ROW", 2)
    for body in [
        "Asked for a credit note.",
        "Credit note came in.",
        "Paid on the 3rd.",
    ]:
        await db.add_note(
            user_id, "Invoices", body, author=SYNC, key="INV-7", organization_id=ORG
        )
    row = await db.get_row(user_id, ledger, key="INV-7", organization_id=ORG)
    assert row is not None

    kept = await db.row_notes(user_id, ledger, row.id, organization_id=ORG)
    assert [n.body for n in kept] == ["Paid on the 3rd.", "Credit note came in."]
    assert {n.author for n in kept} == {SYNC}
    with pytest.raises(CollectionError, match="some text"):
        await db.add_note(
            user_id, "Invoices", "  ", author=SYNC, key="INV-7", organization_id=ORG
        )
    with pytest.raises(CollectionError, match="at most"):
        await db.add_note(
            user_id,
            "Invoices",
            "x" * 4_001,
            author=SYNC,
            key="INV-7",
            organization_id=ORG,
        )
    with pytest.raises(CollectionError, match="NUL"):
        await db.add_note(
            user_id, "Invoices", "a\x00b", author=SYNC, key="INV-7", organization_id=ORG
        )

    stranger = await _user()
    with pytest.raises(CollectionNotFoundError):
        await db.row_notes(stranger, ledger, row.id, organization_id=ORG)
    with pytest.raises(CollectionNotFoundError):
        await db.delete_note(stranger, ledger, row.id, kept[0].id, organization_id=ORG)
    assert (
        await db.delete_note(user_id, ledger, row.id, kept[0].id, organization_id=ORG)
        is True
    )
    assert [
        n.body for n in await db.row_notes(user_id, ledger, row.id, organization_id=ORG)
    ] == ["Credit note came in."]


def _values(change: RowChange) -> dict[str, tuple[object, object]]:
    return {name: (c.old, c.new) for name, c in change.changes.items()}


async def _user() -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"history-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ines",
        }
    )
    return user.id
