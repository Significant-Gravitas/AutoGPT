"""Collections at size, against a real Postgres: the stored row count stays
true under concurrent writes, equality written as containment finds the same
rows the old comparison did, a cursor visits every row once while rows are
added, the GIN index serves a status filter, the export streams every page, and
Otto's summarize answers without paging."""

import asyncio
import logging
import uuid
from contextlib import nullcontext, suppress
from datetime import UTC, date, datetime, timedelta, tzinfo
from types import SimpleNamespace
from typing import Any

import pytest
from prisma.errors import RawQueryError
from prisma.models import Collection, User

from backend.api.features.collections.routes import csv_pages
from backend.copilot.tools import collections_tool

# The organization every collection and page here is made in.
from backend.data.collections.tenancy import Tenancy
from backend.data.db import query_raw_with_schema, transaction
from backend.data.db_errors import sqlstate_of
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db, limits, links
from .fields import FieldSet
from .model import (
    MAX_GROUPS,
    OWNER,
    SORT_PREFIX_CHARS,
    Aggregate,
    CollectionError,
    Condition,
    FieldSpec,
    FieldType,
    RowQuery,
    Sort,
    workflow_writer,
)
from .query import Params, where_clause
from .recompute_claim_test import DEADLOCK, TIMED_OUT, _failed

ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

SYNC = workflow_writer("graph-ticket-sync")
ODD = ['He said "hi"', '{"a": 1}', "back\\slash", "Ünïcode", "plain"]


@pytest.fixture
async def user_id(server: SpinTestServer) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"scale-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Ravi",
        }
    )
    return user.id


async def test_the_stored_count_stays_true_under_concurrent_adds_and_deletes(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    collection_id = await _tickets(user_id, 12)
    page = await db.query_rows(
        user_id, collection_id, RowQuery(limit=12), organization_id=ORG
    )
    doomed = [row.id for row in page.rows]
    # Two writers, an add and a delete, open their transactions together; the
    # pool may hold the rest back until one finishes.
    barrier = asyncio.Barrier(2)
    real_lock = db._lock
    started: set[asyncio.Task] = set()

    async def all_start_together(*args: Any, **kwargs: Any):
        task = asyncio.current_task()
        if task is not None and task not in started and len(started) < 2:
            started.add(task)
            await asyncio.wait_for(barrier.wait(), timeout=10)
        return await real_lock(*args, **kwargs)

    monkeypatch.setattr(db, "_lock", all_start_together)
    # A TaskGroup cancels and awaits the other writers when one fails.
    async with asyncio.timeout(60), asyncio.TaskGroup() as group:
        group.create_task(
            db.delete_rows(
                user_id, "Tickets", row_ids=doomed[:4], writer=SYNC, organization_id=ORG
            )
        )
        for batch in range(3):
            group.create_task(
                db.write_rows(
                    user_id,
                    "Tickets",
                    [{"ticket": f"N-{batch}-{n}"} for n in range(5)],
                    writer=SYNC,
                    organization_id=ORG,
                )
            )
        group.create_task(
            db.delete_rows(
                user_id,
                "Tickets",
                row_ids=doomed[4:7],
                writer=SYNC,
                organization_id=ORG,
            )
        )

    assert await _real_count(collection_id) == (12 + 15 - 7, 12 + 15 - 7)
    listed = await db.get_collection(user_id, collection_id, organization_id=ORG)
    assert listed is not None and listed.row_count == 20
    await db.delete_collection(user_id, collection_id, organization_id=ORG)
    assert await Collection.prisma().find_unique(where={"id": collection_id}) is None


async def test_two_writes_adding_rows_to_each_others_link_targets_both_land(
    user_id: str, monkeypatch: pytest.MonkeyPatch
):
    for name in ("Companies", "People"):
        await db.create_collection(
            user_id,
            name,
            [FieldSpec(name="key", type=FieldType.TEXT)],
            "key",
            writer=OWNER,
            organization_id=ORG,
        )
    company = FieldSpec(name="company", type=FieldType.LINK, target="Companies")
    person = FieldSpec(name="person", type=FieldType.LINK, target="People")
    for name, fields in (("Deals", [company, person]), ("Leads", [person, company])):
        title = FieldSpec(name="title", type=FieldType.TEXT)
        await db.create_collection(
            user_id, name, [title, *fields], "title", writer=OWNER, organization_id=ORG
        )
    # Each write adds the row its first link misses, then waits for the other's.
    barrier = asyncio.Barrier(2)
    real_add = links._add_by_key
    waited: set[asyncio.Task[Any]] = set()

    async def add_then_wait(*args: Any, **kwargs: Any) -> str:
        added = await real_add(*args, **kwargs)
        task = asyncio.current_task()
        if task is not None and task not in waited:
            waited.add(task)
            await asyncio.wait_for(barrier.wait(), timeout=10)
        return added

    monkeypatch.setattr(links, "_add_by_key", add_then_wait)
    rows = {
        "Deals": {"title": "Pilot", "company": "oko.studio", "person": "ana"},
        "Leads": {"title": "Ben", "person": "ben", "company": "brightline.io"},
    }
    async with asyncio.timeout(60), asyncio.TaskGroup() as group:
        for name, row in rows.items():
            group.create_task(
                db.write_rows(
                    user_id,
                    name,
                    [row],
                    writer=SYNC,
                    create_missing_links=True,
                    organization_id=ORG,
                )
            )

    for name in ("Companies", "People"):
        listed = await db.get_collection(user_id, name, organization_id=ORG)
        assert listed is not None
        assert await _real_count(listed.id) == (2, 2)


@pytest.mark.parametrize(
    "keys, refusals",
    [(("brightline.io", "tidewell.com"), 1), (("brightline.io", "brightline.io"), 0)],
    ids=["two new keys", "one new key twice"],
)
async def test_two_writes_adding_rows_to_one_full_link_target_take_turns(
    user_id: str,
    monkeypatch: pytest.MonkeyPatch,
    keys: tuple[str, str],
    refusals: int,
):
    monkeypatch.setattr(limits, "MAX_ROWS", 2)
    key = [FieldSpec(name="key", type=FieldType.TEXT)]
    await db.create_collection(
        user_id, "Companies", key, "key", writer=OWNER, organization_id=ORG
    )
    await db.write_rows(
        user_id, "Companies", [{"key": "oko.studio"}], writer=SYNC, organization_id=ORG
    )
    company = FieldSpec(name="company", type=FieldType.LINK, target="Companies")
    title = FieldSpec(name="title", type=FieldType.TEXT)
    for name in ("Deals", "Leads"):
        await db.create_collection(
            user_id, name, [title, company], "title", writer=OWNER, organization_id=ORG
        )
    # Each add has read Companies' count; the first waits there for the other.
    barrier, passed = asyncio.Barrier(2), []
    real_rows = limits.user_rows

    async def counted_then_wait(tx: Any, user: str) -> int:
        rows = await real_rows(tx, user)
        if not passed:
            with suppress(TimeoutError):
                await asyncio.wait_for(barrier.wait(), timeout=3)
            passed.append(True)
        return rows

    monkeypatch.setattr(
        links,
        "limits",
        SimpleNamespace(
            user_rows=counted_then_wait,
            refuse_when_full=limits.refuse_when_full,
            held=limits.held,
        ),
    )

    async def write(name: str, row: dict[str, Any]) -> CollectionError | None:
        try:
            await db.write_rows(
                user_id,
                name,
                [row],
                writer=SYNC,
                create_missing_links=True,
                organization_id=ORG,
            )
        except CollectionError as e:
            return e
        return None

    rows = {
        "Deals": {"title": "Pilot", "company": keys[0]},
        "Leads": {"title": "Ben", "company": keys[1]},
    }
    async with asyncio.timeout(60), asyncio.TaskGroup() as group:
        tasks = [group.create_task(write(n, r)) for n, r in rows.items()]

    refused = [str(e) for t in tasks if (e := t.result())]
    assert len(refused) == refusals
    assert all("most rows a collection takes" in e for e in refused)
    companies = await db.get_collection(user_id, "Companies", organization_id=ORG)
    assert companies is not None and await _real_count(companies.id) == (2, 2)


@pytest.mark.parametrize(
    "faults, tries, failed",
    [
        ([], 1, None),
        ([DEADLOCK], 2, None),
        ([DEADLOCK] * db.WRITE_TRIES, 3, DEADLOCK),
        ([TIMED_OUT], 1, TIMED_OUT),
    ],
    ids=[
        "no fault",
        "deadlocked once",
        "deadlocked on every try",
        "stopped by another error",
    ],
)
async def test_a_write_tries_again_only_after_a_deadlock_and_at_most_three_times(
    user_id: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    faults: list[str],
    tries: int,
    failed: str | None,
):
    """*faults* fails the write's tries in turn, after each has added its row."""
    created = await db.create_collection(
        user_id,
        "Notes",
        [FieldSpec(name="note", type=FieldType.TEXT)],
        writer=OWNER,
        organization_id=ORG,
    )
    store = db._store_fields
    stored = 0

    async def failing(*args: Any, **kwargs: Any) -> Collection:
        nonlocal stored
        updated = await store(*args, **kwargs)
        stored += 1
        if stored <= len(faults):
            raise RawQueryError(_failed(faults[stored - 1]))
        return updated

    monkeypatch.setattr(db, "_store_fields", failing)

    with pytest.raises(RawQueryError) if failed else nullcontext() as stopped:
        await db.write_rows(
            user_id, "Notes", [{"note": "Call Ana"}], writer=SYNC, organization_id=ORG
        )

    assert (sqlstate_of(stopped.value) if stopped else None) == failed
    assert stored == tries
    page = await db.query_rows(user_id, created.id, RowQuery(), organization_id=ORG)
    assert [r.values["note"] for r in page.rows] == ([] if failed else ["Call Ana"])
    gave_up = [
        r.__dict__.get("tries")
        for r in caplog.records
        if r.name == db.__name__ and r.levelno == logging.ERROR
    ]
    assert gave_up == ([db.WRITE_TRIES] if failed == DEADLOCK else [])


async def _tickets(user_id: str, count: int) -> str:
    created = await db.create_collection(
        user_id,
        "Tickets",
        [
            FieldSpec(name="ticket", type=FieldType.TEXT),
            FieldSpec(name="status", type=FieldType.SELECT, options=ODD),
            FieldSpec(name="urgent", type=FieldType.CHECKBOX),
            FieldSpec(name="points", type=FieldType.NUMBER),
        ],
        key_field="ticket",
        writer=OWNER,
        organization_id=ORG,
    )
    rows: list[dict[str, Any]] = []
    for n in range(count):
        row: dict[str, Any] = {"ticket": f"T-{n:04d}"}
        if n % 6:
            row["status"] = ODD[n % len(ODD)]
        if n % 3 == 1:
            row["urgent"] = True
        elif n % 3 == 2:
            row["urgent"] = False
        if n % 4:
            row["points"] = n % 7
        rows.append(row)
    await db.write_rows(user_id, "Tickets", rows, writer=SYNC, organization_id=ORG)
    return created.id


async def _real_count(collection_id: str) -> tuple[int, int]:
    (row,) = await query_raw_with_schema(
        'SELECT c."rowCount" AS stored, (SELECT count(*)::int FROM '
        '{schema_prefix}"CollectionRow" r WHERE r."collectionId" = c."id") AS real '
        'FROM {schema_prefix}"Collection" c WHERE c."id" = $1',
        collection_id,
    )
    return row["stored"], row["real"]


SELECT_OLD = """lower(r."data" ->> 'status') = lower($3)"""
TICKED_OLD = """(CASE WHEN jsonb_typeof(r."data" -> 'urgent') = 'boolean'
    THEN (r."data" ->> 'urgent')::boolean ELSE false END) = $3::boolean"""


async def test_containment_finds_the_rows_the_old_equality_did(user_id: str):
    collection_id = await _tickets(user_id, 90)

    for option in ODD:
        for op in ("is", "is_not"):
            new = await _new_ids(
                user_id,
                collection_id,
                RowQuery(conditions=[Condition(field="status", op=op, value=option)]),
            )
            old = await _old_ids(
                collection_id,
                user_id,
                SELECT_OLD if op == "is" else f"NOT coalesce({SELECT_OLD}, false)",
                option.upper() if option.isascii() else option,
            )
            assert new == old, (option, op)
            assert new
        chipped = await _new_ids(
            user_id, collection_id, RowQuery(chips={"status": [option, ODD[0]]})
        )
        assert chipped == await _old_ids(
            collection_id,
            user_id,
            f"({SELECT_OLD} OR lower(r.\"data\" ->> 'status') = lower($4))",
            option,
            ODD[0],
        )
    for flag in (True, False):
        for op in ("is", "is_not"):
            new = await _new_ids(
                user_id,
                collection_id,
                RowQuery(conditions=[Condition(field="urgent", op=op, value=flag)]),
            )
            old = await _old_ids(
                collection_id,
                user_id,
                TICKED_OLD if op == "is" else f"NOT coalesce({TICKED_OLD}, false)",
                "true" if flag else "false",
            )
            assert new == old, (flag, op)
            assert new


async def _old_ids(collection_id: str, user_id: str, sql: str, *args: Any) -> set[str]:
    found = await query_raw_with_schema(
        'SELECT r."id" FROM {schema_prefix}"CollectionRow" r '
        f'WHERE r."userId" = $1 AND r."collectionId" = $2 AND {sql}',
        user_id,
        collection_id,
        *args,
    )
    return {row["id"] for row in found}


async def _new_ids(user_id: str, collection_id: str, query: RowQuery) -> set[str]:
    page = await db.query_rows(
        user_id,
        collection_id,
        query.model_copy(update={"limit": 200}),
        organization_id=ORG,
    )
    return {row.id for row in page.rows}


@pytest.mark.parametrize(
    "sort",
    [None, Sort(field="points"), Sort(field="points", direction="desc")],
    ids=["newest first", "points up", "points down"],
)
async def test_a_cursor_visits_every_row_once_while_rows_are_added(
    user_id: str, sort: Sort | None
):
    collection_id = await _tickets(user_id, 130)
    before = {
        row.id
        for row in (
            await db.query_rows(
                user_id, collection_id, RowQuery(limit=200), organization_id=ORG
            )
        ).rows
    }
    seen: list[str] = []
    cursor: str | None = None
    for turn in range(10):
        page = await db.query_rows(
            user_id,
            collection_id,
            RowQuery(sort=sort, limit=50, cursor=cursor),
            organization_id=ORG,
        )
        seen += [row.id for row in page.rows]
        await db.write_rows(
            user_id,
            "Tickets",
            [{"ticket": f"late-{turn}-{n}", "points": n} for n in range(3)],
            writer=SYNC,
            organization_id=ORG,
        )
        cursor = page.next_cursor
        if cursor is None:
            break

    assert len(seen) == len(set(seen))
    assert before <= set(seen)


async def test_text_sorts_by_its_first_200_characters_then_newest_first(
    user_id: str,
):
    created = await db.create_collection(
        user_id,
        "Notes",
        [FieldSpec(name="note", type=FieldType.TEXT)],
        writer=OWNER,
        organization_id=ORG,
    )
    # Four UTF-8 bytes a character: the cursor passes the old 1,024-character limit.
    shared = "🦊" * SORT_PREFIX_CHARS
    older = await db.write_rows(
        user_id, "Notes", [{"note": shared + "a"}], writer=SYNC, organization_id=ORG
    )
    await db.write_rows(
        user_id, "Notes", [{"note": shared + "b"}], writer=SYNC, organization_id=ORG
    )
    await query_raw_with_schema(
        'UPDATE {schema_prefix}"CollectionRow" SET "createdAt" = '
        '"createdAt" - make_interval(mins => 1) WHERE "id" = $1 RETURNING "id"',
        older.rows[0].id,
    )

    by_note = Sort(field="note")
    first = await db.query_rows(
        user_id, created.id, RowQuery(sort=by_note, limit=1), organization_id=ORG
    )
    assert first.next_cursor is not None
    rest = await db.query_rows(
        user_id,
        created.id,
        RowQuery(sort=by_note, limit=1, cursor=first.next_cursor),
        organization_id=ORG,
    )

    assert [r.values["note"][-1] for r in first.rows + rest.rows] == ["b", "a"]


async def test_a_cursor_from_another_order_is_refused(user_id: str):
    collection_id = await _tickets(user_id, 60)
    page = await db.query_rows(
        user_id, collection_id, RowQuery(limit=50), organization_id=ORG
    )
    assert page.next_cursor is not None

    with pytest.raises(db.CollectionError, match="another sort order"):
        await db.query_rows(
            user_id,
            collection_id,
            RowQuery(sort=Sort(field="points"), cursor=page.next_cursor),
            organization_id=ORG,
        )
    with pytest.raises(db.CollectionError, match="isn't one this list gave"):
        await db.query_rows(
            user_id, collection_id, RowQuery(cursor="not-a-cursor"), organization_id=ORG
        )


@pytest.mark.parametrize(
    "zone, asked",
    [(None, date(2031, 3, 4)), ("Asia/Tokyo", None)],
    ids=["a day asked for", "the owner's day past their midnight"],
)
async def test_a_later_page_reads_today_as_its_first_page_did(
    user_id: str, monkeypatch: pytest.MonkeyPatch, zone: str | None, asked: date | None
):
    if zone is not None:
        # Before any read: the user lookup is cached for five minutes.
        await User.prisma().update(where={"id": user_id}, data={"timezone": zone})
    created = await db.create_collection(
        user_id,
        "Chores",
        [
            FieldSpec(name="chore", type=FieldType.TEXT),
            FieldSpec(name="due", type=FieldType.DATE),
        ],
        key_field="chore",
        writer=OWNER,
        organization_id=ORG,
    )
    await db.write_rows(
        user_id,
        "Chores",
        [{"chore": f"C-{n}", "due": "2031-03-04"} for n in range(3)]
        + [{"chore": f"N-{n}", "due": "2031-03-05"} for n in range(3)],
        writer=SYNC,
        organization_id=ORG,
    )
    due_today = [Condition(field="due", op="today")]

    # A page section reads "today" in the owner's zone; Load more names no date.
    monkeypatch.setattr(db, "datetime", _Clock)
    monkeypatch.setattr(_Clock, "at", datetime(2031, 3, 4, 14, 59, tzinfo=UTC))
    first = await db.query_rows(
        user_id,
        created.id,
        RowQuery(conditions=due_today, today=asked, limit=2),
        organization_id=ORG,
    )
    # 23:59 in Tokyo on the 4th for the first page, 00:01 on the 5th for the next.
    monkeypatch.setattr(_Clock, "at", datetime(2031, 3, 4, 15, 1, tzinfo=UTC))
    rest = await db.query_rows(
        user_id,
        created.id,
        RowQuery(conditions=due_today, cursor=first.next_cursor, limit=2),
        organization_id=ORG,
    )

    assert first.next_cursor is not None
    assert {r.key for r in first.rows + rest.rows} == {"C-0", "C-1", "C-2"}
    assert rest.total == 3


class _Clock(datetime):
    at = datetime(2031, 3, 4, 14, 59, tzinfo=UTC)

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime:
        return cls.at.astimezone(tz) if tz else cls.at.replace(tzinfo=None)


async def test_the_gin_index_serves_a_status_filter(user_id: str):
    collection_id = await _tickets(user_id, 30)
    listed = await db.get_collection(user_id, collection_id, organization_id=ORG)
    assert listed is not None
    params = Params(user_id, collection_id)
    where = where_clause(
        FieldSet(listed.fields),
        RowQuery(conditions=[Condition(field="status", op="is", value="plain")]),
        params,
    )

    # The condition alone: with a few rows the planner rightly prefers the
    # collection's btree index, so this shows the GIN index can serve it.
    condition = where.split(" AND ", 2)[2]
    async with transaction() as tx:
        await tx.execute_raw("SET LOCAL enable_seqscan = off")
        plan = await query_raw_with_schema(
            f'EXPLAIN SELECT r."id" FROM {{schema_prefix}}"CollectionRow" r '
            f"WHERE $1::text IS NOT NULL AND $2::text IS NOT NULL AND {condition}",
            *params.values,
            client=tx,
        )

    assert any("CollectionRow_data_idx" in line["QUERY PLAN"] for line in plan)


async def test_the_waiting_count_reads_only_the_rows_holding_a_value(user_id: str):
    collection_id = await _tickets(user_id, 30)
    page = await db.query_rows(
        user_id, collection_id, RowQuery(limit=1), organization_id=ORG
    )
    (first,) = page.rows
    await db.edit_row(
        user_id,
        collection_id,
        first.id,
        {"points": 7},
        based_on=first.revision,
        organization_id=ORG,
    )
    await db.update_row(
        user_id,
        "Tickets",
        {"points": 8},
        writer=SYNC,
        row_id=first.id,
        organization_id=ORG,
    )

    async with transaction() as tx:
        await tx.execute_raw("SET LOCAL enable_seqscan = off")
        plan = await query_raw_with_schema(
            "EXPLAIN " + db.WAITING_SQL, collection_id, user_id, client=tx
        )
    whole = await db.query_rows(
        user_id, collection_id, RowQuery(limit=1), organization_id=ORG
    )

    assert any(
        "CollectionRow_collectionId_held_idx" in line["QUERY PLAN"] for line in plan
    )
    assert (whole.total, whole.waiting) == (30, 1)


async def test_the_export_streams_every_row_a_page_at_a_time(user_id: str):
    collection_id = await _tickets(user_id, 450)
    listed = await db.get_collection(user_id, collection_id, organization_id=ORG)
    assert listed is not None

    chunks = [chunk async for chunk in csv_pages(user_id, listed, organization_id=ORG)]

    lines = "".join(chunks).splitlines()
    assert len(chunks) == 1 + 3
    assert lines[0] == "ticket,status,urgent,points"
    assert sorted(line.split(",")[0] for line in lines[1:]) == [
        f"T-{n:04d}" for n in range(450)
    ]


async def test_summarize_counts_and_groups_without_paging(user_id: str):
    await _tickets(user_id, 70)
    args = {
        "collection": "Tickets",
        "find": {"op": "sum", "field": "points", "group_by": "status"},
    }

    total = await collections_tool._summarize(
        user_id,
        {
            "collection": "Tickets",
            "find": {
                "op": "count",
                "conditions": [{"field": "urgent", "op": "is", "value": True}],
            },
        },
        "",
        "session",
        Tenancy(organization_id=ORG),
    )
    grouped = await collections_tool._summarize(
        user_id, args, "", "session", Tenancy(organization_id=ORG)
    )

    assert getattr(total, "value") == len([n for n in range(70) if n % 3 == 1])
    assert getattr(grouped, "groups") == await db.group_rows(
        user_id,
        "Tickets",
        "status",
        Aggregate(op="sum", field="points"),
        organization_id=ORG,
    )
    assert getattr(grouped, "groups")


async def test_a_summary_cut_at_the_group_limit_says_so(user_id: str):
    await db.create_collection(
        user_id,
        "Visits",
        [
            FieldSpec(name="visit", type=FieldType.TEXT),
            FieldSpec(name="day", type=FieldType.DATE),
        ],
        writer=OWNER,
        organization_id=ORG,
    )
    first = date(2031, 1, 1)
    await db.write_rows(
        user_id,
        "Visits",
        [
            {"visit": f"V-{n}", "day": (first + timedelta(days=n)).isoformat()}
            for n in range(MAX_GROUPS + 1)
        ],
        writer=SYNC,
        organization_id=ORG,
    )
    args = {
        "collection": "Visits",
        "find": {"op": "count", "group_by": "day", "bucket": "day"},
    }

    summary = await collections_tool._summarize(
        user_id, args, "", "session", Tenancy(organization_id=ORG)
    )

    groups, message = getattr(summary, "groups"), getattr(summary, "message")
    assert len(groups) == MAX_GROUPS
    # The oldest day is the one left out.
    assert groups[0].label == (first + timedelta(days=1)).isoformat()
    assert "for a date the newest" in message and "narrow the conditions" in message
