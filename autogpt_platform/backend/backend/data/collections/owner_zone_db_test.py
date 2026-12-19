"""Times read, matched and sorted in the owner's time zone, against a real Postgres."""

import uuid

import pytest
from prisma.models import User

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db
from .model import OTTO, OWNER, Condition, FieldSpec, FieldType, RowQuery, Sort

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _owner(zone: str | None) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"zone-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Noor",
        }
    )
    if zone is not None:
        # Before any read: the user lookup is cached for five minutes.
        await User.prisma().update(where={"id": user.id}, data={"timezone": zone})
    return user.id


async def _meetings(user_id: str) -> str:
    created = await db.create_collection(
        user_id,
        "Meetings",
        [
            FieldSpec(name="name", type=FieldType.TEXT),
            FieldSpec(name="at", type=FieldType.DATE),
        ],
        key_field="name",
        writer=OWNER,
        organization_id=ORG,
    )
    return created.id


async def _write_rows(user_id: str, collection_id: str, at: str) -> None:
    await db.write_rows(
        user_id,
        collection_id,
        [{"name": "Standup", "at": at}],
        writer=OTTO,
        organization_id=ORG,
    )


async def _update_row(user_id: str, collection_id: str, at: str) -> None:
    await _write_rows(user_id, collection_id, "2026-01-01")
    await db.update_row(
        user_id,
        collection_id,
        {"at": at},
        writer=OTTO,
        key="Standup",
        organization_id=ORG,
    )


async def _add_row(user_id: str, collection_id: str, at: str) -> None:
    await db.add_row(
        user_id, collection_id, {"name": "Standup", "at": at}, organization_id=ORG
    )


async def _edit_row(user_id: str, collection_id: str, at: str) -> None:
    row = await db.add_row(
        user_id, collection_id, {"name": "Standup"}, organization_id=ORG
    )
    await db.edit_row(
        user_id,
        collection_id,
        row.id,
        {"at": at},
        based_on=row.revision,
        organization_id=ORG,
    )


@pytest.mark.parametrize("write", [_write_rows, _update_row, _add_row, _edit_row])
async def test_a_time_typed_without_a_zone_is_read_in_the_owners(
    server: SpinTestServer, write
):
    user_id = await _owner("America/New_York")
    collection_id = await _meetings(user_id)

    await write(user_id, collection_id, "2026-11-17T21:00")

    (row,) = (
        await db.query_rows(user_id, collection_id, RowQuery(), organization_id=ORG)
    ).rows
    assert row.values["at"] == "2026-11-18T02:00:00Z"


@pytest.mark.parametrize("op", ["is", "lte"])
@pytest.mark.parametrize(
    "zone, matched",
    [("America/New_York", {"evening", "all day"}), (None, {"all day"})],
)
async def test_a_time_is_on_the_owners_day_when_matched_by_date(
    server: SpinTestServer, op: str, zone: str | None, matched: set[str]
):
    user_id = await _owner(zone)
    collection_id = await _meetings(user_id)
    rows = [
        {"name": "evening", "at": "2026-11-18T02:00:00Z"},
        {"name": "all day", "at": "2026-11-17"},
    ]
    await db.write_rows(user_id, collection_id, rows, writer=OTTO, organization_id=ORG)

    page = await db.query_rows(
        user_id,
        collection_id,
        RowQuery(conditions=[Condition(field="at", op=op, value="2026-11-17")]),
        organization_id=ORG,
    )

    assert {r.values["name"] for r in page.rows} == matched


@pytest.mark.parametrize(
    "zone, op, matched",
    [
        ("America/New_York", "gt", {"the 21st", "03:00Z"}),
        ("America/New_York", "lt", {"01:00Z"}),
        (None, "gt", {"the 21st", "01:00Z", "03:00Z"}),
    ],
)
async def test_a_time_bound_compares_in_the_owners_wall_time_as_the_sort_does(
    server: SpinTestServer, zone: str | None, op: str, matched: set[str]
):
    user_id = await _owner(zone)
    collection_id = await _meetings(user_id)
    rows = [
        {"name": "the 21st", "at": "2026-11-21"},
        {"name": "01:00Z", "at": "2026-11-21T01:00:00Z"},
        {"name": "03:00Z", "at": "2026-11-21T03:00:00Z"},
    ]
    await db.write_rows(user_id, collection_id, rows, writer=OTTO, organization_id=ORG)

    page = await db.query_rows(
        user_id,
        collection_id,
        RowQuery(conditions=[Condition(field="at", op=op, value="2026-11-20T21:00")]),
        organization_id=ORG,
    )

    assert {r.values["name"] for r in page.rows} == matched


async def test_a_date_sorts_among_the_times_of_its_day_where_the_owner_is(
    server: SpinTestServer,
):
    user_id = await _owner("Asia/Tokyo")
    collection_id = await _meetings(user_id)
    rows = [
        {"name": "17th, all day", "at": "2026-11-17"},
        {"name": "17th, 05:00", "at": "2026-11-16T20:00:00Z"},
        {"name": "16th, 23:00", "at": "2026-11-16T14:00:00Z"},
    ]
    await db.write_rows(user_id, collection_id, rows, writer=OTTO, organization_id=ORG)

    by_at = Sort(field="at", direction="asc")
    page = await db.query_rows(
        user_id, collection_id, RowQuery(sort=by_at), organization_id=ORG
    )
    # A cursor reads the same wall time, so paging one row at a time keeps the order.
    paged: list[str] = []
    cursor: str | None = None
    for _ in range(4):
        one = await db.query_rows(
            user_id,
            collection_id,
            RowQuery(sort=by_at, limit=1, cursor=cursor),
            organization_id=ORG,
        )
        paged += [r.values["name"] for r in one.rows]
        if (cursor := one.next_cursor) is None:
            break

    order = ["16th, 23:00", "17th, all day", "17th, 05:00"]
    assert [r.values["name"] for r in page.rows] == order
    assert paged == order
