""""Today", chart buckets and a retype read a time on the owner's day, against a real Postgres."""

import uuid
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import pytest
from prisma.models import User

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db
from .model import (
    OTTO,
    OWNER,
    Aggregate,
    Condition,
    FieldSpec,
    FieldType,
    RowQuery,
    workflow_writer,
)
from .schema import SchemaChange, TypeChange

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")

NEW_YORK = "America/New_York"


async def _owner(zone: str) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"day-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Noor",
        }
    )
    # Before any read: the user lookup is cached for five minutes.
    await User.prisma().update(where={"id": user.id}, data={"timezone": zone})
    return user.id


async def _meetings(user_id: str, at: FieldType = FieldType.DATE) -> str:
    created = await db.create_collection(
        user_id,
        "Meetings",
        [FieldSpec(name="name", type=FieldType.TEXT), FieldSpec(name="at", type=at)],
        key_field="name",
        writer=OWNER,
        organization_id=ORG,
    )
    return created.id


@pytest.mark.parametrize(
    "op, value", [("today", None), ("last_days", 1), ("this_month", None)]
)
async def test_today_is_the_owners_day_for_a_time(
    server: SpinTestServer, op: str, value: int | None
):
    user_id = await _owner(NEW_YORK)
    collection_id = await _meetings(user_id)
    rows = [
        # 30 Nov at 21:00 and 1 Dec at 09:00 in New York.
        {"name": "evening", "at": "2026-12-01T02:00:00Z"},
        {"name": "next morning", "at": "2026-12-01T14:00:00Z"},
    ]
    await db.write_rows(user_id, collection_id, rows, writer=OTTO, organization_id=ORG)

    page = await db.query_rows(
        user_id,
        collection_id,
        RowQuery(
            conditions=[Condition(field="at", op=op, value=value)],
            today=date(2026, 11, 30),
        ),
        organization_id=ORG,
    )

    assert [r.values["name"] for r in page.rows] == ["evening"]


@pytest.mark.parametrize(
    "bucket, label",
    [("day", "2026-05-31"), ("week", "2026-05-25"), ("month", "2026-05")],
)
async def test_a_chart_counts_a_time_in_the_owners_day_week_and_month(
    server: SpinTestServer, bucket, label: str
):
    user_id = await _owner(NEW_YORK)
    collection_id = await _meetings(user_id)
    # Sunday 31 May at 22:00 in New York, Monday 1 June in UTC.
    await db.write_rows(
        user_id,
        collection_id,
        [{"name": "late", "at": "2026-06-01T02:00:00Z"}],
        writer=OTTO,
        organization_id=ORG,
    )

    groups = await db.group_rows(
        user_id,
        collection_id,
        "at",
        Aggregate(op="count"),
        bucket=bucket,
        organization_id=ORG,
    )

    assert [(g.label, g.value) for g in groups] == [(label, 1)]


async def test_text_turned_into_a_date_reads_a_time_in_the_owners_zone(
    server: SpinTestServer,
):
    user_id = await _owner(NEW_YORK)
    collection_id = await _meetings(user_id, at=FieldType.TEXT)
    await db.write_rows(
        user_id,
        collection_id,
        [{"name": "standup", "at": "2026-11-17T21:00"}],
        writer=OTTO,
        organization_id=ORG,
    )

    await db.change_schema(
        user_id,
        collection_id,
        SchemaChange(change_types=[TypeChange(field="at", type=FieldType.DATE)]),
        writer=OWNER,
        organization_id=ORG,
    )

    (row,) = (
        await db.query_rows(user_id, collection_id, RowQuery(), organization_id=ORG)
    ).rows
    assert row.values["at"] == "2026-11-18T02:00:00Z"


async def test_after_text_turns_into_a_date_the_workflows_same_time_is_not_held_again(
    server: SpinTestServer,
):
    user_id = await _owner(NEW_YORK)
    collection_id = await _meetings(user_id, at=FieldType.TEXT)
    sync = workflow_writer("graph-calendar")
    first = await db.write_rows(
        user_id,
        collection_id,
        [{"name": "standup", "at": "2026-11-17T21:00"}],
        writer=sync,
        organization_id=ORG,
    )
    (row,) = first.rows
    await db.edit_row(
        user_id,
        collection_id,
        row.id,
        {"at": "2026-11-20T09:00"},
        based_on=row.revision,
        organization_id=ORG,
    )
    await db.change_schema(
        user_id,
        collection_id,
        SchemaChange(change_types=[TypeChange(field="at", type=FieldType.DATE)]),
        writer=OWNER,
        organization_id=ORG,
    )

    again = await db.update_row(
        user_id,
        collection_id,
        {"name": "standup", "at": "2026-11-17T21:00"},
        writer=sync,
        key="standup",
        organization_id=ORG,
    )

    assert (again.values["at"], again.pending) == ("2026-11-20T14:00:00Z", {})


async def test_today_is_the_owners_day_when_no_date_is_given(server: SpinTestServer):
    now = datetime.now(UTC).replace(microsecond=0)
    # At any moment one of these two is on another date than UTC.
    zone = next(
        z
        for z in ("Pacific/Kiritimati", "Pacific/Pago_Pago")
        if now.astimezone(ZoneInfo(z)).date() != now.date()
    )
    user_id = await _owner(zone)
    collection_id = await _meetings(user_id)
    await db.write_rows(
        user_id,
        collection_id,
        [{"name": "now", "at": now.strftime("%Y-%m-%dT%H:%M:%SZ")}],
        writer=OTTO,
        organization_id=ORG,
    )

    page = await db.query_rows(
        user_id,
        collection_id,
        RowQuery(conditions=[Condition(field="at", op="today")]),
        organization_id=ORG,
    )

    assert [r.values["name"] for r in page.rows] == ["now"]
