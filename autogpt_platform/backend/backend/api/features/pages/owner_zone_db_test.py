"""A page's date columns carry the owner's time zone, which the page shows times in."""

import uuid
from datetime import date

import pytest
from prisma.models import User

from backend.data.collections import db
from backend.data.collections.model import OWNER, FieldSpec, FieldType
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from .collection_design import CollectionSource, CollectionTableSection
from .collection_resolve import resolve_collection
from .resolve import owner_zone
from .row_sources import CollectionRowSource
from .sources import PageSources

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_a_page_table_shows_its_date_column_in_the_owners_zone(
    server: SpinTestServer,
):
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"page-zone-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Noor",
        }
    )
    await User.prisma().update(where={"id": user.id}, data={"timezone": "Asia/Tokyo"})
    info = await db.create_collection(
        user.id,
        "Meetings",
        [
            FieldSpec(name="name", type=FieldType.TEXT),
            FieldSpec(name="at", type=FieldType.DATE),
        ],
        key_field="name",
        writer=OWNER,
    )
    section = CollectionTableSection(
        kind="collection_table",
        source=CollectionSource(type="collection", id=info.id),
        columns=["name", "at"],
    )

    drawn = await resolve_collection(
        0,
        section,
        CollectionRowSource(info),
        PageSources(collections={info.id: info}),
        user.id,
        date(2026, 11, 17),
        await owner_zone(user.id),
    )

    assert [(c.field, c.zone) for c in drawn.columns] == [
        ("name", None),
        ("at", "Asia/Tokyo"),
    ]
