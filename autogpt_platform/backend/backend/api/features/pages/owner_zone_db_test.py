"""A collection's times show in the owner's time zone, on a page and in its own view."""

import uuid
from datetime import date
from unittest.mock import AsyncMock, patch

import pytest
from prisma.models import User

from backend.api.features.collections import routes
from backend.data.collections import db
from backend.data.collections.model import OWNER, CollectionInfo, FieldSpec, FieldType
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer, acting_in

from .collection_design import (
    CollectionActivitySection,
    CollectionSource,
    CollectionTableSection,
)
from .collection_resolve import resolve_collection
from .design import PageDesign
from .resolve import owner_zone
from .resolved import PageCollectionTable
from .row_sources import CollectionRowSource
from .service import check, resolve_page
from .sources import PageSources

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.mark.parametrize("kind", ["collection_table", "collection_activity"])
async def test_a_page_section_shows_its_date_column_in_the_owners_zone(
    server: SpinTestServer, kind: str
):
    user_id, info = await _meetings_in_tokyo()
    source = CollectionSource(type="collection", id=info.id)
    section = (
        CollectionTableSection(
            kind="collection_table", source=source, columns=["name", "at"]
        )
        if kind == "collection_table"
        else CollectionActivitySection(kind="collection_activity", source=source)
    )

    drawn = await resolve_collection(
        0,
        section,
        CollectionRowSource(info, organization_id=ORG),
        PageSources(collections={info.id: info}, organization_id=ORG),
        user_id,
        date(2026, 11, 17),
        await owner_zone(user_id),
    )

    assert [(c.field, c.zone) for c in drawn.columns] == [
        ("name", None),
        ("at", "Asia/Tokyo"),
    ]


async def test_a_page_table_and_the_collection_view_carry_the_owners_zone(
    server: SpinTestServer,
):
    user_id, info = await _meetings_in_tokyo()
    design = PageDesign.model_validate(
        {
            "title": "Meetings",
            "sections": [
                {
                    "kind": "collection_table",
                    "source": {"type": "collection", "id": info.id},
                    "columns": ["name", "at"],
                }
            ],
        }
    )

    with (
        patch(
            "backend.api.features.pages.sources.is_feature_enabled",
            AsyncMock(return_value=True),
        ),
        patch.object(routes, "is_feature_enabled", AsyncMock(return_value=True)),
    ):
        page = await resolve_page(
            user_id, design, (await check(user_id, design, organization_id=ORG))[0]
        )
        view = await routes.get_collection(
            info.id, ctx=acting_in(ORG)({"sub": user_id})
        )

    (table,) = page.sections
    assert isinstance(table, PageCollectionTable)
    assert [(c.field, c.zone) for c in table.columns] == [
        ("name", None),
        ("at", "Asia/Tokyo"),
    ]
    assert view.zone == "Asia/Tokyo"


async def _meetings_in_tokyo() -> tuple[str, CollectionInfo]:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"page-zone-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Noor",
        }
    )
    # Before any read: the user lookup is cached for five minutes.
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
        organization_id=ORG,
    )
    return user.id, info
