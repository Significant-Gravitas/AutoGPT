"""Saved views against a real Postgres: kept, capped, and carried by schema changes."""

import uuid

import pytest

from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

from . import db
from .model import (
    OWNER,
    CollectionError,
    CollectionNotFoundError,
    Condition,
    FieldSpec,
    FieldType,
    Sort,
)
from .schema import FieldRename, SchemaChange
from .views import MAX_VIEWS, ViewSpec

# The organization every collection and page here is made in.
ORG = "org-pages-test"

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _user(name: str) -> str:
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"views-{uuid.uuid4().hex[:8]}@example.com",
            "name": name,
        }
    )
    return user.id


@pytest.fixture
async def deals(server: SpinTestServer) -> tuple[str, str]:
    user_id = await _user("Dana")
    created = await db.create_collection(
        user_id,
        "Deals",
        [
            FieldSpec(name="deal", type=FieldType.TEXT),
            FieldSpec(name="stage", type=FieldType.SELECT, options=["Open", "Won"]),
            FieldSpec(name="amount", type=FieldType.NUMBER),
            FieldSpec(name="owner", type=FieldType.TEXT),
        ],
        key_field="deal",
        writer=OWNER,
        organization_id=ORG,
    )
    return user_id, created.id


BIG_OPEN = ViewSpec(
    name="Big open deals",
    conditions=[
        Condition(field="AMOUNT", op="gt", value=1000),
        Condition(field="stage", op="is", value="Open"),
    ],
    sort=Sort(field="amount", direction="desc"),
    hidden=["owner"],
)
BY_STAGE = ViewSpec(name="By stage", kind="board", group_by="stage", card_title="deal")


async def test_a_saved_view_names_fields_as_the_collection_does(
    deals: tuple[str, str],
) -> None:
    user_id, collection_id = deals

    saved = await db.save_view(user_id, collection_id, BIG_OPEN, organization_id=ORG)

    [kept] = await db.list_views(user_id, collection_id, organization_id=ORG)
    assert kept == saved
    assert [c.field for c in kept.conditions] == ["amount", "stage"]


async def test_renaming_a_field_renames_it_in_every_view(
    deals: tuple[str, str],
) -> None:
    user_id, collection_id = deals
    await db.save_view(user_id, collection_id, BIG_OPEN, organization_id=ORG)
    await db.save_view(user_id, collection_id, BY_STAGE, organization_id=ORG)

    await db.change_schema(
        user_id,
        collection_id,
        SchemaChange(
            rename_fields=[
                FieldRename(field="stage", to="status"),
                FieldRename(field="amount", to="value"),
            ]
        ),
        writer=OWNER,
        organization_id=ORG,
    )

    big, board = await db.list_views(user_id, collection_id, organization_id=ORG)
    assert [c.field for c in big.conditions] == ["value", "status"]
    assert big.sort == Sort(field="value", direction="desc")
    assert board.group_by == "status"


async def test_removing_a_field_takes_it_out_of_views_and_drops_a_board_on_it(
    deals: tuple[str, str],
) -> None:
    user_id, collection_id = deals
    await db.save_view(user_id, collection_id, BIG_OPEN, organization_id=ORG)
    await db.save_view(user_id, collection_id, BY_STAGE, organization_id=ORG)

    await db.change_schema(
        user_id,
        collection_id,
        SchemaChange(remove_fields=["stage", "owner"]),
        writer=OWNER,
        organization_id=ORG,
    )

    [big] = await db.list_views(user_id, collection_id, organization_id=ORG)
    assert [c.field for c in big.conditions] == ["amount"]
    assert big.hidden == []


@pytest.mark.parametrize(
    "spec, refused",
    [
        (
            ViewSpec(name="Nope", conditions=[Condition(field="budget", op="empty")]),
            "budget",
        ),
        (ViewSpec(name="Nope", kind="board", group_by="amount"), "select"),
        (
            ViewSpec(name="Nope", conditions=[Condition(field="owner", op="gt")]),
            "value",
        ),
    ],
)
async def test_a_view_the_collection_cannot_show_is_refused(
    deals: tuple[str, str], spec: ViewSpec, refused: str
) -> None:
    user_id, collection_id = deals

    with pytest.raises(CollectionError, match=refused):
        await db.save_view(user_id, collection_id, spec, organization_id=ORG)


async def test_views_are_capped_and_named_once(deals: tuple[str, str]) -> None:
    user_id, collection_id = deals
    for n in range(MAX_VIEWS):
        await db.save_view(
            user_id, collection_id, ViewSpec(name=f"View {n}"), organization_id=ORG
        )

    with pytest.raises(CollectionError, match="up to"):
        await db.save_view(
            user_id, collection_id, ViewSpec(name="One more"), organization_id=ORG
        )
    first = (await db.list_views(user_id, collection_id, organization_id=ORG))[0]
    with pytest.raises(CollectionError, match="already exists"):
        await db.save_view(
            user_id,
            collection_id,
            ViewSpec(name="view 1"),
            view_id=first.id,
            organization_id=ORG,
        )


async def test_another_users_collection_takes_no_view(deals: tuple[str, str]) -> None:
    _, collection_id = deals
    stranger = await _user("Sam")

    with pytest.raises(CollectionNotFoundError):
        await db.save_view(stranger, collection_id, BIG_OPEN, organization_id=ORG)
    with pytest.raises(CollectionNotFoundError):
        await db.list_views(stranger, collection_id, organization_id=ORG)
