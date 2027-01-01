"""A team organization's two settings about its members' own computers: what they
read as, and what a change to them leaves alone."""

import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_mock
from prisma.models import Organization

from backend.api.features.orgs.db import get_org_computers, update_org
from backend.api.features.orgs.model import OrgResponse, UpdateOrgData
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient

ORG_ID = "org-aaa"


def _org(settings: Any, *, personal: bool = False) -> Organization:
    now = datetime(2026, 12, 1, tzinfo=UTC)
    return Organization.model_construct(
        id=ORG_ID,
        name="Acme",
        slug="acme",
        description=None,
        avatarUrl=None,
        isPersonal=personal,
        createdAt=now,
        updatedAt=now,
        deletedAt=None,
        settings=settings,
    )


@pytest.fixture
def stored(mocker: pytest_mock.MockerFixture) -> MagicMock:
    """The database, with the organization a test puts in it."""
    prisma = MagicMock()
    prisma.orgmember.count = AsyncMock(return_value=1)
    prisma.organization.update = AsyncMock()

    @asynccontextmanager
    async def tx(**_: Any):
        yield prisma

    prisma.tx = tx
    mocker.patch("backend.api.features.orgs.db.prisma", prisma)
    return prisma


def _holds(stored: MagicMock, org: Organization | None) -> None:
    stored.organization.find_unique = AsyncMock(return_value=org)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "computers", "screens"),
    [
        ({}, True, True),
        ({"memory": {"holdBuffer": False}}, True, True),
        ({"membersComputers": {}}, True, True),
        ({"membersComputers": {"allowed": None, "screensAllowed": None}}, True, True),
        ({"membersComputers": {"allowed": True, "screensAllowed": True}}, True, True),
        ({"membersComputers": {"screensAllowed": False}}, True, False),
        ({"membersComputers": {"allowed": False}}, False, False),
        (
            {"membersComputers": {"allowed": False, "screensAllowed": True}},
            False,
            False,
        ),
        # Nobody here writes these, and what can't be told from a yes is a no.
        ({"membersComputers": {"allowed": "yes"}}, False, False),
        ({"membersComputers": {"allowed": 1}}, False, False),
        ({"membersComputers": {"screensAllowed": 0}}, True, False),
        ({"membersComputers": {"screensAllowed": 1.0}}, True, False),
        ({"membersComputers": "off"}, False, False),
        ({"membersComputers": None}, True, True),
    ],
    ids=[
        "nothing-set",
        "another-setting",
        "empty",
        "null",
        "both-on",
        "screens-off",
        "computers-off",
        "screens-on-without-computers",
        "computers-not-a-boolean",
        "computers-a-number",
        "screens-not-a-boolean",
        "screens-a-number",
        "not-a-group",
        "no-group",
    ],
)
async def test_each_is_on_until_turned_off_and_screens_go_with_the_computers(
    stored: MagicMock, settings: dict[str, Any], computers: bool, screens: bool
) -> None:
    # The column gives a dict, or the text it was made with.
    for kept in (settings, json.dumps(settings)):
        _holds(stored, _org(kept))

        shown = OrgResponse.from_db(_org(kept), member_count=1)
        asked = await get_org_computers(ORG_ID)

        assert shown.members_computers_allowed is computers
        assert shown.members_screens_allowed is screens
        assert asked is not None
        assert asked.name == "Acme"
        assert (asked.computers, asked.screens) == (computers, screens)


@pytest.mark.asyncio
async def test_a_personal_organization_never_restricts_its_owner(
    stored: MagicMock,
) -> None:
    turned_off = {"membersComputers": {"allowed": False, "screensAllowed": False}}
    own = _org(turned_off, personal=True)
    _holds(stored, own)

    shown = OrgResponse.from_db(own, member_count=1)
    asked = await get_org_computers(ORG_ID)

    assert (shown.members_computers_allowed, shown.members_screens_allowed) == (
        True,
        True,
    )
    assert asked is not None and (asked.computers, asked.screens) == (True, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("deleted", [False, True])
async def test_an_organization_that_is_not_there_answers_nothing(
    stored: MagicMock, deleted: bool
) -> None:
    gone = _org({}).model_copy(update={"deletedAt": datetime.now(UTC)})
    _holds(stored, gone if deleted else None)

    assert await get_org_computers(ORG_ID) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("change", "kept"),
    [
        (
            UpdateOrgData(members_computers_allowed=False),
            {"allowed": False, "screensAllowed": False},
        ),
        (
            UpdateOrgData(members_screens_allowed=True),
            {"allowed": True, "screensAllowed": True},
        ),
        (
            UpdateOrgData(members_computers_allowed=False, memory_hold_buffer=False),
            {"allowed": False, "screensAllowed": False},
        ),
    ],
    ids=["computers", "screens", "with-another-setting"],
)
async def test_a_change_leaves_every_other_setting_as_it_was(
    stored: MagicMock, change: UpdateOrgData, kept: dict[str, bool]
) -> None:
    before = {
        "branding": {"color": "blue"},
        "memory": {"holdBuffer": True, "other": 1},
        "membersComputers": {"allowed": True, "screensAllowed": False},
    }
    _holds(stored, _org(before))

    await update_org(ORG_ID, change)

    written = stored.organization.update.await_args.kwargs["data"]["settings"].data
    held = change.memory_hold_buffer is not False
    assert written == {
        "branding": {"color": "blue"},
        "memory": {"holdBuffer": held, "other": 1},
        "membersComputers": kept,
    }


@pytest.mark.asyncio
async def test_a_rename_writes_no_settings(stored: MagicMock) -> None:
    _holds(stored, _org({"membersComputers": {"allowed": False}}))
    stored.organizationprofile.update = AsyncMock()

    await update_org(ORG_ID, UpdateOrgData(name="Renamed"))

    assert stored.organization.update.await_args.kwargs["data"] == {"name": "Renamed"}


@pytest.mark.asyncio
async def test_a_personal_organization_has_no_such_setting_to_change(
    stored: MagicMock,
) -> None:
    _holds(stored, _org({}, personal=True))

    with pytest.raises(ValueError, match="Only a team organization decides"):
        await update_org(ORG_ID, UpdateOrgData(members_computers_allowed=False))

    stored.organization.update.assert_not_awaited()


def test_ottos_executor_reads_them_through_the_database_service() -> None:
    """It has no database of its own, and every turn on a computer asks."""
    assert "get_org_computers" in DatabaseManager.__dict__
    assert "get_org_computers" in DatabaseManagerAsyncClient.__dict__
