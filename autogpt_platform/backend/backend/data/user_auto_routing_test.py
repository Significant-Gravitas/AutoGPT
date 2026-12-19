"""The automatic-routing choice kept in ``User.metadata``."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pytest_mock import MockerFixture

from backend.data import user as user_data
from backend.util.exceptions import NotFoundError


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata,expected",
    [
        ({}, True),
        (None, True),
        ({"auto_routing": True}, True),
        ({"auto_routing": False}, False),
    ],
)
async def test_routing_is_on_until_turned_off(
    mocker: MockerFixture, metadata, expected: bool
):
    mocker.patch.object(
        user_data,
        "get_user_by_id",
        new=AsyncMock(return_value=SimpleNamespace(metadata=metadata)),
    )

    assert await user_data.is_auto_routing_on("user-1") is expected


@pytest.mark.asyncio
async def test_a_person_with_no_row_yet_turned_nothing_off(mocker: MockerFixture):
    mocker.patch.object(
        user_data, "get_user_by_id", new=AsyncMock(side_effect=ValueError("none"))
    )

    assert await user_data.is_auto_routing_on("user-1") is True


@pytest.mark.asyncio
async def test_the_choice_is_saved_beside_the_rest(mocker: MockerFixture):
    row = SimpleNamespace(metadata={"kept": 1}, email="person@example.com")
    prisma = SimpleNamespace(
        find_unique=AsyncMock(return_value=row), update=AsyncMock()
    )
    mocker.patch.object(user_data, "PrismaUser").prisma.return_value = prisma
    invalidate = mocker.patch.object(
        user_data, "_invalidate_user_caches", new=AsyncMock()
    )

    await user_data.set_auto_routing("user-1", False)

    saved = prisma.update.await_args.kwargs["data"]["metadata"]
    assert saved.data == {"kept": 1, "auto_routing": False}
    invalidate.assert_awaited_once_with("user-1", "person@example.com")


@pytest.mark.asyncio
async def test_saving_for_a_person_with_no_row_fails(mocker: MockerFixture):
    prisma = SimpleNamespace(find_unique=AsyncMock(return_value=None))
    mocker.patch.object(user_data, "PrismaUser").prisma.return_value = prisma

    with pytest.raises(NotFoundError):
        await user_data.set_auto_routing("user-1", True)
