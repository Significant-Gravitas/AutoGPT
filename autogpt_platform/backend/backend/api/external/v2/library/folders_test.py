"""A v2 folder listing reads only the credential's organization.

The query is narrowed to it (`folder_reach_where`), and `folder_reach` then
judges each folder read, so the read doesn't grow with every organization the
user is in.

A folder move names its new parent or null for the root, never "".
"""

from unittest.mock import AsyncMock

import prisma.types
import pydantic
import pytest
import pytest_mock
from prisma.enums import APIKeyPermission

from backend.api.external.v2.models import LibraryFolderMoveRequest

from ..pagination import PageRequest
from ..tenancy import TenantContext
from .folders import get_folder_tree, list_folders

_UNPINNED = TenantContext(
    user_id="user-1",
    scopes=list(APIKeyPermission),
    type="api_key",
    organization_id="org-a",
    team_id="team-a",
)
_PINNED = _UNPINNED.model_copy(update={"team_id_restriction": "team-a"})


@pytest.fixture
def reads(mocker: pytest_mock.MockFixture) -> dict[str, AsyncMock]:
    """The two folder reads, recorded, each finding no folders."""
    mocker.patch(
        "backend.api.external.v2.library.helpers.get_user_team_ids",
        new_callable=AsyncMock,
        return_value=["team-a"],
    )
    return {
        name: mocker.patch(
            f"backend.api.features.library.db.{name}",
            new_callable=AsyncMock,
            return_value=[],
        )
        for name in ("list_folders", "get_folder_tree")
    }


@pytest.mark.parametrize("auth", [_UNPINNED, _PINNED], ids=["not pinned", "pinned"])
async def test_a_folder_listing_reads_only_the_credentials_organization(
    reads: dict[str, AsyncMock],
    auth: TenantContext,
):
    """Every folder carries an organization, so a listing asks for the
    credential's and no other."""
    reach: prisma.types.LibraryFolderWhereInput = {"organizationId": "org-a"}
    page = PageRequest(limit=50)

    await list_folders(parent_id=None, page=page, auth=auth)
    await get_folder_tree(page=page, auth=auth)

    assert reads["list_folders"].await_args.kwargs["reach"] == reach
    assert reads["get_folder_tree"].await_args.kwargs["reach"] == reach


def test_a_move_to_an_empty_parent_is_refused_and_null_is_the_root():
    """Only null moves a folder to the root: "" names no folder, and written as
    the parent it would fail the foreign key, a 500 instead of a 422."""
    with pytest.raises(pydantic.ValidationError, match="target_parent_id"):
        LibraryFolderMoveRequest(target_parent_id="")

    assert LibraryFolderMoveRequest(target_parent_id=None).target_parent_id is None
