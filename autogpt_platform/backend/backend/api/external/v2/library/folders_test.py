"""A v2 folder listing reads only the credential's organization.

The query is narrowed to it (`folder_reach_where`), and `folder_reach` then
judges each folder read, so the read doesn't grow with every organization the
user is in.
"""

from unittest.mock import AsyncMock

import prisma.types
import pytest
import pytest_mock
from prisma.enums import APIKeyPermission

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


@pytest.mark.parametrize(
    "auth, reach",
    [
        (_UNPINNED, {"OR": [{"organizationId": "org-a"}, {"organizationId": None}]}),
        (_PINNED, {"organizationId": "org-a"}),
    ],
    ids=[
        "not pinned: its organization and untagged folders",
        "pinned: its organization",
    ],
)
async def test_a_folder_listing_reads_only_the_credentials_organization(
    reads: dict[str, AsyncMock],
    auth: TenantContext,
    reach: prisma.types.LibraryFolderWhereInput,
):
    page = PageRequest(limit=50)

    await list_folders(parent_id=None, page=page, auth=auth)
    await get_folder_tree(page=page, auth=auth)

    assert reads["list_folders"].await_args.kwargs["reach"] == reach
    assert reads["get_folder_tree"].await_args.kwargs["reach"] == reach
