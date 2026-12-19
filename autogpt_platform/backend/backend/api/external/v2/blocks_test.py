"""The v2 block list as one caller sees it."""

from unittest.mock import AsyncMock

import pytest
import pytest_mock
from prisma.enums import APIKeyPermission

from backend.api.external.v2 import blocks as blocks_routes
from backend.api.external.v2.models import BlockInfo
from backend.api.external.v2.pagination import PageRequest
from backend.api.external.v2.tenancy import TenantContext
from backend.blocks.basic import StoreValueBlock
from backend.blocks.collections import AddToCollectionBlock


@pytest.mark.parametrize("flag_on", [True, False])
async def test_the_block_list_shows_a_flagged_block_only_while_its_flag_is_on(
    mocker: pytest_mock.MockFixture, flag_on: bool
):
    flagged, plain = AddToCollectionBlock(), StoreValueBlock()
    mocker.patch.object(
        blocks_routes,
        "_get_cached_blocks",
        AsyncMock(return_value=[BlockInfo.from_internal(b) for b in (flagged, plain)]),
    )
    mocker.patch(
        "backend.util.feature_flag.is_feature_enabled",
        AsyncMock(return_value=flag_on),
    )
    auth = TenantContext(
        user_id="user-1",
        scopes=[APIKeyPermission.READ_BLOCK],
        type="api_key",
        organization_id="org-1",
    )

    page = await blocks_routes.list_available_blocks(
        page=PageRequest(limit=50), auth=auth
    )

    listed = {block.id for block in page.items}
    assert plain.id in listed
    assert (flagged.id in listed) is flag_on
