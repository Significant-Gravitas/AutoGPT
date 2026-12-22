from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import SubmissionStatus

from backend.data import graph


@pytest.mark.asyncio
async def test_a_store_listing_alone_never_opens_a_graph(mocker) -> None:
    """Reading a graph has no marketplace fallback (#14205): even with a live
    listing, a caller without the graph gets nothing and the store is not
    read."""
    store_client = MagicMock(find_first=AsyncMock(return_value=MagicMock()))
    mocker.patch.object(graph.StoreListingVersion, "prisma", return_value=store_client)

    assert await graph.get_graph("graph-1", version=3, user_id=None) is None

    store_client.find_first.assert_not_awaited()


@pytest.mark.asyncio
async def test_marketplace_execution_permission_requires_live_public_version(
    mocker,
) -> None:
    store_client = MagicMock(find_first=AsyncMock(return_value=None))
    mocker.patch.object(graph.StoreListingVersion, "prisma", return_value=store_client)

    assert await graph.is_graph_published_in_marketplace("graph-1", 3) is False

    store_client.find_first.assert_awaited_once_with(
        where={
            "agentGraphId": "graph-1",
            "agentGraphVersion": 3,
            "submissionStatus": SubmissionStatus.APPROVED,
            "isDeleted": False,
            # Not `isAvailable`: an approved listing's sub-workflows are
            # published unavailable, and its installers' runs still start them.
            "StoreListing": {"is": {"isDeleted": False}},
        }
    )
