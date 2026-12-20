"""Concurrent Marketplace version allocation against PostgreSQL."""

import asyncio
from unittest.mock import AsyncMock
from uuid import uuid4

import prisma.models
import pytest

from backend.api.features.library.db import (
    is_store_listing_version_available_for_install,
)
from backend.api.features.store import db as store_db
from backend.api.features.store.marketplace_db_test_helpers import (
    APPROVED,
    PENDING,
    add_dependency,
    approve,
    clean_up,
    seed_creator,
    seed_listing,
    submit,
    wait_for_blocked_statement,
)
from backend.data.db import transaction
from backend.data.graph import Graph, create_graph
from backend.util.exceptions import ConflictError


async def _overlap_submission(monkeypatch, owner, graph_id, second):
    """Keep the creator's insert uncommitted until the other writer blocks."""
    actions = type(prisma.models.StoreListingVersion.prisma())
    create = actions.create
    inserted = asyncio.Event()

    async def hold_first_insert(client, **kwargs):
        version = await create(client, **kwargs)
        if not inserted.is_set():
            inserted.set()
            await wait_for_blocked_statement(client._client)
        return version

    monkeypatch.setattr(actions, "create", hold_first_insert)
    async with asyncio.timeout(15), asyncio.TaskGroup() as requests:
        first = requests.create_task(submit(owner, graph_id))
        await inserted.wait()
        other = requests.create_task(second())
    return first.result(), other.result()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("listed", [False, True], ids=["first", "live"])
async def test_concurrent_submissions_keep_only_the_newest_pending(
    server, monkeypatch, listed: bool
):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        if listed:
            [live] = await seed_listing(graph_id, owner, [APPROVED])
        else:
            await create_graph(
                Graph(id=graph_id, name=graph_id, description="test"), owner
            )

        async def submit_again():
            if listed:
                async with transaction() as tx:
                    assert await is_store_listing_version_available_for_install(
                        live, tx=tx, lock_rows=True
                    )
            return await submit(owner, graph_id)

        first, second = await _overlap_submission(
            monkeypatch, owner, graph_id, submit_again
        )
        assert (first.listing_version, second.listing_version) == (
            (2, 3) if listed else (1, 2)
        )
        versions = prisma.models.StoreListingVersion.prisma()
        previous = await versions.find_unique_or_raise(
            where={"id": first.listing_version_id}
        )
        assert previous.isDeleted
        [pending] = await versions.find_many(
            where={
                "agentGraphId": graph_id,
                "submissionStatus": PENDING,
                "isDeleted": False,
            }
        )
        assert pending.id == second.listing_version_id
    finally:
        await clean_up(owner, [graph_id])


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("listed", [False, True], ids=["first", "superseded"])
async def test_parent_review_keeps_the_concurrent_submission_pending(
    server, monkeypatch, listed: bool
):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    parent, child = f"parent-{tag}", f"child-{tag}"
    versions = prisma.models.StoreListingVersion.prisma()
    try:
        [parent_id] = await seed_listing(parent, owner, [PENDING])
        if listed:
            [old] = await seed_listing(child, owner, [PENDING])
            await versions.update(where={"id": old}, data={"isDeleted": True})
        else:
            await create_graph(Graph(id=child, name=child, description="test"), owner)
        await add_dependency(parent, child)
        monkeypatch.setattr(store_db, "ensure_embedding", AsyncMock())

        async def review_parent():
            with pytest.raises(ConflictError, match="changed during review"):
                await approve(parent_id, owner)

        submitted, _ = await _overlap_submission(
            monkeypatch, owner, child, review_parent
        )
        [pending] = await versions.find_many(
            where={"agentGraphId": child, "isDeleted": False}
        )
        assert pending.id == submitted.listing_version_id
        assert pending.submissionStatus == PENDING
        assert pending.isAvailable
        assert not await is_store_listing_version_available_for_install(pending.id)
        original = await versions.find_unique_or_raise(where={"id": parent_id})
        assert original.submissionStatus == PENDING

        # The creator's verdict now satisfies the next parent review without
        # creating a second approval or hiding the original submission.
        await approve(pending.id, owner)
        await approve(parent_id, owner)
        assert await is_store_listing_version_available_for_install(pending.id)
        assert (
            await store_db.get_store_agent_details(owner, parent)
        ).active_version_id == parent_id
        assert (
            await versions.count(where={"agentGraphId": child, "isDeleted": False}) == 1
        )
    finally:
        await clean_up(owner, [parent, child])
