"""Concurrent Marketplace version allocation against PostgreSQL."""

import asyncio
import contextvars
from collections.abc import Awaitable, Callable
from typing import TypeVar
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
from backend.data.request_scopes import request_scope_record
from backend.util.exceptions import ConflictError

T = TypeVar("T")


async def _in_a_request(call: Callable[[], Awaitable[T]]) -> T:
    """*call* in a request of its own, as the API makes it: its access
    barriers share one transaction (`backend.data.tenancy`). Outside a
    request each workflow's barrier holds a connection of its own, and two
    overlapping writers would want more than CI's pool has."""

    async def in_a_request() -> T:
        with request_scope_record():
            return await call()

    return await asyncio.create_task(in_a_request(), context=contextvars.Context())


async def _overlap_submission(monkeypatch, owner, graph_id, second, *, live=None):
    """Keep the creator's insert uncommitted until the other writer blocks."""
    actions = type(prisma.models.StoreListingVersion.prisma())
    create = actions.create
    inserted = asyncio.Event()
    competing = asyncio.Event()

    async def hold_first_insert(client, **kwargs):
        version = await create(client, **kwargs)
        if not inserted.is_set():
            inserted.set()
            await wait_for_blocked_statement(client._client)
            # An install waiting on the insert would also look like a blocked
            # writer. It must finish before we release the first submission.
            assert competing.is_set(), "The submission blocked a live install"
        return version

    monkeypatch.setattr(actions, "create", hold_first_insert)
    async with asyncio.timeout(15), asyncio.TaskGroup() as requests:
        first = requests.create_task(_in_a_request(lambda: submit(owner, graph_id)))
        await inserted.wait()
        if live is not None:
            async with transaction() as tx:
                assert await is_store_listing_version_available_for_install(
                    live, tx=tx, lock_rows=True
                )
        competing.set()
        other = requests.create_task(_in_a_request(second))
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
        live = None
        if listed:
            [live] = await seed_listing(graph_id, owner, [APPROVED])
        else:
            await create_graph(
                Graph(id=graph_id, name=graph_id, description="test"), owner
            )

        first, second = await _overlap_submission(
            monkeypatch, owner, graph_id, lambda: submit(owner, graph_id), live=live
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


@pytest.mark.asyncio(loop_scope="session")
async def test_two_parents_can_approve_different_hidden_revisions(server, monkeypatch):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    child = f"shared-{tag}"
    try:
        for version in (1, 2):
            await create_graph(
                Graph(id=child, version=version, name=child, description="test"), owner
            )
        lock = store_db._lock_submission_version
        # Both parents see an unlisted dependency before either can insert.
        ready = asyncio.Barrier(2)

        async def together(tx, graph_id):
            await ready.wait()
            await lock(tx, graph_id)

        monkeypatch.setattr(store_db, "_lock_submission_version", together)

        async def review(version):
            async with transaction() as tx:
                graph = await tx.agentgraph.find_first_or_raise(
                    where={"id": child, "version": version}
                )
                await store_db._approve_sub_agent(
                    tx, graph, f"parent-{version}", 1, owner
                )

        async with asyncio.timeout(15), asyncio.TaskGroup() as reviews:
            reviews.create_task(review(1))
            reviews.create_task(review(2))

        versions = await prisma.models.StoreListingVersion.prisma().find_many(
            where={"agentGraphId": child}
        )
        assert len(versions) == 2
        assert {v.version for v in versions} == {1, 2}
        assert {v.agentGraphVersion for v in versions} == {1, 2}
        assert all(
            v.submissionStatus == APPROVED and not v.isAvailable for v in versions
        )
    finally:
        await clean_up(owner, [child])


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "listed, kept",
    [(False, ""), (True, "Written by the creator")],
    ids=["first", "superseded"],
)
async def test_blank_submission_after_a_parent_review_skips_hidden_text(
    server, monkeypatch, listed: bool, kept: str
):
    """A parent review appends a hidden approval first. The creator's blank
    submission still takes the next number, but keeps only text it wrote."""
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    # The hidden listing's slug comes from the first 8 characters of the id.
    parent, child = f"parent-{tag}", f"dep{tag}"
    versions = prisma.models.StoreListingVersion.prisma()
    try:
        [parent_id] = await seed_listing(parent, owner, [PENDING])
        if listed:
            [old] = await seed_listing(child, owner, [PENDING])
            await versions.update(
                where={"id": old}, data={"isDeleted": True, "description": kept}
            )
        else:
            await create_graph(Graph(id=child, name=child, description="test"), owner)
        await add_dependency(parent, child)
        monkeypatch.setattr(store_db, "ensure_embedding", AsyncMock())

        await approve(parent_id, owner)
        [hidden] = await versions.find_many(
            where={"agentGraphId": child, "isDeleted": False}
        )
        assert hidden.submissionStatus == APPROVED
        assert not hidden.isAvailable
        assert parent in hidden.description

        submitted = await submit(owner, child)
        assert submitted.listing_version == hidden.version + 1
        created = await versions.find_unique_or_raise(
            where={"id": submitted.listing_version_id}
        )
        assert created.description == kept
        assert created.submissionStatus == PENDING
        # The creator's submission supersedes no approval: the hidden one stays.
        kept_hidden = await versions.find_unique_or_raise(where={"id": hidden.id})
        assert not kept_hidden.isDeleted
        assert kept_hidden.submissionStatus == APPROVED
    finally:
        await clean_up(owner, [parent, child])
