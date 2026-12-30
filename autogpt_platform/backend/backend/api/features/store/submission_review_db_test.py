"""Direct Marketplace moderation and fallback selection against PostgreSQL."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock
from uuid import uuid4

import prisma.enums
import prisma.models
import pytest

from backend.api.features.library.db import (
    is_store_listing_version_available_for_install,
)
from backend.api.features.store import db as store_db
from backend.api.features.store.marketplace_db_test_helpers import (
    APPROVED,
    PENDING,
    REJECTED,
    approve,
    clean_up,
    overlap_reviews,
    reject,
    seed_creator,
    seed_listing,
    submit,
    wait_for_blocked_statement,
)
from backend.data.db import transaction
from backend.util.exceptions import ConflictError, DatabaseError, NotFoundError


@pytest.mark.asyncio(loop_scope="session")
async def test_live_version_can_be_installed_while_the_next_one_is_embedding(
    server, monkeypatch
):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        live, pending = await seed_listing(graph_id, owner, [APPROVED, PENDING])
        install_checks = []

        async def install_during_embedding(**kwargs):
            async with transaction() as tx:
                install_checks.append(
                    await is_store_listing_version_available_for_install(
                        live, tx=tx, lock_rows=True
                    )
                )

        monkeypatch.setattr(store_db, "ensure_embedding", install_during_embedding)
        async with asyncio.timeout(15):
            await approve(pending, owner)
        assert install_checks == [True]
        page = await store_db.get_store_agent_details(owner, graph_id)
        assert page.active_version_id == pending
    finally:
        await clean_up(owner, [graph_id])


@pytest.mark.asyncio(loop_scope="session")
async def test_rejection_of_a_submission_deleted_during_review(server, monkeypatch):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        live, pending = await seed_listing(graph_id, owner, [APPROVED, PENDING])
        versions = prisma.models.StoreListingVersion.prisma()
        read = type(versions).find_unique
        # Once: the delete reads the version the same way, and must not
        # re-enter the hook.
        deleted = False

        async def delete_after_read(actions, **kwargs):
            nonlocal deleted
            version = await read(actions, **kwargs)
            if (
                not deleted
                and version
                and version.id == pending
                and "AgentGraph" in kwargs.get("include", {})
            ):
                deleted = True
                await store_db.delete_store_submission_or_raise(owner, pending)
            return version

        with monkeypatch.context() as overlap:
            overlap.setattr(type(versions), "find_unique", delete_after_read)
            with pytest.raises(ConflictError, match="Refresh"):
                await reject(pending, owner)

        with pytest.raises(NotFoundError):
            await reject(pending, owner)
        assert await versions.find_unique(where={"id": pending}) is None
        page = await store_db.get_store_agent_details(owner, graph_id)
        assert page.active_version_id == live
    finally:
        await clean_up(owner, [graph_id])


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    ("available", "deleted"), [(False, False), (True, True)], ids=["hidden", "deleted"]
)
async def test_rejection_serves_the_newest_remaining_public_version(
    server, available: bool, deleted: bool
):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        _, older, fallback, unlisted, live = await seed_listing(
            graph_id, owner, [APPROVED] * 5
        )
        await prisma.models.StoreListing.prisma().update(
            where={"agentGraphId": graph_id},
            data={"ActiveVersion": {"connect": {"id": live}}},
        )
        await prisma.models.StoreListingVersion.prisma().update(
            where={"id": unlisted},
            data={"isAvailable": available, "isDeleted": deleted},
        )

        await reject(older, owner)
        assert (
            await store_db.get_store_agent_details(owner, graph_id)
        ).active_version_id == live

        await reject(live, owner)
        page = await store_db.get_store_agent_details(owner, graph_id)
        assert page.active_version_id == fallback
    finally:
        await clean_up(owner, [graph_id])


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    ("listed", "remaining_available"),
    [(True, False), (False, False), (False, True)],
    ids=["published", "hidden-only", "unlisted-with-available-version"],
)
async def test_rejection_can_leave_an_approved_version_without_publishing_it(
    server, listed: bool, remaining_available: bool
):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        first, remaining = await seed_listing(graph_id, owner, [APPROVED, APPROVED])
        listings = prisma.models.StoreListing.prisma()
        versions = prisma.models.StoreListingVersion.prisma()
        await versions.update(where={"id": first}, data={"isAvailable": listed})
        await versions.update(
            where={"id": remaining}, data={"isAvailable": remaining_available}
        )
        if not listed:
            await listings.update(
                where={"agentGraphId": graph_id},
                data={"ActiveVersion": {"disconnect": True}},
            )

        for version_id, approval_remains in [(first, True), (remaining, False)]:
            await reject(version_id, owner)
            listing = await listings.find_unique_or_raise(
                where={"agentGraphId": graph_id}
            )
            assert listing.activeVersionId is None
            assert listing.hasApprovedVersion is approval_remains
            with pytest.raises(NotFoundError):
                await store_db.get_store_agent_details(owner, graph_id)
    finally:
        await clean_up(owner, [graph_id])


@pytest.mark.asyncio(loop_scope="session")
async def test_rejection_commits_the_verdict_and_public_pointer_together(
    server, monkeypatch
):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        live, survivor, newest = await seed_listing(graph_id, owner, [APPROVED] * 3)
        with pytest.raises(DatabaseError):
            await reject(live, f"missing-reviewer-{tag}")
        page = await store_db.get_store_agent_details(owner, graph_id)
        assert page.active_version_id == live

        await overlap_reviews(
            monkeypatch, lambda: reject(newest, owner), lambda: reject(live, owner)
        )
        page = await store_db.get_store_agent_details(owner, graph_id)
        assert page.active_version_id == survivor
    finally:
        await clean_up(owner, [graph_id])


@pytest.mark.asyncio(loop_scope="session")
async def test_rejection_and_replacement_of_the_same_pending_submission(
    server, monkeypatch
):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        live, pending = await seed_listing(graph_id, owner, [APPROVED, PENDING])
        versions = prisma.models.StoreListingVersion.prisma()
        create_version = type(versions).create
        ready_to_insert = asyncio.Event()

        async def insert_after_rejection_waits(actions, **kwargs):
            ready_to_insert.set()
            await wait_for_blocked_statement(actions._client)
            return await create_version(actions, **kwargs)

        monkeypatch.setattr(type(versions), "create", insert_after_rejection_waits)
        async with asyncio.timeout(15), asyncio.TaskGroup() as requests:
            replacing = requests.create_task(
                store_db.create_store_submission(
                    owner, graph_id, 1, graph_id, graph_id, "Replacement"
                )
            )
            await ready_to_insert.wait()
            requests.create_task(reject(pending, owner))

        old = await versions.find_unique_or_raise(where={"id": pending})
        new = await versions.find_unique_or_raise(
            where={"id": replacing.result().listing_version_id}
        )
        assert old.isDeleted and old.submissionStatus == REJECTED
        assert not new.isDeleted and new.submissionStatus == PENDING
        assert (
            await store_db.get_store_agent_details(owner, graph_id)
        ).active_version_id == live
    finally:
        await clean_up(owner, [graph_id])


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "delete_replaced", [False, True], ids=["superseded", "removed"]
)
async def test_approval_refuses_a_submission_replaced_during_review(
    server, monkeypatch, delete_replaced: bool
):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        live, pending = await seed_listing(graph_id, owner, [APPROVED, PENDING])
        get_sub_graphs = store_db.get_sub_graphs
        # Once: the replacement's own submission reads sub-graphs too, and
        # must not re-enter the hook.
        replaced = False

        async def replace_after_review_read(graph):
            nonlocal replaced
            if not replaced:
                replaced = True
                await submit(owner, graph_id)
                if delete_replaced:
                    await store_db.delete_store_submission_or_raise(owner, pending)
            return await get_sub_graphs(graph)

        embedding = AsyncMock()
        monkeypatch.setattr(store_db, "ensure_embedding", embedding)
        # A replaced submission is a conflict; a removed one is no longer
        # there to approve when the review reads it again.
        refused = NotFoundError if delete_replaced else ConflictError
        with monkeypatch.context() as overlap:
            overlap.setattr(store_db, "get_sub_graphs", replace_after_review_read)
            with pytest.raises(refused):
                await approve(pending, owner)

        versions = prisma.models.StoreListingVersion.prisma()
        old = await versions.find_unique(where={"id": pending})
        if delete_replaced:
            assert old is None
        else:
            assert old and old.isDeleted and old.submissionStatus == PENDING
            embedding.reset_mock()
            with pytest.raises(ConflictError):
                await approve(pending, owner)
            embedding.assert_not_awaited()
        assert (
            await store_db.get_store_agent_details(owner, graph_id)
        ).active_version_id == live
        replacement = await versions.find_first_or_raise(
            where={
                "agentGraphId": graph_id,
                "isDeleted": False,
                "submissionStatus": PENDING,
            }
        )
        await approve(replacement.id, owner)
        assert (
            await store_db.get_store_agent_details(owner, graph_id)
        ).active_version_id == replacement.id
    finally:
        await clean_up(owner, [graph_id])


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("changes_summary_only", [False, True])
async def test_approval_refuses_a_submission_edited_during_review(
    server, monkeypatch, changes_summary_only
):
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        live, pending = await seed_listing(graph_id, owner, [APPROVED, PENDING])
        get_sub_graphs = store_db.get_sub_graphs
        versions = prisma.models.StoreListingVersion.prisma()

        async def edit_after_review_read(graph):
            if changes_summary_only:
                await versions.update(
                    where={"id": pending},
                    data={"changesSummary": "Updated release notes"},
                )
            else:
                await store_db.edit_store_submission(
                    owner, pending, name="Edited", sub_heading="Edited"
                )
            return await get_sub_graphs(graph)

        monkeypatch.setattr(store_db, "ensure_embedding", AsyncMock())
        with monkeypatch.context() as overlap:
            overlap.setattr(store_db, "get_sub_graphs", edit_after_review_read)
            with pytest.raises(ConflictError, match="changed during review"):
                await approve(pending, owner)

        edited = await versions.find_unique_or_raise(where={"id": pending})
        assert edited.submissionStatus == PENDING
        if changes_summary_only:
            assert edited.changesSummary == "Updated release notes"
        else:
            assert edited.name == "Edited"
        page = await store_db.get_store_agent_details(owner, graph_id)
        assert page.active_version_id == live

        await approve(pending, owner)
        page = await store_db.get_store_agent_details(owner, graph_id)
        assert (page.active_version_id, page.agent_name) == (pending, edited.name)
    finally:
        await clean_up(owner, [graph_id])


@pytest.mark.asyncio(loop_scope="session")
async def test_approval_refuses_an_edit_made_while_the_review_starts_again(
    server, monkeypatch
):
    """A sub-workflow change sends the review back to read the listing again.
    An edit that lands before that read is still one made after the review
    arrived, so the approval is refused, as for an edit within one attempt."""
    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        live, pending = await seed_listing(graph_id, owner, [APPROVED, PENDING])
        versions = prisma.models.StoreListingVersion.prisma()
        read = type(versions).find_unique
        get_sub_graphs = store_db.get_sub_graphs
        attachment_barriers = store_db.agent_graph_attachment_barriers
        # Keyed on what the review is doing, not on how many reads it makes:
        # whether an attempt holds its locks, whether one was told the
        # sub-workflows changed, and whether the creator has edited since.
        locked = swapped = edited = False

        @asynccontextmanager
        async def held_by_an_attempt(graph_ids):
            nonlocal locked
            async with attachment_barriers(graph_ids):
                locked = True
                try:
                    yield
                finally:
                    locked = False

        async def composition_changes_under_the_first_lock(graph):
            nonlocal swapped
            sub_graphs = await get_sub_graphs(graph)
            if not locked or swapped:
                return sub_graphs
            # The first attempt's locked read: the creator swapped in a
            # sub-workflow since its first read, so the review starts again.
            swapped = True
            return [
                *sub_graphs,
                graph.model_copy(update={"version": graph.version + 1}),
            ]

        async def edit_before_the_next_attempt_reads(actions, **kwargs):
            nonlocal edited
            if (
                swapped
                and not locked
                and not edited
                and kwargs.get("where") == {"id": pending}
                and "AgentGraph" in kwargs.get("include", {})
            ):
                # The first attempt has let go of its locks; the next one is
                # about to read the listing again.
                edited = True
                await store_db.edit_store_submission(
                    owner, pending, name="Edited", sub_heading="Edited"
                )
            return await read(actions, **kwargs)

        monkeypatch.setattr(store_db, "ensure_embedding", AsyncMock())
        with monkeypatch.context() as overlap:
            overlap.setattr(
                store_db, "agent_graph_attachment_barriers", held_by_an_attempt
            )
            overlap.setattr(
                store_db, "get_sub_graphs", composition_changes_under_the_first_lock
            )
            overlap.setattr(
                type(versions), "find_unique", edit_before_the_next_attempt_reads
            )
            with pytest.raises(ConflictError, match="changed during review"):
                await approve(pending, owner)

        assert swapped and edited, "the review never started again"
        edited_version = await versions.find_unique_or_raise(where={"id": pending})
        assert (edited_version.submissionStatus, edited_version.name) == (
            PENDING,
            "Edited",
        )
        page = await store_db.get_store_agent_details(owner, graph_id)
        assert page.active_version_id == live
    finally:
        await clean_up(owner, [graph_id])


@pytest.mark.asyncio(loop_scope="session")
async def test_an_edit_refuses_a_submission_approved_since_its_check(
    server, monkeypatch
):
    from backend.api.features.store import exceptions as store_exceptions

    tag = uuid4().hex[:12]
    owner = await seed_creator(tag, avatar_url="")
    graph_id = f"graph-{tag}"
    try:
        [pending] = await seed_listing(graph_id, owner, [PENDING])
        versions = prisma.models.StoreListingVersion.prisma()
        read = type(versions).find_first
        approved_after_read = False

        async def approve_after_read(actions, **kwargs):
            nonlocal approved_after_read
            version = await read(actions, **kwargs)
            if version and version.id == pending and not approved_after_read:
                approved_after_read = True
                await approve(pending, owner)
            return version

        monkeypatch.setattr(store_db, "ensure_embedding", AsyncMock())
        with monkeypatch.context() as overlap:
            overlap.setattr(type(versions), "find_first", approve_after_read)
            with pytest.raises(store_exceptions.InvalidOperationError):
                await store_db.edit_store_submission(
                    owner, pending, name="Edited", sub_heading="Edited"
                )

        assert approved_after_read
        stored = await versions.find_unique_or_raise(where={"id": pending})
        assert (stored.submissionStatus, stored.name) == (APPROVED, graph_id)
        page = await store_db.get_store_agent_details(owner, graph_id)
        assert (page.active_version_id, page.agent_name) == (pending, graph_id)
    finally:
        await clean_up(owner, [graph_id])
