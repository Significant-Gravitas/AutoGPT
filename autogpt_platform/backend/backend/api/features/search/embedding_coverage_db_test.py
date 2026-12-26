"""What the embedding backfill lists and its coverage count counts, against the
real schema: only what can be embedded."""

import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import prisma.models
import pytest
import pytest_asyncio
from prisma.enums import ContentType, OwnerType, SubmissionStatus

from backend.api.features.orgs import db as orgs_db
from backend.api.features.search import embeddings
from backend.api.features.search.content_handlers import (
    LibraryAgentHandler,
    StoreAgentHandler,
)
from backend.data.db import prisma as db
from backend.data.tenancy import tenancy_for_new_row
from backend.executor import scheduler

ALL = 1_000_000


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    """A person with a personal organization, removed with all they made."""
    connected_here = not db.is_connected()
    if connected_here:
        await db.connect()
    user = f"coverage-{_hex()}"
    try:
        await db.user.create(data={"id": user, "email": f"{user}@example.com"})
        await orgs_db.create_personal_org(user, user, user)
        yield user
    finally:
        try:
            if db.is_connected():
                await _remove(user)
        finally:
            if connected_here and db.is_connected():
                await db.disconnect()


@pytest.fixture
def embed(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The embedding provider's double; the backfill does library entries only."""
    provider = AsyncMock(return_value=[0.1] * embeddings.EMBEDDING_DIM)
    monkeypatch.setattr(embeddings, "generate_embedding", provider)
    monkeypatch.setattr(
        embeddings, "SEARCHABLE_EMBEDDING_TYPES", [ContentType.LIBRARY_AGENT]
    )
    return provider


@pytest.mark.parametrize("owner_type", [OwnerType.TEAM, OwnerType.ORG])
@pytest.mark.asyncio(loop_scope="session")
async def test_a_shared_entry_is_neither_listed_nor_counted(
    user_id: str, owner_type: OwnerType
):
    before = await LibraryAgentHandler().get_stats()

    [shared] = await _shared_entries(user_id, 1, owner_type)
    personal = await _personal_entry(user_id)

    listed = {i.content_id for i in await LibraryAgentHandler().get_missing_items(ALL)}
    assert personal in listed
    assert shared not in listed
    after = await LibraryAgentHandler().get_stats()
    assert after["total"] == before["total"] + 1
    assert after["without_embeddings"] == before["without_embeddings"] + 1


@pytest.mark.asyncio(loop_scope="session")
async def test_shared_entries_do_not_hold_back_a_personal_one(
    user_id: str, embed: AsyncMock
):
    batch = len(await LibraryAgentHandler().get_missing_items(ALL)) + 1
    await _shared_entries(user_id, batch + 1, OwnerType.TEAM)
    personal = await _personal_entry(user_id)

    result = await embeddings.backfill_all_content_types(batch_size=batch)

    assert await _embedded(personal)
    assert result["totals"]["success"] >= 1


@pytest.mark.asyncio(loop_scope="session")
async def test_an_entry_given_to_a_team_keeps_its_embedding(
    user_id: str, embed: AsyncMock
):
    [shared] = await _shared_entries(user_id, 1, OwnerType.TEAM)
    await embeddings.store_content_embedding(
        ContentType.LIBRARY_AGENT, shared, await embed(), "Given away", {}, user_id
    )

    await embeddings.cleanup_orphaned_embeddings()

    assert await _embedded(shared)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approved_version_of_a_deleted_listing_is_not_counted(
    user_id: str,
):
    before = await StoreAgentHandler().get_stats()

    live = await _approved_version(user_id, listing_deleted=False)
    gone = await _approved_version(user_id, listing_deleted=True)

    listed = {i.content_id for i in await StoreAgentHandler().get_missing_items(ALL)}
    assert live in listed
    assert gone not in listed
    after = await StoreAgentHandler().get_stats()
    assert after["total"] == before["total"] + 1
    assert after["without_embeddings"] == before["without_embeddings"] + 1


@pytest.mark.asyncio(loop_scope="session")
async def test_a_failing_provider_still_logs_the_error(
    user_id: str, embed: AsyncMock, monkeypatch: pytest.MonkeyPatch
):
    personal = await _personal_entry(user_id)
    embed.side_effect = RuntimeError("provider down")
    backfill_log, job_log = MagicMock(), MagicMock()
    monkeypatch.setattr(embeddings, "logger", backfill_log)
    monkeypatch.setattr(scheduler, "logger", job_log)

    stats = await embeddings.get_embedding_stats()
    result = await embeddings.backfill_all_content_types(batch_size=ALL)
    _run_job(monkeypatch, stats, result["totals"])

    assert not await _embedded(personal)
    assert result["totals"]["failed"] == result["totals"]["processed"] >= 1
    assert "provider down" in backfill_log.error.call_args.args[0]
    assert "embedding attempts failed" in job_log.error.call_args.args[0]


def _run_job(
    monkeypatch: pytest.MonkeyPatch, stats: dict[str, Any], totals: dict[str, Any]
) -> None:
    """The scheduled job, over a database manager that answers with these."""
    client = MagicMock()
    client.get_embedding_stats.return_value = stats
    client.backfill_missing_embeddings.return_value = totals
    client.cleanup_orphaned_embeddings.return_value = {"totals": {"deleted": 0}}
    monkeypatch.setattr(scheduler, "get_database_manager_client", lambda: client)
    scheduler.ensure_embeddings_coverage()


async def _personal_entry(user_id: str) -> str:
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    graph_id = await _graph(user_id, organization_id, team_id)
    entry = await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "organizationId": organization_id,
            "teamId": team_id,
        }
    )
    return entry.id


async def _shared_entries(user_id: str, count: int, owner_type: OwnerType) -> list[str]:
    org = await orgs_db.create_org("Coverage org", f"coverage-{_hex()}", user_id)
    team_id = None
    if owner_type == OwnerType.TEAM:
        team = await prisma.models.Team.prisma().create(
            data={"name": f"Coverage team {_hex()}", "orgId": org.id}
        )
        team_id = team.id
    entries = []
    for _ in range(count):
        graph_id = await _graph(None, org.id, team_id, owner_type)
        entry = await prisma.models.LibraryAgent.prisma().create(
            data={
                "ownerType": owner_type,
                "agentGraphId": graph_id,
                "agentGraphVersion": 1,
                "organizationId": org.id,
                "teamId": team_id,
            }
        )
        entries.append(entry.id)
    return entries


async def _approved_version(user_id: str, *, listing_deleted: bool) -> str:
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    await prisma.models.Profile.prisma().upsert(
        where={"userId": user_id},
        data={
            "create": {
                "userId": user_id,
                "name": "Coverage",
                "username": f"coverage-{_hex()}",
                "description": "",
                "links": [],
            },
            "update": {},
        },
    )
    graph_id = await _graph(user_id, organization_id, team_id)
    listing = await prisma.models.StoreListing.prisma().create(
        data={
            "slug": graph_id,
            "agentGraphId": graph_id,
            "owningUserId": user_id,
            "owningOrgId": organization_id,
            "hasApprovedVersion": True,
            "isDeleted": listing_deleted,
        }
    )
    version = await prisma.models.StoreListingVersion.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            "storeListingId": listing.id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "name": "Coverage",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
        }
    )
    return version.id


async def _graph(
    user_id: str | None,
    organization_id: str | None,
    team_id: str | None,
    owner_type: OwnerType = OwnerType.USER,
) -> str:
    graph = await prisma.models.AgentGraph.prisma().create(
        data={
            "userId": user_id,
            "ownerType": owner_type,
            "name": "Coverage",
            "organizationId": organization_id,
            "teamId": team_id,
        }
    )
    return graph.id


async def _remove(user_id: str) -> None:
    await db.unifiedcontentembedding.delete_many(where={"userId": user_id})
    await db.storelisting.delete_many(where={"owningUserId": user_id})
    memberships = await db.orgmember.find_many(where={"userId": user_id})
    orgs = [membership.orgId for membership in memberships]
    await db.libraryagent.delete_many(where={"organizationId": {"in": orgs}})
    await db.agentgraph.delete_many(where={"organizationId": {"in": orgs}})
    await db.user.delete_many(where={"id": user_id})
    await db.organization.delete_many(where={"id": {"in": orgs}})


async def _embedded(content_id: str) -> bool:
    return bool(
        await prisma.models.UnifiedContentEmbedding.prisma().count(
            where={"contentId": content_id}
        )
    )


def _hex() -> str:
    return uuid.uuid4().hex[:12]
