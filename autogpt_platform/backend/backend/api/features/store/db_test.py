import ast
import inspect
import json
import logging
from contextlib import asynccontextmanager
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock, call, patch

import prisma.enums
import prisma.errors
import prisma.models
import pytest
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from prisma import Prisma

from backend.api.features.search.embeddings import EMBEDDING_DIM
from backend.api.features.search.hybrid_search import (
    SEARCH_QUERY_TRUNCATED,
    lexical_rank_tsquery_sql,
)
from backend.blocks.google.sheets import GoogleSheetsReadBlock
from backend.util.exceptions import (
    ConflictError,
    DatabaseError,
    NotAuthorizedError,
    NotFoundError,
    PreconditionFailed,
    SubGraphsTooLargeError,
)

from . import categories as store_categories
from . import db
from . import exceptions as store_exceptions
from . import submission_review_state
from .model import MyAgentsSortBy, ProfileUpdateRequest, SubmissionStats
from .submission_deletion_test_helpers import mock_submission_deletion
from .submission_description import VersionHistoryRow


@asynccontextmanager
async def _allowed_graph_barrier(*args, **kwargs):
    yield True


@asynccontextmanager
async def _allowed_attachment_barriers(*args, **kwargs):
    yield


@asynccontextmanager
async def _mock_transaction():
    yield MagicMock()


@pytest.fixture(autouse=True)
async def setup_prisma(mocker):
    async def canonical_scope(org_id, team_id, client=None):
        return org_id, team_id

    mocker.patch.object(db, "canonical_personal_scope", canonical_scope)
    # Don't register client if already registered
    try:
        Prisma()
    except prisma.errors.ClientAlreadyRegisteredError:
        pass
    yield


@pytest.fixture(autouse=True)
def _personal_org(mocker):
    """A row written without an org takes the user's personal one."""
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        AsyncMock(return_value=("org-personal", "team-default")),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_agents(mocker):
    # Mock data
    mock_agents = [
        prisma.models.StoreAgent(
            listing_id="test-id",
            listing_version_id="version123",
            slug="test-agent",
            agent_name="Test Agent",
            agent_video=None,
            agent_image=["image.jpg"],
            featured=False,
            creator_username="creator",
            creator_avatar="avatar.jpg",
            sub_heading="Test heading",
            description="Test description",
            categories=[],
            runs=10,
            rating=4.5,
            versions=["1.0"],
            graph_id="test-graph-id",
            graph_versions=["1"],
            updated_at=datetime.now(),
            is_available=False,
            use_for_onboarding=False,
        )
    ]

    # Mock prisma calls
    mock_store_agent = mocker.patch("prisma.models.StoreAgent.prisma")
    mock_store_agent.return_value.find_many = AsyncMock(return_value=mock_agents)
    mock_store_agent.return_value.count = AsyncMock(return_value=1)

    # Call function
    result = await db.get_store_agents()

    # Verify results
    assert len(result.agents) == 1
    assert result.agents[0].slug == "test-agent"
    assert result.pagination.total_items == 1

    # Verify mocks called correctly
    mock_store_agent.return_value.find_many.assert_called_once()
    mock_store_agent.return_value.count.assert_called_once()


@pytest.mark.asyncio(loop_scope="session")
async def test_public_agent_download_requires_publishable_version(mocker):
    client = AsyncMock()
    client.find_first.return_value = None
    mocker.patch.object(
        prisma.models.StoreListingVersion,
        "prisma",
        return_value=client,
    )

    with pytest.raises(NotFoundError):
        await db.get_agent("version-1")

    where = client.find_first.await_args.kwargs["where"]
    assert where == {
        "id": "version-1",
        "isAvailable": True,
        "isDeleted": False,
        "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
        "StoreListing": {"is": {"isDeleted": False}},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sorted_by", "order"),
    [
        (
            db.StoreAgentsSortOptions.NAME,
            [{"agent_name": "asc"}, {"listing_id": "asc"}],
        ),
        (
            db.StoreAgentsSortOptions.RATING,
            [{"rating": "desc"}, {"listing_id": "asc"}],
        ),
        (None, []),
    ],
)
async def test_get_store_agents_breaks_sort_ties_by_listing_id(
    mocker, sorted_by, order
):
    mock_store_agent = mocker.patch("prisma.models.StoreAgent.prisma")
    mock_store_agent.return_value.find_many = AsyncMock(return_value=[])
    mock_store_agent.return_value.count = AsyncMock(return_value=0)

    await db.get_store_agents(sorted_by=sorted_by, page=2, page_size=100)

    find_kwargs = mock_store_agent.return_value.find_many.call_args.kwargs
    assert find_kwargs["order"] == order
    assert find_kwargs["skip"] == 100


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_agent_details(mocker):
    # Mock data - StoreAgent view already contains the active version data
    mock_agent = prisma.models.StoreAgent(
        listing_id="test-id",
        listing_version_id="version123",
        slug="test-agent",
        agent_name="Test Agent",
        agent_video="video.mp4",
        agent_image=["image.jpg"],
        featured=False,
        creator_username="creator",
        creator_avatar="avatar.jpg",
        sub_heading="Test heading",
        description="Test description",
        categories=["test"],
        runs=10,
        rating=4.5,
        versions=["1.0"],
        graph_id="test-graph-id",
        graph_versions=["1"],
        updated_at=datetime.now(),
        is_available=True,
        use_for_onboarding=False,
    )

    # Mock StoreAgent prisma call
    mock_store_agent = mocker.patch("prisma.models.StoreAgent.prisma")
    mock_store_agent.return_value.find_first = AsyncMock(return_value=mock_agent)

    # Call function
    result = await db.get_store_agent_details("creator", "test-agent")

    # Verify results - constructed from the StoreAgent view
    assert result.slug == "test-agent"
    assert result.agent_name == "Test Agent"
    assert result.active_version_id == "version123"
    assert result.has_approved_version is True
    assert result.store_listing_version_id == "version123"
    assert result.graph_id == "test-graph-id"
    assert result.runs == 10
    assert result.rating == 4.5

    # Verify single StoreAgent lookup
    mock_store_agent.return_value.find_first.assert_called_once_with(
        where={
            "creator_username": "creator",
            "slug": "test-agent",
            "is_available": True,
        }
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_public_agent_changelog_excludes_withdrawn_versions(mocker):
    mock_agent = prisma.models.StoreAgent(
        listing_id="test-id",
        listing_version_id="version123",
        slug="test-agent",
        agent_name="Test Agent",
        agent_video=None,
        agent_image=[],
        featured=False,
        creator_username="creator",
        creator_avatar=None,
        sub_heading="Test heading",
        description="Test description",
        categories=[],
        runs=0,
        rating=0,
        versions=["1"],
        graph_id="graph-1",
        graph_versions=["1"],
        updated_at=datetime.now(),
        is_available=True,
        use_for_onboarding=False,
    )
    store_agent_client = AsyncMock()
    store_agent_client.find_first.return_value = mock_agent
    version_client = AsyncMock()
    version_client.find_many.return_value = []
    mocker.patch.object(
        prisma.models.StoreAgent, "prisma", return_value=store_agent_client
    )
    mocker.patch.object(
        prisma.models.StoreListingVersion,
        "prisma",
        return_value=version_client,
    )

    await db.get_store_agent_details("creator", "test-agent", include_changelog=True)

    assert version_client.find_many.await_args.kwargs["where"] == {
        "storeListingId": "test-id",
        "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
        "isAvailable": True,
        "isDeleted": False,
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_public_version_lookup_requires_current_availability(mocker):
    client = AsyncMock()
    client.find_first.return_value = None
    mocker.patch.object(prisma.models.StoreAgent, "prisma", return_value=client)

    with pytest.raises(NotFoundError):
        await db.get_store_agent_by_version_id("withdrawn-version")

    assert client.find_first.await_args.kwargs["where"] == {
        "listing_version_id": "withdrawn-version",
        "is_available": True,
    }


@pytest.mark.asyncio
async def test_get_store_agent_details_missing_names_the_workflow(mocker):
    mock_store_agent = mocker.patch("prisma.models.StoreAgent.prisma")
    mock_store_agent.return_value.find_first = AsyncMock(return_value=None)

    with pytest.raises(NotFoundError, match="^Workflow creator/gone not found$"):
        await db.get_store_agent_details("creator", "gone")


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_agent_details_db_failure_names_the_workflow(mocker):
    mock_store_agent = mocker.patch("prisma.models.StoreAgent.prisma")
    mock_store_agent.return_value.find_first = AsyncMock(
        side_effect=RuntimeError("db down")
    )

    with pytest.raises(DatabaseError, match="^Failed to fetch workflow details$"):
        await db.get_store_agent_details("creator", "test-agent")


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_agent_by_version_id_missing_names_the_workflow(mocker):
    mock_store_agent = mocker.patch("prisma.models.StoreAgent.prisma")
    mock_store_agent.return_value.find_first = AsyncMock(return_value=None)

    with pytest.raises(NotFoundError, match="^Workflow version-9 not found$"):
        await db.get_store_agent_by_version_id("version-9")


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_agent_by_version_id_db_failure_names_the_workflow(mocker):
    mock_store_agent = mocker.patch("prisma.models.StoreAgent.prisma")
    mock_store_agent.return_value.find_first = AsyncMock(
        side_effect=RuntimeError("db down")
    )

    with pytest.raises(DatabaseError, match="^Failed to fetch workflow details$"):
        await db.get_store_agent_by_version_id("version-9")


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_creator(mocker):
    # Mock data
    mock_creator_data = prisma.models.Creator(
        name="Test Creator",
        username="creator",
        description="Test description",
        links=["link1"],
        avatar_url="avatar.jpg",
        num_agents=1,
        agent_rating=4.5,
        agent_runs=10,
        top_categories=["test"],
        is_featured=False,
    )

    # Mock prisma call
    mock_creator = mocker.patch("prisma.models.Creator.prisma")
    mock_creator.return_value.find_unique = AsyncMock()
    # Configure the mock to return values that will pass validation
    mock_creator.return_value.find_unique.return_value = mock_creator_data
    mocker.patch.object(db, "_is_creator_account_closed", AsyncMock(return_value=False))

    # Call function
    result = await db.get_store_creator("creator")

    # Verify results
    assert result.username == "creator"
    assert result.name == "Test Creator"
    assert result.description == "Test description"
    assert result.avatar_url == "avatar.jpg"

    # Verify mock called correctly
    mock_creator.return_value.find_unique.assert_called_once_with(
        where={"username": "creator"}
    )


@pytest.mark.parametrize("team_id", [None, "team-1"])
@pytest.mark.asyncio(loop_scope="session")
async def test_create_store_submission(mocker, team_id):
    graph_prisma, version_prisma, attachment_barriers = _patch_submission(
        mocker,
        existing_listing=None,
        organization_id="org-1",
        team_id=team_id,
    )

    result = await _submit(organization_id="org-1", team_id=team_id)

    assert result.name == "Test Agent"
    assert result.description == "Test description"
    assert result.listing_version_id == "version-id"
    # The graph is read once, then again under its live-access barrier.
    assert graph_prisma.find_first.await_count == 2
    for invocation in graph_prisma.find_first.await_args_list:
        assert invocation.kwargs["where"] == {
            "id": "agent-id",
            "version": 1,
            "userId": "user-id",
            "organizationId": "org-1",
            "teamId": team_id,
        }
    attachment_barriers.assert_called_once_with({"agent-id"})
    version_prisma.create.assert_called_once()
    create_data = version_prisma.create.await_args.kwargs["data"]
    assert create_data["organizationId"] == "org-1"
    assert create_data["teamId"] == team_id
    assert create_data["StoreListing"]["connect_or_create"]["create"]["OwningOrg"] == {
        "connect": {"id": "org-1"}
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_a_submission_checks_the_role_where_the_workflow_lives(mocker):
    """The workflow can live in a team the request doesn't name, so leaving
    the team header off must not get a listing past the role there."""
    graph_prisma, version_prisma, _ = _patch_submission(mocker, existing_listing=None)
    graph_prisma.find_first.return_value = (
        graph_prisma.find_first.return_value.model_copy(
            update={"organizationId": "org-1", "teamId": "team-1"}
        )
    )
    role_check = mocker.patch.object(
        db,
        "require_role_where_resource_lives",
        AsyncMock(side_effect=NotAuthorizedError("no")),
    )

    with pytest.raises(NotAuthorizedError):
        await _submit(organization_id="org-1")

    role_check.assert_awaited_once_with(
        "user-id",
        "org-1",
        "team-1",
        OrgAction.PUBLISH_TO_STORE,
        TeamAction.PUBLISH_AGENTS,
    )
    version_prisma.create.assert_not_awaited()


@pytest.mark.parametrize(
    "owning_user_id, owning_org_id, organization_id",
    [
        pytest.param("the-creator", "creators-org", "org-1", id="another-creators"),
        pytest.param("user-id", "org-2", "org-1", id="another-organizations"),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_submission_never_touches_another_creators_listing(
    mocker, owning_user_id, owning_org_id, organization_id
):
    listing = _listing_with_a_pending_version(owning_user_id, owning_org_id)
    _, version_prisma, _ = _patch_submission(
        mocker, existing_listing=listing, organization_id=organization_id
    )

    with pytest.raises(PreconditionFailed):
        await _submit(organization_id=organization_id)

    version_prisma.create.assert_not_awaited()
    version_prisma.update_many.assert_not_awaited()


@pytest.mark.parametrize(
    "owning_user_id, owning_org_id",
    [
        pytest.param("a-colleague", "org-1", id="the-organizations"),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_submission_in_an_organization_lands_on_a_listing_it_owns(
    mocker, owning_user_id, owning_org_id
):
    listing = _listing_with_a_pending_version(owning_user_id, owning_org_id)
    _, version_prisma, _ = _patch_submission(
        mocker, existing_listing=listing, organization_id="org-1"
    )

    await _submit(organization_id="org-1")

    version_prisma.create.assert_awaited_once()
    assert version_prisma.create.await_args.kwargs["data"]["organizationId"] == "org-1"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_submission_running_another_users_unpublished_workflow_is_refused(
    mocker,
):
    _, version_prisma, _ = _patch_submission(mocker, existing_listing=None)
    foreign_refs = mocker.patch(
        "backend.api.features.store.db.foreign_sub_graph_refs",
        new_callable=AsyncMock,
        return_value=[("their-graph", 2)],
    )

    with pytest.raises(PreconditionFailed, match="#their-graph v2"):
        await _submit()

    assert foreign_refs.await_args.args[0].id == "agent-id"
    version_prisma.create.assert_not_awaited()
    version_prisma.update_many.assert_not_awaited()


def _patch_submission(
    mocker,
    existing_listing: prisma.models.StoreListing | None,
    organization_id: str = "org-1",
    team_id: str | None = None,
) -> tuple[MagicMock, MagicMock, MagicMock]:
    """create_store_submission without a database, for user-id's graph agent-id
    v1 in `organization_id`/`team_id`, by a member of any organization, with
    every live-access barrier open. Returns the AgentGraph and
    StoreListingVersion prisma mocks and the attachment-barrier mock."""
    now = datetime.now()
    mock_profile = prisma.models.Profile(
        id="profile-id",
        userId="user-id",
        name="Test User",
        username="testuser",
        description="Test",
        isFeatured=False,
        links=[],
        createdAt=now,
        updatedAt=now,
    )
    mock_user = prisma.models.User(
        id="user-id",
        email="test@example.com",
        createdAt=now,
        updatedAt=now,
        Profile=[mock_profile],
        emailVerified=True,
        metadata="{}",  # type: ignore[reportArgumentType]
        integrations="",
        maxEmailsPerDay=1,
        briefingFrequency=prisma.enums.BriefingFrequency.WEEKLY,  # type: ignore[reportCallIssue,reportAttributeAccessIssue]
        alertsEnabled=True,
        notifyOnStoreVerdict=True,
        timezone="Europe/Delft",
        subscriptionTier=prisma.enums.SubscriptionTier.BASIC,  # type: ignore[reportCallIssue,reportAttributeAccessIssue]
    )
    mock_agent = prisma.models.AgentGraph(
        id="agent-id",
        version=1,
        userId="user-id",
        ownerType="USER",
        createdAt=now,
        isActive=True,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        organizationId=organization_id,
        teamId=team_id,
        StoreListingVersions=[],
        User=mock_user,
    )
    mock_version = _pending_version(
        organizationId=organization_id,
        teamId=team_id,
        StoreListing=prisma.models.StoreListing(
            id="listing-id",
            createdAt=now,
            updatedAt=now,
            isDeleted=False,
            hasApprovedVersion=False,
            slug="test-agent",
            agentGraphId="agent-id",
            owningUserId="user-id",
            owningOrgId=organization_id,
            useForOnboarding=False,
        ),
    )

    mock_agent_graph = mocker.patch("prisma.models.AgentGraph.prisma")
    mocker.patch.object(db, "require_role_where_resource_lives", AsyncMock())
    mock_agent_graph.return_value.find_first = AsyncMock(return_value=mock_agent)
    mock_members = mocker.patch("prisma.models.OrgMember.prisma")
    mock_members.return_value.find_first = AsyncMock(return_value=MagicMock())
    mocker.patch.object(
        db,
        "live_agent_graph_access_barrier",
        side_effect=_allowed_graph_barrier,
    )
    attachment_barriers = mocker.patch.object(
        db,
        "agent_graph_attachment_barriers",
        side_effect=_allowed_attachment_barriers,
    )
    mocker.patch(
        "backend.api.features.store.db.transaction",
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=MagicMock(execute_raw=AsyncMock())),
            __aexit__=AsyncMock(return_value=False),
        ),
    )
    mocker.patch.object(
        db,
        "query_raw_with_schema",
        AsyncMock(return_value=[existing_listing] if existing_listing else []),
    )
    versions = (existing_listing.Versions or []) if existing_listing else []
    mock_history = mocker.patch.object(VersionHistoryRow, "prisma")
    mock_history.return_value.find_many = AsyncMock(
        return_value=[
            VersionHistoryRow(
                id=v.id,
                version=v.version,
                isAvailable=v.isAvailable,
                description=v.description,
                submissionStatus=v.submissionStatus,
            )
            for v in sorted(versions, key=lambda v: v.version, reverse=True)
        ]
    )
    mock_slv = mocker.patch("prisma.models.StoreListingVersion.prisma")
    mock_slv.return_value.create = AsyncMock(return_value=mock_version)
    mock_slv.return_value.update_many = AsyncMock()
    return mock_agent_graph.return_value, mock_slv.return_value, attachment_barriers


def test_description_fallback_ignores_hidden_dependency_text():
    hidden = VersionHistoryRow(
        id="hidden",
        version=2,
        isAvailable=False,
        description="Sub-agent of Parent v1",
        submissionStatus=prisma.enums.SubmissionStatus.APPROVED,
    )
    pending = VersionHistoryRow(
        id="creator",
        version=1,
        isAvailable=True,
        description="Creator text",
        submissionStatus=prisma.enums.SubmissionStatus.PENDING,
    )
    assert db.kept_description([hidden, pending], None, "") == "Creator text"
    assert db.kept_description([hidden], None, " ") == " "


async def _submit(organization_id: str | None = None, team_id: str | None = None):
    return await db.create_store_submission(
        user_id="user-id",
        graph_id="agent-id",
        graph_version=1,
        slug="test-agent",
        name="Test Agent",
        sub_heading="Find test agents fast",
        description="Test description",
        organization_id=organization_id,
        team_id_restriction=team_id,
    )


def _listing_with_a_pending_version(
    owning_user_id: str, owning_org_id: str
) -> prisma.models.StoreListing:
    now = datetime.now()
    return prisma.models.StoreListing(
        id="listing-id",
        createdAt=now,
        updatedAt=now,
        isDeleted=False,
        hasApprovedVersion=True,
        slug="test-agent",
        agentGraphId="agent-id",
        owningUserId=owning_user_id,
        owningOrgId=owning_org_id,
        useForOnboarding=False,
        Versions=[_pending_version()],
    )


def _pending_version(**fields) -> prisma.models.StoreListingVersion:
    now = datetime.now()
    return prisma.models.StoreListingVersion(
        id="version-id",
        agentGraphId="agent-id",
        agentGraphVersion=1,
        name="Test Agent",
        description="Test description",
        createdAt=now,
        updatedAt=now,
        subHeading="",
        imageUrls=[],
        categories=[],
        isFeatured=False,
        isDeleted=False,
        version=1,
        storeListingId="listing-id",
        submissionStatus=prisma.enums.SubmissionStatus.PENDING,
        isAvailable=True,
        submittedAt=now,
        **{"organizationId": "org-1", **fields},
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_approve_sub_agent_preserves_graph_organization(mocker):
    graph = MagicMock(
        id="sub-graph",
        version=3,
        name="Sub Agent",
        description="Does one thing",
        organizationId="org-1",
    )
    delegate = MagicMock()
    delegate.find_first = AsyncMock(return_value=None)
    delegate.create = AsyncMock()
    store_listing = mocker.patch("prisma.models.StoreListing.prisma")
    store_listing.return_value = delegate

    tx = MagicMock(execute_raw=AsyncMock())
    await db._approve_sub_agent(tx, graph, "Main Agent", 2, "publisher-1")

    data = delegate.create.await_args.kwargs["data"]
    assert data["owningOrgId"] == "org-1"
    assert data["Versions"]["create"][0]["organizationId"] == "org-1"


@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile(mocker):
    # Mock data
    mock_profile = prisma.models.Profile(
        id="profile-id",
        name="Test Creator",
        username="creator",
        userId="user-id",
        description="Test description",
        links=["link1"],
        avatarUrl="avatar.jpg",
        isFeatured=False,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
    )

    # Mock prisma calls
    mock_profile_db = mocker.patch("prisma.models.Profile.prisma")
    mock_profile_db.return_value.find_first = AsyncMock(return_value=mock_profile)
    mock_profile_db.return_value.update = AsyncMock(return_value=mock_profile)

    # Test data
    profile = ProfileUpdateRequest(
        name="Test Creator",
        username="creator",
        description="Test description",
        links=["link1"],
        avatar_url="avatar.jpg",
    )

    # Call function
    result = await db.update_profile("user-id", profile)

    # Verify results
    assert result.username == "creator"
    assert result.name == "Test Creator"

    # Verify mocks called correctly
    mock_profile_db.return_value.find_first.assert_called_once()
    mock_profile_db.return_value.update.assert_called_once()


@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile_creates_when_missing(mocker):
    """When a user has no Profile yet, update_profile creates one from the
    submitted data instead of raising — this is the user's self-service
    recovery path."""
    created_profile = prisma.models.Profile(
        id="new-profile-id",
        name="New Creator",
        username="newcreator",
        userId="user-id",
        description="Fresh start",
        links=[],
        avatarUrl=None,
        isFeatured=False,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
    )

    mock_profile_db = mocker.patch("prisma.models.Profile.prisma")
    mock_profile_db.return_value.find_first = AsyncMock(return_value=None)
    mock_profile_db.return_value.create = AsyncMock(return_value=created_profile)
    mock_profile_db.return_value.update = AsyncMock()

    profile = ProfileUpdateRequest(
        name="New Creator",
        username="newcreator",
        description="Fresh start",
        links=[],
        avatar_url=None,
    )

    result = await db.update_profile("user-id", profile)

    assert result.username == "newcreator"
    assert result.name == "New Creator"
    mock_profile_db.return_value.create.assert_called_once()
    mock_profile_db.return_value.update.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile_tolerates_create_race(mocker):
    """If a Profile is created concurrently between the existence check and our
    create(), update_profile re-fetches and updates it rather than failing."""
    raced_profile = prisma.models.Profile(
        id="raced-id",
        name="Old Name",
        username="raced",
        userId="user-id",
        description="Old",
        links=[],
        avatarUrl=None,
        isFeatured=False,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
    )
    updated_profile = prisma.models.Profile(
        id="raced-id",
        name="New Name",
        username="raced",
        userId="user-id",
        description="New desc",
        links=[],
        avatarUrl=None,
        isFeatured=False,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
    )

    mock_profile_db = mocker.patch("prisma.models.Profile.prisma")
    # First existence check: no profile → enter the create branch. The create
    # then loses the race (UniqueViolationError), so we re-fetch and find it.
    mock_profile_db.return_value.find_first = AsyncMock(
        side_effect=[None, raced_profile]
    )
    mock_profile_db.return_value.create = AsyncMock(
        side_effect=prisma.errors.UniqueViolationError({})
    )
    mock_profile_db.return_value.update = AsyncMock(return_value=updated_profile)

    profile = ProfileUpdateRequest(
        name="New Name",
        username="raced",
        description="New desc",
        links=[],
        avatar_url=None,
    )

    result = await db.update_profile("user-id", profile)

    assert result.name == "New Name"
    mock_profile_db.return_value.create.assert_called_once()
    mock_profile_db.return_value.update.assert_called_once()


def _profile_row(**overrides) -> prisma.models.Profile:
    fields = dict(
        id="profile-id",
        name="Test Creator",
        username="creator",
        userId="user-id",
        description="Test description",
        links=["link1"],
        avatarUrl="avatar.jpg",
        isFeatured=False,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
    )
    fields.update(overrides)
    return prisma.models.Profile(**fields)


@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile_only_writes_fields_that_were_sent(mocker):
    """PATCH semantics: omitted fields must not appear in the update at all."""
    mock_profile_db = mocker.patch("prisma.models.Profile.prisma")
    mock_profile_db.return_value.find_first = AsyncMock(return_value=_profile_row())
    mock_profile_db.return_value.update = AsyncMock(
        return_value=_profile_row(description="New bio")
    )

    await db.update_profile("user-id", ProfileUpdateRequest(description=" New bio "))

    update_call = mock_profile_db.return_value.update.call_args
    assert update_call.kwargs["data"] == {"description": "New bio"}


@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile_null_avatar_clears_it(mocker):
    """An explicit null avatar_url is a clear, not a no-op."""
    mock_profile_db = mocker.patch("prisma.models.Profile.prisma")
    mock_profile_db.return_value.find_first = AsyncMock(return_value=_profile_row())
    mock_profile_db.return_value.update = AsyncMock(
        return_value=_profile_row(avatarUrl=None)
    )

    await db.update_profile("user-id", ProfileUpdateRequest(avatar_url=None))

    update_call = mock_profile_db.return_value.update.call_args
    assert update_call.kwargs["data"] == {"avatarUrl": None}


@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile_empty_patch_returns_current_profile(mocker):
    mock_profile_db = mocker.patch("prisma.models.Profile.prisma")
    mock_profile_db.return_value.find_first = AsyncMock(return_value=_profile_row())
    mock_profile_db.return_value.update = AsyncMock()

    result = await db.update_profile("user-id", ProfileUpdateRequest())

    assert result.username == "creator"
    mock_profile_db.return_value.update.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile_rejects_username_without_letters_or_digits(mocker):
    mock_profile_db = mocker.patch("prisma.models.Profile.prisma")
    mock_profile_db.return_value.update = AsyncMock()

    with pytest.raises(ValueError, match="username"):
        await db.update_profile("user-id", ProfileUpdateRequest(username="!!!"))

    mock_profile_db.return_value.update.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile_rejects_null_for_required_field(mocker):
    mock_profile_db = mocker.patch("prisma.models.Profile.prisma")
    mock_profile_db.return_value.update = AsyncMock()

    with pytest.raises(ValueError, match="links"):
        await db.update_profile("user-id", ProfileUpdateRequest(links=None))

    mock_profile_db.return_value.update.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile_username_taken_is_a_conflict(mocker):
    from backend.util.exceptions import ConflictError

    mock_profile_db = mocker.patch("prisma.models.Profile.prisma")
    mock_profile_db.return_value.find_first = AsyncMock(return_value=_profile_row())
    mock_profile_db.return_value.update = AsyncMock(
        side_effect=prisma.errors.UniqueViolationError({})
    )

    with pytest.raises(ConflictError, match="already taken"):
        await db.update_profile("user-id", ProfileUpdateRequest(username="taken"))


@pytest.mark.asyncio(loop_scope="session")
async def test_get_user_profile(mocker):
    # Mock data
    mock_profile = prisma.models.Profile(
        id="profile-id",
        name="Test User",
        username="testuser",
        description="Test description",
        links=["link1", "link2"],
        avatarUrl="avatar.jpg",
        isFeatured=False,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        userId="user-id",
    )

    # Mock prisma calls
    mock_profile_db = mocker.patch("prisma.models.Profile.prisma")
    mock_profile_db.return_value.find_first = AsyncMock(return_value=mock_profile)

    # Call function
    result = await db.get_user_profile("user-id")

    assert result is not None
    # Verify results
    assert result.name == "Test User"
    assert result.username == "testuser"
    assert result.description == "Test description"
    assert result.links == ["link1", "link2"]
    assert result.avatar_url == "avatar.jpg"


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_agents_rejects_nul_before_querying():
    """A NUL must raise ValueError (a 400), not reach the lexical fallback,
    whose database error would surface as a DatabaseError (a 500)."""
    with (
        patch(
            "backend.api.features.store.hybrid_search.query_raw_with_schema",
            AsyncMock(return_value=[]),
        ) as hybrid_query_raw,
        patch(
            "backend.api.features.store.db.query_raw_with_schema",
            AsyncMock(return_value=[]),
        ) as fallback_query_raw,
    ):
        with pytest.raises(ValueError):
            await db.get_store_agents(search_query="a\x00b")

        hybrid_query_raw.assert_not_awaited()
        fallback_query_raw.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_agents_reports_one_cut_and_ranks_by_bounded_terms(
    caplog: pytest.LogCaptureFixture,
):
    """The marketplace cuts a long query once for the whole call and reports that
    cut with who asked, not once per search path; both paths rank rows by a
    bounded number of its terms."""
    caplog.set_level(logging.ERROR, logger="backend.api.features.search.hybrid_search")
    with (
        patch(
            "backend.api.features.store.hybrid_search.query_raw_with_schema",
            AsyncMock(return_value=[]),
        ) as hybrid_query_raw,
        patch(
            "backend.api.features.store.db.query_raw_with_schema",
            AsyncMock(return_value=[]),
        ) as fallback_query_raw,
        patch(
            "backend.api.features.store.hybrid_search.embed_query",
            AsyncMock(return_value=[0.1] * EMBEDDING_DIM),
        ),
    ):
        await db.get_store_agents(search_query="word " * 2_000, user_id="user-1")

    hybrid_sql = hybrid_query_raw.call_args.args[0]
    assert f"ts_rank_cd(uce.search, {lexical_rank_tsquery_sql('$1')})" in hybrid_sql
    fallback_sql = fallback_query_raw.call_args.args[0]
    assert lexical_rank_tsquery_sql("$1") in fallback_sql
    assert fallback_sql.count("plainto_tsquery") == 1  # the @@ match only
    cut = [r for r in caplog.records if r.getMessage() == SEARCH_QUERY_TRUNCATED]
    # 9,999: the bound strips before it measures, so the trailing space is gone.
    assert [(r.measured_length, r.user_id) for r in cut] == [(9_999, "user-1")]


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_agents_with_search_parameterized():
    """Malicious search input is passed as a parameter, not concatenated into SQL."""
    with (
        patch(
            "backend.api.features.store.hybrid_search.query_raw_with_schema",
            AsyncMock(return_value=[]),
        ) as hybrid_query_raw,
        patch(
            "backend.api.features.store.db.query_raw_with_schema",
            AsyncMock(return_value=[]),
        ) as fallback_query_raw,
    ):
        malicious_search = "test'; DROP TABLE StoreAgent; --"
        result = await db.get_store_agents(search_query=malicious_search)

        assert isinstance(result.agents, list)
        hybrid_sql, *hybrid_params = hybrid_query_raw.call_args.args
        fallback_sql, *fallback_params = fallback_query_raw.call_args.args
        assert malicious_search in hybrid_params
        assert malicious_search not in hybrid_sql
        assert malicious_search in fallback_params
        assert malicious_search not in fallback_sql


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_agents_with_search_and_filters_parameterized():
    """Malicious creator/category values are bound as parameters across all filters."""
    with (
        patch(
            "backend.api.features.store.hybrid_search.query_raw_with_schema",
            AsyncMock(return_value=[]),
        ),
        patch(
            "backend.api.features.store.db.query_raw_with_schema",
            AsyncMock(return_value=[]),
        ) as fallback_query_raw,
    ):
        malicious_creator = "creator1'; DROP TABLE Users; --"
        malicious_category = "AI'; DELETE FROM StoreAgent; --"
        result = await db.get_store_agents(
            search_query="test",
            creators=[malicious_creator, "creator2"],
            category=malicious_category,
            featured=True,
            sorted_by=db.StoreAgentsSortOptions.RATING,
            page=1,
            page_size=20,
        )

        assert isinstance(result.agents, list)
        fallback_sql, *fallback_params = fallback_query_raw.call_args.args
        assert [malicious_category] in fallback_params
        assert malicious_category not in fallback_sql
        assert [malicious_creator, "creator2"] in fallback_params


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_agents_search_category_array_injection():
    """Category injection attempt is bound as a parameter, not interpolated."""
    with (
        patch(
            "backend.api.features.store.hybrid_search.query_raw_with_schema",
            AsyncMock(return_value=[]),
        ),
        patch(
            "backend.api.features.store.db.query_raw_with_schema",
            AsyncMock(return_value=[]),
        ) as fallback_query_raw,
    ):
        malicious_category = "AI'; DROP TABLE StoreAgent; --"
        result = await db.get_store_agents(
            search_query="test",
            category=malicious_category,
        )

        assert isinstance(result.agents, list)
        fallback_sql, *fallback_params = fallback_query_raw.call_args.args
        assert [malicious_category] in fallback_params
        assert malicious_category not in fallback_sql


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_creators_only_returns_approved(mocker):
    mock_creators = [
        prisma.models.Creator(
            name="Creator One",
            username="creator1",
            description="desc",
            links=["link1"],
            avatar_url="avatar.jpg",
            num_agents=1,
            agent_rating=4.5,
            agent_runs=10,
            top_categories=["test"],
            is_featured=False,
        )
    ]

    mock_creator = mocker.patch("prisma.models.Creator.prisma")
    mock_creator.return_value.find_many = AsyncMock(return_value=mock_creators)
    mock_creator.return_value.count = AsyncMock(return_value=1)

    result = await db.get_store_creators()

    assert len(result.creators) == 1
    assert result.creators[0].username == "creator1"

    mock_creator.return_value.find_many.assert_called_once()
    mock_creator.return_value.count.assert_called_once()

    _, find_kwargs = mock_creator.return_value.find_many.call_args
    _, count_kwargs = mock_creator.return_value.count.call_args
    assert find_kwargs["where"]["num_agents"] == {"gt": 0}
    assert count_kwargs["where"]["num_agents"] == {"gt": 0}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "search_query, searched_for",
    [("a" * 300, {"a" * 100}), ("   ", set())],
    ids=["over-long query searches its first 100 characters", "blank query"],
)
async def test_get_store_creators_accepts_long_and_blank_queries(
    mocker, search_query, searched_for
):
    mock_creator = mocker.patch("prisma.models.Creator.prisma")
    mock_creator.return_value.find_many = AsyncMock(return_value=[])
    mock_creator.return_value.count = AsyncMock(return_value=0)

    await db.get_store_creators(search_query=search_query)

    where = mock_creator.return_value.find_many.call_args.kwargs["where"]
    assert {
        match["contains"] for field in where.get("OR", []) for match in field.values()
    } == searched_for


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_creators_rejects_nul_before_querying(mocker):
    creators = mocker.patch("prisma.models.Creator.prisma")
    creators.return_value.find_many = AsyncMock(return_value=[])
    creators.return_value.count = AsyncMock(return_value=0)

    with pytest.raises(ValueError):
        await db.get_store_creators(search_query="a\x00b")

    creators.return_value.find_many.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_get_submission_stats_maps_row_to_pydantic(mocker):
    """The single FILTER aggregate query result maps cleanly into SubmissionStats."""
    query_mock = mocker.patch(
        "backend.api.features.store.db.query_raw_with_schema",
        AsyncMock(
            return_value=[
                SubmissionStats(
                    total=4,
                    approved=2,
                    pending=1,
                    total_runs=360,
                    average_rating=4.5,
                )
            ]
        ),
    )

    result = await db._get_submission_stats("user-id")

    assert result.total == 4
    assert result.approved == 2
    assert result.pending == 1
    assert result.total_runs == 360
    assert result.average_rating == 4.5
    assert query_mock.await_args.kwargs["model"] is SubmissionStats


@pytest.mark.asyncio(loop_scope="session")
async def test_get_submission_stats_handles_empty_creator(mocker):
    """No submissions → COUNT/SUM yield zeros and NULL avg, mapped to zeros + None."""
    mocker.patch(
        "backend.api.features.store.db.query_raw_with_schema",
        AsyncMock(
            return_value=[
                SubmissionStats(
                    total=0,
                    approved=0,
                    pending=0,
                    total_runs=0,
                    average_rating=None,
                )
            ]
        ),
    )

    result = await db._get_submission_stats("user-id")

    assert result.total == 0
    assert result.approved == 0
    assert result.pending == 0
    assert result.total_runs == 0
    assert result.average_rating is None


@pytest.mark.asyncio(loop_scope="session")
async def test_get_submission_stats_handles_no_rows(mocker):
    """Defensive: empty query result still produces a valid zeroed payload."""
    mocker.patch(
        "backend.api.features.store.db.query_raw_with_schema",
        AsyncMock(return_value=[]),
    )

    result = await db._get_submission_stats("user-id")

    assert result.total == 0
    assert result.approved == 0
    assert result.average_rating is None


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_submissions_reuses_stats_total_for_pagination(mocker):
    """get_store_submissions should not issue a separate COUNT — it should pull
    `total` off the stats payload returned from _get_submission_stats."""
    mock_submission = prisma.models.StoreSubmission(
        listing_id="listing-1",
        user_id="user-id",
        slug="agent",
        listing_version_id="lv-1",
        listing_version=1,
        graph_id="graph-1",
        graph_version=1,
        name="Test",
        sub_heading="sh",
        description="desc",
        instructions=None,
        categories=[],
        image_urls=[],
        video_url=None,
        agent_output_demo_url=None,
        submitted_at=datetime.now(),
        changes_summary=None,
        status=prisma.enums.SubmissionStatus.APPROVED,
        reviewed_at=None,
        reviewer_id=None,
        review_comments=None,
        internal_comments=None,
        is_deleted=False,
        run_count=10,
        review_count=2,
        review_avg_rating=4.0,
        organization_id=None,
        team_id=None,
    )
    object.__setattr__(mock_submission, "team_id", None)

    mock_store_sub = mocker.patch("prisma.models.StoreSubmission.prisma")
    mock_store_sub.return_value.find_many = AsyncMock(return_value=[mock_submission])
    # If the implementation regresses to issuing a count(), this surfaces the
    # bug because we explicitly do NOT register a count mock.
    mock_store_sub.return_value.count = AsyncMock(
        side_effect=AssertionError("count() must not be called"),
    )

    mocker.patch(
        "backend.api.features.store.db.query_raw_with_schema",
        AsyncMock(
            return_value=[
                SubmissionStats(
                    total=7,
                    approved=3,
                    pending=2,
                    total_runs=99,
                    average_rating=3.9,
                )
            ]
        ),
    )

    result = await db.get_store_submissions(user_id="user-id", page=1, page_size=20)

    assert result.pagination.total_items == 7
    assert result.stats.total == 7
    assert result.stats.average_rating == 3.9
    mock_store_sub.return_value.count.assert_not_called()
    assert mock_store_sub.return_value.find_many.call_args.kwargs["order"] == [
        {"submitted_at": "desc"}
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_submissions_search_filters_and_counts_matches(mocker):
    mock_store_sub = mocker.patch("prisma.models.StoreSubmission.prisma")
    mock_store_sub.return_value.find_many = AsyncMock(return_value=[])
    mock_store_sub.return_value.count = AsyncMock(return_value=2)
    mocker.patch(
        "backend.api.features.store.db.query_raw_with_schema",
        AsyncMock(
            return_value=[
                SubmissionStats(
                    total=7,
                    approved=3,
                    pending=2,
                    total_runs=99,
                    average_rating=3.9,
                )
            ]
        ),
    )

    result = await db.get_store_submissions(
        user_id="user-id",
        page=1,
        page_size=20,
        search_query=" invoice ",
    )

    expected_where = {
        "user_id": "user-id",
        "is_deleted": False,
        "OR": [
            {"name": {"contains": "invoice", "mode": "insensitive"}},
            {"slug": {"contains": "invoice", "mode": "insensitive"}},
            {"sub_heading": {"contains": "invoice", "mode": "insensitive"}},
        ],
    }
    assert result.pagination.total_items == 2
    assert result.stats.total == 7
    mock_store_sub.return_value.find_many.assert_called_once()
    mock_store_sub.return_value.count.assert_called_once_with(where=expected_where)
    assert (
        mock_store_sub.return_value.find_many.call_args.kwargs["where"]
        == expected_where
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_submissions_sorts_by_runs(mocker):
    mock_store_sub = mocker.patch("prisma.models.StoreSubmission.prisma")
    mock_store_sub.return_value.find_many = AsyncMock(return_value=[])
    mock_store_sub.return_value.count = AsyncMock(
        side_effect=AssertionError("count() must not be called"),
    )
    mocker.patch(
        "backend.api.features.store.db.query_raw_with_schema",
        AsyncMock(
            return_value=[
                SubmissionStats(
                    total=7,
                    approved=3,
                    pending=2,
                    total_runs=99,
                    average_rating=3.9,
                )
            ]
        ),
    )

    await db.get_store_submissions(
        user_id="user-id",
        page=1,
        page_size=20,
        sort_key="runs",
        sort_dir="asc",
    )

    assert mock_store_sub.return_value.find_many.call_args.kwargs["order"] == [
        {"run_count": "asc"},
        {"submitted_at": "desc"},
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_submissions_reraises_fetch_errors(mocker):
    mock_store_sub = mocker.patch("prisma.models.StoreSubmission.prisma")
    mock_store_sub.return_value.find_many = AsyncMock(
        side_effect=RuntimeError("database unavailable")
    )
    mocker.patch(
        "backend.api.features.store.db.query_raw_with_schema",
        AsyncMock(
            return_value=[
                SubmissionStats(
                    total=7,
                    approved=3,
                    pending=2,
                    total_runs=99,
                    average_rating=3.9,
                )
            ]
        ),
    )

    with pytest.raises(RuntimeError, match="database unavailable"):
        await db.get_store_submissions(user_id="user-id", page=1, page_size=20)


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_submissions_status_filters_and_counts_matches(mocker):
    mock_store_sub = mocker.patch("prisma.models.StoreSubmission.prisma")
    mock_store_sub.return_value.find_many = AsyncMock(return_value=[])
    mock_store_sub.return_value.count = AsyncMock(return_value=3)
    mocker.patch(
        "backend.api.features.store.db.query_raw_with_schema",
        AsyncMock(
            return_value=[
                SubmissionStats(
                    total=7,
                    approved=3,
                    pending=2,
                    total_runs=99,
                    average_rating=3.9,
                )
            ]
        ),
    )

    result = await db.get_store_submissions(
        user_id="user-id",
        page=1,
        page_size=20,
        statuses=[
            prisma.enums.SubmissionStatus.PENDING,
            prisma.enums.SubmissionStatus.APPROVED,
        ],
    )

    expected_where = {
        "user_id": "user-id",
        "is_deleted": False,
        "status": {
            "in": [
                prisma.enums.SubmissionStatus.PENDING,
                prisma.enums.SubmissionStatus.APPROVED,
            ]
        },
    }
    assert result.pagination.total_items == 3
    assert result.stats.total == 7
    mock_store_sub.return_value.find_many.assert_called_once()
    mock_store_sub.return_value.count.assert_called_once_with(where=expected_where)
    assert (
        mock_store_sub.return_value.find_many.call_args.kwargs["where"]
        == expected_where
    )


def _make_library_agent(idx: int, now: datetime) -> prisma.models.LibraryAgent:
    graph = prisma.models.AgentGraph(
        id=f"graph-{idx}",
        version=1,
        userId="user-id",
        ownerType="USER",
        createdAt=now,
        updatedAt=now,
        isActive=True,
        name=f"Agent {idx}",
        description=f"Description {idx}",
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        organizationId="org-1",
    )
    return prisma.models.LibraryAgent.model_construct(
        id=f"library-{idx}",
        userId="user-id",
        agentGraphId=graph.id,
        agentGraphVersion=graph.version,
        createdAt=now,
        updatedAt=now,
        isArchived=False,
        isDeleted=False,
        isFavorite=False,
        isCreatedByUser=True,
        useGraphIsActiveVersion=True,
        settings={},
        imageUrl=None,
        AgentGraph=graph,
        organizationId="org-1",
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_my_agents_default_sort_most_recent(mocker):
    """Default sort orders by updatedAt desc and returns mapped agents."""
    now = datetime.now()
    mock_agents = [_make_library_agent(i, now) for i in range(1, 4)]

    find_many = AsyncMock(return_value=mock_agents)
    count = AsyncMock(return_value=3)
    mock_library = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library.return_value.find_many = find_many
    mock_library.return_value.count = count

    result = await db.get_my_agents(user_id="user-id", page=1, page_size=10)

    assert result.pagination.total_items == 3
    assert result.pagination.total_pages == 1
    assert [a.graph_id for a in result.agents] == [
        "graph-1",
        "graph-2",
        "graph-3",
    ]
    # Default sort_by is MOST_RECENT → updatedAt desc only.
    kwargs = find_many.call_args.kwargs
    assert kwargs["order"] == [{"updatedAt": "desc"}]
    assert kwargs["skip"] == 0
    assert kwargs["take"] == 10

    # Make sure the enum default is what we expect for callers.
    assert MyAgentsSortBy.MOST_RECENT.value == "most_recent"


@pytest.mark.asyncio(loop_scope="session")
async def test_get_my_agents_sort_by_name(mocker):
    """sort_by=NAME orders by AgentGraph.name asc then updatedAt desc."""
    mock_library = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library.return_value.find_many = AsyncMock(return_value=[])
    mock_library.return_value.count = AsyncMock(return_value=0)

    result = await db.get_my_agents(
        user_id="user-id",
        page=1,
        page_size=10,
        sort_by=MyAgentsSortBy.NAME,
    )

    assert result.agents == []
    assert result.pagination.total_pages == 0
    kwargs = mock_library.return_value.find_many.call_args.kwargs
    assert kwargs["order"] == [
        {"AgentGraph": {"name": "asc"}},
        {"updatedAt": "desc"},
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_get_my_agents_pagination_window(mocker):
    """skip/take honour the requested page so we hit the right offset."""
    mock_library = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library.return_value.find_many = AsyncMock(return_value=[])
    mock_library.return_value.count = AsyncMock(return_value=47)

    result = await db.get_my_agents(user_id="user-id", page=3, page_size=10)

    assert result.pagination.total_pages == 5
    assert result.pagination.current_page == 3
    kwargs = mock_library.return_value.find_many.call_args.kwargs
    assert kwargs["skip"] == 20
    assert kwargs["take"] == 10


@pytest.mark.asyncio(loop_scope="session")
async def test_get_my_agents_search_filters_agent_name_and_description(mocker):
    mock_library = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library.return_value.find_many = AsyncMock(return_value=[])
    mock_library.return_value.count = AsyncMock(return_value=0)

    result = await db.get_my_agents(
        user_id="user-id",
        page=1,
        page_size=10,
        search_query=" scraper ",
    )

    expected_agent_graph_filter = {
        "StoreListingVersions": {
            "none": {
                "isAvailable": True,
                "isDeleted": False,
                "StoreListing": {"is": {"isDeleted": False}},
            }
        },
        "OR": [
            {"name": {"contains": "scraper", "mode": "insensitive"}},
            {"description": {"contains": "scraper", "mode": "insensitive"}},
        ],
    }
    expected_where = {
        "userId": "user-id",
        "AgentGraph": {"is": expected_agent_graph_filter},
        "isArchived": False,
        "isDeleted": False,
    }
    assert result.pagination.total_items == 0
    assert (
        mock_library.return_value.find_many.call_args.kwargs["where"] == expected_where
    )
    mock_library.return_value.count.assert_called_once_with(where=expected_where)


@pytest.mark.asyncio(loop_scope="session")
async def test_get_my_agents_org_home_excludes_revoked_teams(mocker):
    mock_library = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library.return_value.find_many = AsyncMock(return_value=[])
    mock_library.return_value.count = AsyncMock(return_value=0)
    mocker.patch.object(
        db,
        "get_user_team_ids",
        AsyncMock(return_value=["active-team"]),
    )

    await db.get_my_agents(user_id="user-id", organization_id="org-A")

    where = mock_library.return_value.find_many.call_args.kwargs["where"]
    assert where["organizationId"] == "org-A"
    assert where["OR"] == [
        {"teamId": None},
        {"teamId": {"in": ["active-team"]}},
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_get_my_agents_search_matches_wildcards_literally(mocker):
    library = mocker.patch("prisma.models.LibraryAgent.prisma")
    library.return_value.find_many = AsyncMock(return_value=[])
    library.return_value.count = AsyncMock(return_value=0)

    await db.get_my_agents(user_id="user-id", search_query="web_scraper 100%")

    where = library.return_value.find_many.call_args.kwargs["where"]
    pattern = {"contains": r"web\_scraper 100\%", "mode": "insensitive"}
    assert where["AgentGraph"]["is"]["OR"] == [
        {"name": pattern},
        {"description": pattern},
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_get_my_agents_rejects_nul_before_querying(mocker):
    library = mocker.patch("prisma.models.LibraryAgent.prisma")
    library.return_value.find_many = AsyncMock(return_value=[])
    library.return_value.count = AsyncMock(return_value=0)

    with pytest.raises(ValueError):
        await db.get_my_agents(user_id="user-id", search_query="a\x00b")

    library.return_value.find_many.assert_not_awaited()


def _submission_version(
    owning_org_id: str | None,
    owning_user_id: str = "user-1",
):
    """Minimal object graph for delete/edit authz checks (attr reads only)."""
    from unittest.mock import MagicMock

    version = MagicMock()
    version.id = "slv-1"
    version.storeListingId = "sl-1"
    version.agentGraphId = "graph-1"
    version.agentGraphVersion = 1
    version.submissionStatus = prisma.enums.SubmissionStatus.PENDING
    version.StoreListing = MagicMock()
    version.StoreListing.owningOrgId = owning_org_id
    version.StoreListing.owningUserId = owning_user_id
    version.AgentGraph = MagicMock()
    version.AgentGraph.id = "graph-1"
    version.AgentGraph.version = 1
    version.AgentGraph.userId = owning_user_id
    version.AgentGraph.organizationId = owning_org_id
    version.AgentGraph.teamId = None
    return version


@pytest.mark.asyncio(loop_scope="session")
async def test_delete_store_submission_allows_owner(mocker):
    tx, versions = mock_submission_deletion(
        mocker, owning_user_id="user-1", owning_org_id="org-A"
    )
    await db.delete_store_submission_or_raise(
        user_id="user-1", store_listing_version_id="slv-1", organization_id="org-A"
    )

    tx.query_raw.assert_awaited_once()
    versions.delete_many.assert_awaited_once_with(
        where={
            "id": "slv-1",
            "submissionStatus": {"not": prisma.enums.SubmissionStatus.APPROVED},
        }
    )
    versions.count.assert_awaited_once_with(where={"storeListingId": "sl-1"})


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    ("owning_user_id", "owning_org_id", "caller_org_id"),
    [
        (None, None, "org-A"),
        ("user-2", None, None),
        ("user-1", "org-B", "org-A"),
    ],
    ids=["missing", "another-user", "another-org"],
)
async def test_delete_store_submission_missing_or_foreign(
    mocker, owning_user_id, owning_org_id, caller_org_id
):
    _, versions = mock_submission_deletion(
        mocker, owning_user_id=owning_user_id, owning_org_id=owning_org_id
    )

    with pytest.raises(store_exceptions.SubmissionNotFoundError):
        await db.delete_store_submission_or_raise("user-1", "slv-1", caller_org_id)

    versions.delete_many.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_delete_store_submission_approved(mocker):
    _, versions = mock_submission_deletion(
        mocker,
        owning_user_id="user-1",
        owning_org_id="org-A",
        status=prisma.enums.SubmissionStatus.APPROVED,
    )

    with pytest.raises(
        store_exceptions.InvalidOperationError, match="approved store listings"
    ):
        await db.delete_store_submission_or_raise("user-1", "slv-1", "org-A")

    versions.delete_many.assert_awaited_once_with(
        where={
            "id": "slv-1",
            "submissionStatus": {"not": prisma.enums.SubmissionStatus.APPROVED},
        }
    )
    versions.count.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_edit_store_submission_blocks_cross_org(mocker):
    from backend.api.features.store import exceptions as store_exceptions

    version = _submission_version(owning_org_id="org-B")
    mock_client = AsyncMock()
    mock_client.find_first.return_value = version
    mocker.patch.object(
        prisma.models.StoreListingVersion, "prisma", return_value=mock_client
    )

    with pytest.raises(store_exceptions.UnauthorizedError):
        await db.edit_store_submission(
            user_id="user-1",
            store_listing_version_id="slv-1",
            name="New Name",
            sub_heading="Find test agents fast",
            organization_id="org-A",
        )
    mock_client.update_many.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_edit_store_submission_refuses_one_reviewed_since_its_check(mocker):
    """The write requires PENDING itself, so a verdict that lands after the
    status read stands."""
    from backend.api.features.store import exceptions as store_exceptions

    mock_client = AsyncMock()
    mock_client.find_first.return_value = _submission_version(owning_org_id=None)
    mock_client.update_many.return_value = 0
    mocker.patch.object(
        prisma.models.StoreListingVersion, "prisma", return_value=mock_client
    )
    # The edit runs under the creator's live access to the graph, with the
    # version's row locked, in one transaction.
    mocker.patch.object(
        db, "live_agent_graph_access_barrier", side_effect=_allowed_graph_barrier
    )
    mocker.patch.object(db, "_lock_store_row", AsyncMock(return_value=True))
    mocker.patch(
        "backend.api.features.store.db.transaction",
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=mocker.MagicMock()),
            __aexit__=AsyncMock(return_value=False),
        ),
    )

    with pytest.raises(store_exceptions.InvalidOperationError):
        await db.edit_store_submission(
            user_id="user-1",
            store_listing_version_id="slv-1",
            name="New Name",
            sub_heading="Find test agents fast",
        )
    where = mock_client.update_many.call_args.kwargs["where"]
    assert where == {
        "id": "slv-1",
        "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
    }


def _patch_submission_stats(mocker):
    """Stub the raw-SQL stats aggregate so where-clause unit tests stay
    database-free."""
    mocker.patch.object(
        db,
        "_get_submission_stats",
        AsyncMock(
            return_value=db.store_model.SubmissionStats(
                total=0, approved=0, pending=0, total_runs=0, average_rating=None
            )
        ),
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_submissions_org_visibility(mocker):
    """Org-home lists include only org-home and active-team submissions."""
    mock_client = AsyncMock()
    mock_client.find_many.return_value = []
    mock_client.count.return_value = 0
    mocker.patch.object(
        prisma.models.StoreSubmission, "prisma", return_value=mock_client
    )
    # _get_submission_stats runs a raw SQL aggregate — patch it so this
    # where-clause unit test never touches the database.
    _patch_submission_stats(mocker)
    mocker.patch.object(
        db,
        "get_user_team_ids",
        AsyncMock(return_value=["team-A", "team-B"]),
    )

    await db.get_store_submissions(
        user_id="user-1", organization_id="org-A", search_query="tool"
    )

    where = mock_client.find_many.call_args.kwargs["where"]
    assert where["AND"] == [
        {
            "organization_id": "org-A",
            "OR": [
                {"team_id": None},
                {"team_id": {"in": ["team-A", "team-B"]}},
            ],
        }
    ]
    assert "user_id" not in where
    # search OR survives alongside the visibility filter
    assert any("name" in clause for clause in where["OR"])


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_submissions_exact_team_excludes_other_team_drafts(mocker):
    mock_client = AsyncMock()
    mock_client.find_many.return_value = []
    mock_client.count.return_value = 0
    mocker.patch.object(
        prisma.models.StoreSubmission, "prisma", return_value=mock_client
    )
    _patch_submission_stats(mocker)

    await db.get_store_submissions(
        user_id="user-1",
        organization_id="org-A",
        team_id_restriction="team-A",
    )

    where = mock_client.find_many.call_args.kwargs["where"]
    # Every submission carries an organization, so the exact team is all.
    assert where["AND"] == [{"organization_id": "org-A", "team_id": "team-A"}]


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_submissions_without_org_strict_ownership(mocker):
    mock_client = AsyncMock()
    mock_client.find_many.return_value = []
    mock_client.count.return_value = 0
    mocker.patch.object(
        prisma.models.StoreSubmission, "prisma", return_value=mock_client
    )
    _patch_submission_stats(mocker)

    await db.get_store_submissions(user_id="user-1")

    where = mock_client.find_many.call_args.kwargs["where"]
    assert where["user_id"] == "user-1"
    assert "AND" not in where


# ---- Public agent download: the listing version is the authorization ---- #


@pytest.mark.asyncio(loop_scope="session")
async def test_get_agent_requires_installable_listing_version(mocker):
    """`get_agent()` serves the unauthenticated download endpoint, so it must
    gate on the listing version being publicly installable — APPROVED, not
    deleted, available, on a listing that still exists."""
    mock_client = AsyncMock()
    mock_client.find_first.return_value = None
    mocker.patch.object(
        prisma.models.StoreListingVersion, "prisma", return_value=mock_client
    )
    mock_sub_graphs = mocker.patch.object(db, "get_sub_graphs", new_callable=AsyncMock)

    with pytest.raises(NotFoundError):
        await db.get_agent("version123")

    where = mock_client.find_first.call_args.kwargs["where"]
    assert where["id"] == "version123"
    assert where["submissionStatus"] == prisma.enums.SubmissionStatus.APPROVED
    assert where["isDeleted"] is False
    assert where["isAvailable"] is True
    assert where["StoreListing"] == {"is": {"isDeleted": False}}
    # A non-installable version must never reach the graph.
    mock_sub_graphs.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_get_agent_skips_graph_access_check(mocker):
    """The caller is anonymous, so a graph access check would deny —
    `get_agent()` authorizes against the listing instead, and reads the graph
    with it in the same query."""
    graph_row = prisma.models.AgentGraph(
        id="graph-1",
        version=3,
        name="Listed",
        description="",
        userId="publisher",
        ownerType="USER",
        isActive=True,
        createdAt=datetime.now(),
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        Nodes=[],
        organizationId="org-1",
    )
    mock_client = AsyncMock()
    mock_client.find_first.return_value = mocker.Mock(AgentGraph=graph_row)
    mocker.patch.object(
        prisma.models.StoreListingVersion, "prisma", return_value=mock_client
    )
    mock_sub_graphs = mocker.patch.object(
        db, "get_sub_graphs", new_callable=AsyncMock, return_value=[]
    )

    result = await db.get_agent("version123")

    assert (result.id, result.version) == ("graph-1", 3)
    # An export names no account, the publisher's included.
    assert result.user_id == ""
    mock_sub_graphs.assert_awaited_once_with(graph_row)


@pytest.fixture
def store_agent_query(mocker):
    """Capture the where/order Prisma is asked for, without a database."""
    mock = mocker.patch("prisma.models.StoreAgent.prisma")
    mock.return_value.find_many = AsyncMock(return_value=[])
    mock.return_value.count = AsyncMock(return_value=0)
    return mock.return_value.find_many


@pytest.mark.asyncio(loop_scope="session")
async def test_category_filter_matches_the_canonical_value_and_its_aliases(
    store_agent_query,
):
    await db.get_store_agents(category="content")

    matches = store_agent_query.call_args.kwargs["where"]["categories"]["has_some"]
    assert "content" in matches
    assert "writing" in matches


@pytest.mark.asyncio(loop_scope="session")
async def test_uncategorised_listings_are_shown_while_the_setting_is_off(
    store_agent_query,
):
    assert (
        store_categories.settings.config.marketplace_require_canonical_category is False
    )

    await db.get_store_agents()

    assert "categories" not in store_agent_query.call_args.kwargs["where"]


@pytest.mark.asyncio(loop_scope="session")
async def test_uncategorised_listings_are_hidden_when_the_setting_is_on(
    store_agent_query, monkeypatch
):
    monkeypatch.setattr(
        store_categories.settings.config,
        "marketplace_require_canonical_category",
        True,
    )

    await db.get_store_agents()

    matches = store_agent_query.call_args.kwargs["where"]["categories"]["has_some"]
    assert set(store_categories.all_category_match_values()) == set(matches)


@pytest.mark.asyncio(loop_scope="session")
async def test_get_available_graph_never_carries_picked_files(mocker):
    """[SECRT-1772] A marketplace listing's graph is public, so the files the
    publisher picked, and the credentials embedded in them, are cleared."""
    picked = {"_credentials_id": "publisher-cred", "id": "sheet-1", "name": "Budget"}
    graph_row = prisma.models.AgentGraph(
        id="g-1",
        version=1,
        name="Sheets",
        description="",
        userId="publisher",
        ownerType="USER",
        isActive=True,
        createdAt=datetime.now(),
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        Nodes=[
            prisma.models.AgentNode(
                id="node-1",
                agentBlockId=GoogleSheetsReadBlock().id,
                agentGraphId="g-1",
                agentGraphVersion=1,
                constantInput=json.dumps({"spreadsheet": picked, "range": "A1"}),
                metadata="{}",
            )
        ],
        organizationId="org-1",
    )
    listing_client = AsyncMock()
    listing_client.find_first.return_value = mocker.MagicMock(
        AgentGraph=graph_row,
        isAvailable=True,
        submissionStatus=prisma.enums.SubmissionStatus.APPROVED,
    )
    mocker.patch.object(
        prisma.models.StoreListingVersion, "prisma", return_value=listing_client
    )

    graph = await db.get_available_graph("slv-1", hide_nodes=False)

    assert graph.nodes[0].input_default == {"spreadsheet": None, "range": "A1"}


@pytest.mark.asyncio
async def test_get_available_graph_lets_the_sub_workflow_bound_through(mocker):
    """Its global handler answers 400; a DatabaseError would answer 500."""
    # A listed version, so the read goes on to its sub-workflows.
    listed = MagicMock(
        isAvailable=True, submissionStatus=prisma.enums.SubmissionStatus.APPROVED
    )
    mocker.patch.object(
        prisma.models.StoreListingVersion,
        "prisma",
        return_value=MagicMock(find_first=AsyncMock(return_value=listed)),
    )
    mocker.patch.object(
        db,
        "get_sub_graphs",
        AsyncMock(side_effect=SubGraphsTooLargeError("too large")),
    )

    with pytest.raises(SubGraphsTooLargeError):
        await db.get_available_graph("slv-1", hide_nodes=False, include_subgraphs=True)


PRIVATE_URL = "https://storage.googleapis.com/media-bucket/users/owner-id/images"
PUBLIC_URL = "https://storage.googleapis.com/public-bucket/users/owner-id/images"


@pytest.fixture
def public_media_bucket(mocker):
    mocker.patch(
        "backend.api.features.store.db.public_media.publishing_enabled",
        return_value=True,
    )


def _publish_mock(mocker, **kwargs):
    return mocker.patch(
        "backend.api.features.store.db.public_media.publish_urls",
        new_callable=AsyncMock,
        **kwargs,
    )


@pytest.fixture
def review_mocks(mocker):
    """review_store_submission without a database, with the creator's live
    access to every graph it publishes held open. The version's media and the
    owner's avatar are all in the private media bucket."""
    mocker.patch.object(
        db, "live_agent_graph_access_barrier", side_effect=_allowed_graph_barrier
    )
    mocker.patch.object(
        db, "agent_graph_attachment_barriers", side_effect=_allowed_attachment_barriers
    )
    mocker.patch.object(db, "_lock_store_row", AsyncMock(return_value=True))
    now = datetime.now()
    listing = prisma.models.StoreListing(
        id="listing-id",
        createdAt=now,
        updatedAt=now,
        isDeleted=False,
        hasApprovedVersion=False,
        slug="test-agent",
        agentGraphId="agent-id",
        owningUserId="owner-id",
        useForOnboarding=False,
        owningOrgId="org-1",
    )
    graph = prisma.models.AgentGraph(
        id="agent-id",
        version=1,
        userId="owner-id",
        ownerType="USER",
        createdAt=now,
        isActive=True,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        organizationId="org-1",
    )
    version = prisma.models.StoreListingVersion(
        id="version-id",
        agentGraphId="agent-id",
        agentGraphVersion=1,
        name="Test Agent",
        description="Test description",
        createdAt=now,
        updatedAt=now,
        subHeading="",
        imageUrls=[f"{PRIVATE_URL}/a.png", "https://example.com/b.png"],
        videoUrl=f"{PRIVATE_URL}/../videos/v.mp4",
        agentOutputDemoUrl=f"{PRIVATE_URL}/demo.png",
        categories=[],
        isFeatured=False,
        isDeleted=False,
        version=1,
        storeListingId="listing-id",
        submissionStatus=prisma.enums.SubmissionStatus.PENDING,
        isAvailable=True,
        submittedAt=now,
        StoreListing=listing,
        AgentGraph=graph,
        organizationId="org-1",
    )
    profile = prisma.models.Profile(
        id="profile-id",
        userId="owner-id",
        name="Owner",
        username="owner",
        description="",
        links=[],
        avatarUrl=f"{PRIVATE_URL}/avatar.png",
        isFeatured=False,
        createdAt=now,
        updatedAt=now,
    )

    stored = [version]

    def update_version(where, data, include=None):
        stored[0] = stored[0].model_copy(
            update={key: value for key, value in data.items() if key != "Reviewer"}
        )
        return stored[0]

    mock_slv = mocker.patch("prisma.models.StoreListingVersion.prisma")
    mock_slv.return_value.find_unique = AsyncMock(return_value=version)
    mock_slv.return_value.find_first = AsyncMock(return_value=None)
    mock_slv.return_value.update = AsyncMock(side_effect=update_version)
    mock_slv.return_value.count = AsyncMock(return_value=1)
    mock_slv.return_value.update_many = AsyncMock(return_value=1)
    mock_listing = mocker.patch("prisma.models.StoreListing.prisma")
    mock_listing.return_value.update = AsyncMock()
    mock_listing.return_value.update_many = AsyncMock(return_value=0)
    mock_listing.return_value.find_first = AsyncMock(return_value=listing)
    locked_review = mocker.patch.object(
        submission_review_state,
        "query_raw_with_schema",
        new_callable=AsyncMock,
        return_value=[
            submission_review_state.LockedReviewTarget(
                active_version_id=None,
                is_deleted=False,
                submission_status=version.submissionStatus,
            )
        ],
    )
    mocker.patch("prisma.models.AgentGraph.prisma").return_value.update = AsyncMock()
    mock_members = mocker.patch("prisma.models.OrgMember.prisma")
    mock_members.return_value.find_many = AsyncMock(return_value=[])
    mock_profile = mocker.patch("prisma.models.Profile.prisma")
    mock_profile.return_value.find_unique = AsyncMock(return_value=profile)
    mock_profile.return_value.update_many = AsyncMock()
    mocker.patch(
        "backend.api.features.store.db.transaction",
        return_value=AsyncMock(
            __aenter__=AsyncMock(return_value=MagicMock(execute_raw=AsyncMock())),
            __aexit__=AsyncMock(return_value=False),
        ),
    )
    mocker.patch(
        "backend.api.features.store.db.get_sub_graphs",
        new_callable=AsyncMock,
        return_value=[],
    )
    mocker.patch(
        "backend.api.features.store.db.ensure_embedding", new_callable=AsyncMock
    )
    mocker.patch(
        "backend.api.features.store.db._send_submission_review_notification",
        new_callable=AsyncMock,
    )
    return mocker.MagicMock(
        slv=mock_slv.return_value,
        profile=mock_profile.return_value,
        listing=mock_listing.return_value,
        locked_review=locked_review,
        members=mock_members.return_value,
        version=version,
    )


async def _review(is_approved: bool):
    return await db.review_store_submission(
        store_listing_version_id="version-id",
        is_approved=is_approved,
        external_comments="",
        internal_comments="",
        reviewer_id="reviewer-id",
    )


def test_review_compares_every_field_an_edit_can_write():
    edit = ast.parse(inspect.getsource(db.edit_store_submission))
    edit_values = next(
        call
        for call in ast.walk(edit)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "StoreListingVersionUpdateManyMutationInput"
    )
    review = ast.parse(inspect.getsource(db._ensure_reviewed_content_unchanged))
    count = next(
        call
        for call in ast.walk(review)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "count"
    )
    where = next(keyword.value for keyword in count.keywords if keyword.arg == "where")
    assert isinstance(where, ast.Dict)
    checked = {key.value for key in where.keys if isinstance(key, ast.Constant)}
    assert checked - {"id"} == {keyword.arg for keyword in edit_values.keywords}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "schedule,expected", [("bad cron", None), ("0 9 * * fri-mon", "0 9 * * fri-mon")]
)
async def test_approval_copies_only_valid_recommended_schedules(
    mocker, review_mocks, schedule, expected
):
    submission = review_mocks.version.model_copy(
        update={"recommendedScheduleCron": schedule}
    )
    graph_db = prisma.models.AgentGraph.prisma()

    await db._approve_direct_submission(mocker.MagicMock(), submission)

    assert (
        graph_db.update.await_args.kwargs["data"]["recommendedScheduleCron"] == expected
    )


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("first_listing", [True, False])
async def test_parent_does_not_publish_over_a_different_new_revision(
    mocker, first_listing
):
    graph = mocker.Mock(id="child", version=1)
    original = None if first_listing else mocker.Mock(Versions=[])
    pending = mocker.Mock(
        id="new",
        version=1,
        agentGraphVersion=2,
        isAvailable=True,
        isDeleted=False,
        submissionStatus=prisma.enums.SubmissionStatus.PENDING,
    )
    listing = mocker.Mock(id="listing", Versions=[pending])
    mocker.patch.object(db, "_lock_submission_version", new=AsyncMock())
    mocker.patch.object(
        db,
        "_sub_agent_listing",
        new=AsyncMock(side_effect=[(original, []), (listing, [])]),
    )
    versions = mocker.patch.object(prisma.models.StoreListingVersion, "prisma")
    with pytest.raises(ConflictError, match="changed during review"):
        await db._approve_sub_agent(mocker.MagicMock(), graph, "parent", 1, "user")
    versions.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "is_deleted, status",
    [
        (False, prisma.enums.SubmissionStatus.APPROVED),
        (True, prisma.enums.SubmissionStatus.PENDING),
    ],
    ids=["other-parents-hidden-approval", "withdrawn-while-waiting"],
)
async def test_parent_appends_past_versions_that_do_not_block_it(
    mocker, is_deleted, status
):
    graph = mocker.Mock(id="child", version=1)
    arrived = mocker.Mock(
        id="new",
        version=1,
        agentGraphVersion=2,
        isAvailable=is_deleted,
        isDeleted=is_deleted,
        submissionStatus=status,
    )
    listing = mocker.Mock(id="listing", Versions=[arrived])
    mocker.patch.object(db, "_lock_submission_version", new=AsyncMock())
    mocker.patch.object(
        db,
        "_sub_agent_listing",
        new=AsyncMock(side_effect=[(mocker.Mock(Versions=[]), []), (listing, [])]),
    )
    mocker.patch.object(db, "_create_sub_agent_version_data", return_value={})
    versions = mocker.patch.object(prisma.models.StoreListingVersion, "prisma")
    versions.return_value.create = AsyncMock()
    listings = mocker.patch.object(prisma.models.StoreListing, "prisma")
    listings.return_value.update = AsyncMock()

    await db._approve_sub_agent(mocker.MagicMock(), graph, "parent", 1, "user")

    versions.return_value.create.assert_awaited_once()
    assert versions.return_value.create.await_args.kwargs["data"]["version"] == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_a_dependency_conflict_stops_the_parent_review(mocker, review_mocks):
    graph = review_mocks.version.AgentGraph
    children = [
        graph.model_copy(update={"id": name}) for name in ("child-a", "child-b")
    ]
    mocker.patch.object(db, "get_sub_graphs", AsyncMock(return_value=children))
    approve = mocker.patch.object(
        db,
        "_approve_sub_agent",
        AsyncMock(side_effect=[ConflictError("changed during review"), None]),
    )

    with pytest.raises(ConflictError, match="changed during review"):
        await _review(is_approved=True)

    approve.assert_awaited_once()
    review_mocks.slv.update.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("is_approved", [True, False], ids=["approve", "reject"])
async def test_a_verdict_refuses_a_submission_edited_since_its_read(
    review_mocks, is_approved: bool
):
    review_mocks.slv.count = AsyncMock(return_value=0)

    with pytest.raises(ConflictError, match="changed during review"):
        await _review(is_approved=is_approved)

    where = review_mocks.slv.count.await_args.kwargs["where"]
    assert (where["id"], where["name"], where["imageUrls"]) == (
        "version-id",
        "Test Agent",
        {"equals": review_mocks.version.imageUrls},
    )
    review_mocks.slv.update.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_approve_publishes_media_and_rewrites_the_rows(
    mocker, public_media_bucket, review_mocks
):
    publish = _publish_mock(
        mocker,
        return_value={
            f"{PRIVATE_URL}/a.png": f"{PUBLIC_URL}/a.png",
            f"{PRIVATE_URL}/demo.png": f"{PUBLIC_URL}/demo.png",
            f"{PRIVATE_URL}/avatar.png": f"{PUBLIC_URL}/avatar.png",
        },
    )

    result = await _review(is_approved=True)

    assert publish.await_args_list == [
        call([f"{PRIVATE_URL}/avatar.png"], ["owner-id"]),
        call(
            [
                f"{PRIVATE_URL}/a.png",
                "https://example.com/b.png",
                f"{PRIVATE_URL}/../videos/v.mp4",
                f"{PRIVATE_URL}/demo.png",
            ],
            {"owner-id"},
        ),
    ]
    media_update = review_mocks.slv.update.await_args_list[-1].kwargs
    assert media_update["where"] == {"id": "version-id"}
    assert media_update["data"] == {
        "imageUrls": [f"{PUBLIC_URL}/a.png", "https://example.com/b.png"],
        "agentOutputDemoUrl": f"{PUBLIC_URL}/demo.png",
    }
    review_mocks.profile.update_many.assert_awaited_once_with(
        where={"id": "profile-id", "avatarUrl": f"{PRIVATE_URL}/avatar.png"},
        data={"avatarUrl": f"{PUBLIC_URL}/avatar.png"},
    )
    assert result.status == prisma.enums.SubmissionStatus.APPROVED
    assert result.image_urls == [f"{PUBLIC_URL}/a.png", "https://example.com/b.png"]
    assert result.video_url == f"{PRIVATE_URL}/../videos/v.mp4"
    assert result.agent_output_demo_url == f"{PUBLIC_URL}/demo.png"


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approval_never_touches_another_creators_sub_agent_listing(
    mocker, review_mocks
):
    _sub_agent_listed_by(mocker, review_mocks, "another-creator")

    with pytest.raises(PreconditionFailed):
        await _review(is_approved=True)

    review_mocks.slv.create.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approval_versions_its_creators_sub_agent_listing(
    mocker, review_mocks
):
    _sub_agent_listed_by(mocker, review_mocks, "owner-id")

    await _review(is_approved=True)

    review_mocks.slv.create.assert_awaited_once()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("approved_while_waiting", [False, True])
async def test_parent_approval_reuses_an_approved_child_graph_version(
    mocker, review_mocks, approved_while_waiting
):
    _sub_agent_listed_by(mocker, review_mocks, "owner-id")
    child = review_mocks.listing.find_first.return_value
    pending = _pending_version().model_copy(
        update={
            "id": "new-child-submission",
            "storeListingId": child.id,
            "agentGraphId": child.agentGraphId,
            "version": 2,
        }
    )
    approved = pending.model_copy(
        update={
            "id": "approved-child",
            "version": 1,
            "isAvailable": False,
            "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
        }
    )
    child.Versions = [pending, approved]
    if approved_while_waiting:
        review_mocks.listing.find_first.side_effect = [None, child]

    result = await _review(is_approved=True)

    assert result.status == prisma.enums.SubmissionStatus.APPROVED
    review_mocks.slv.create.assert_not_awaited()
    review_mocks.slv.update_many.assert_not_awaited()
    review_mocks.listing.update.assert_awaited_once()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approval_of_a_workflow_running_another_users_unpublished_workflow_is_refused(
    mocker, review_mocks
):
    foreign_refs = mocker.patch(
        "backend.api.features.store.db.foreign_sub_graph_refs",
        new_callable=AsyncMock,
        return_value=[("their-graph", 2)],
    )

    with pytest.raises(PreconditionFailed, match="#their-graph v2"):
        await _review(is_approved=True)

    assert foreign_refs.await_args.args[0].id == "agent-id"
    review_mocks.slv.update.assert_not_awaited()
    review_mocks.listing.update.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_workflow_running_another_users_unpublished_workflow_can_be_rejected(
    mocker, review_mocks
):
    foreign_refs = mocker.patch(
        "backend.api.features.store.db.foreign_sub_graph_refs",
        new_callable=AsyncMock,
        return_value=[("their-graph", 2)],
    )

    result = await _review(is_approved=False)

    assert result.status == prisma.enums.SubmissionStatus.REJECTED
    foreign_refs.assert_not_awaited()


def _sub_agent_listed_by(mocker, review_mocks, owning_user_id: str) -> None:
    """The approved graph runs one of its owner's graphs, listed by *owning_user_id*."""
    now = datetime.now()
    mocker.patch(
        "backend.api.features.store.db.get_sub_graphs",
        new_callable=AsyncMock,
        return_value=[
            prisma.models.AgentGraph(
                id="sub-agent-id",
                version=1,
                userId="owner-id",
                ownerType="USER",
                createdAt=now,
                isActive=True,
                visibility=prisma.enums.ResourceVisibility.PRIVATE,
                organizationId="org-1",
            )
        ],
    )
    review_mocks.listing.find_first = AsyncMock(
        return_value=prisma.models.StoreListing(
            id="sub-listing-id",
            createdAt=now,
            updatedAt=now,
            isDeleted=False,
            hasApprovedVersion=True,
            slug="sub-agent",
            agentGraphId="sub-agent-id",
            owningUserId=owning_user_id,
            useForOnboarding=False,
            Versions=[],
            owningOrgId="org-1",
        )
    )
    review_mocks.slv.create = AsyncMock()


@pytest.mark.asyncio(loop_scope="session")
async def test_review_lets_the_sub_workflow_bound_through(mocker, review_mocks):
    """Its global handler answers 400; a DatabaseError would answer 500."""
    mocker.patch(
        "backend.api.features.store.db.get_sub_graphs",
        new_callable=AsyncMock,
        side_effect=SubGraphsTooLargeError("too large"),
    )

    with pytest.raises(SubGraphsTooLargeError):
        await _review(is_approved=True)


@pytest.mark.asyncio(loop_scope="session")
async def test_reject_does_not_publish_media(mocker, public_media_bucket, review_mocks):
    publish = _publish_mock(mocker, return_value={})

    result = await _review(is_approved=False)

    publish.assert_not_awaited()
    assert review_mocks.slv.update.await_count == 1
    review_mocks.profile.update_many.assert_not_awaited()
    assert result.status == prisma.enums.SubmissionStatus.REJECTED


@pytest.mark.asyncio(loop_scope="session")
async def test_approve_does_nothing_with_media_when_publishing_is_off(
    mocker, review_mocks
):
    mocker.patch(
        "backend.api.features.store.db.public_media.publishing_enabled",
        return_value=False,
    )
    publish = _publish_mock(mocker, return_value={})

    result = await _review(is_approved=True)

    publish.assert_not_awaited()
    assert review_mocks.slv.update.await_count == 1
    assert result.image_urls[0] == f"{PRIVATE_URL}/a.png"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_verdict_notifies_the_creator(mocker, review_mocks):
    _publish_mock(mocker, return_value={})
    notify = mocker.patch(
        "backend.api.features.store.db._send_submission_review_notification",
        new_callable=AsyncMock,
    )

    await _review(is_approved=True)

    notify.assert_awaited_once()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approval_can_leave_the_creator_unnotified(mocker, review_mocks):
    _publish_mock(mocker, return_value={})
    notify = mocker.patch(
        "backend.api.features.store.db._send_submission_review_notification",
        new_callable=AsyncMock,
    )

    result = await db.review_store_submission(
        store_listing_version_id="version-id",
        is_approved=True,
        external_comments="",
        internal_comments="",
        reviewer_id="reviewer-id",
        notify_creator=False,
    )

    notify.assert_not_awaited()
    assert result.status == prisma.enums.SubmissionStatus.APPROVED
    review_mocks.listing.update.assert_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_approve_succeeds_when_publishing_fails(
    mocker, public_media_bucket, review_mocks
):
    _publish_mock(mocker, side_effect=Exception("GCS is down"))

    result = await _review(is_approved=True)

    assert result.status == prisma.enums.SubmissionStatus.APPROVED
    assert result.image_urls[0] == f"{PRIVATE_URL}/a.png"
    assert review_mocks.slv.update.await_count == 1
    review_mocks.profile.update_many.assert_not_awaited()


def _avatar_profile(avatar_url: str) -> prisma.models.Profile:
    return prisma.models.Profile(
        id="profile-id",
        userId="owner-id",
        name="Owner",
        username="owner",
        description="",
        links=[],
        avatarUrl=avatar_url,
        isFeatured=False,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
    )


@pytest.mark.parametrize(
    "store_listing, skill_listing, published",
    [(True, False, True), (False, True, True), (False, False, False)],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile_publishes_a_live_creators_new_avatar(
    mocker, public_media_bucket, store_listing, skill_listing, published
):
    old = _avatar_profile(f"{PRIVATE_URL}/old.png")
    saved = _avatar_profile(f"{PRIVATE_URL}/new.png")
    mock_profile = mocker.patch("prisma.models.Profile.prisma")
    mock_profile.return_value.find_first = AsyncMock(return_value=old)
    mock_profile.return_value.update = AsyncMock(
        side_effect=lambda where, data: saved.model_copy(update=dict(data))
    )
    mock_profile.return_value.update_many = AsyncMock(return_value=1)
    mock_profile.return_value.find_unique = AsyncMock(
        return_value=_avatar_profile(f"{PUBLIC_URL}/new.png")
    )
    mock_listing = mocker.patch("prisma.models.StoreListing.prisma")
    mock_listing.return_value.find_first = AsyncMock(
        return_value=mocker.MagicMock() if store_listing else None
    )
    mocker.patch("prisma.models.SkillListing.prisma").return_value.find_first = (
        AsyncMock(return_value=mocker.MagicMock() if skill_listing else None)
    )
    publish = _publish_mock(
        mocker, return_value={f"{PRIVATE_URL}/new.png": f"{PUBLIC_URL}/new.png"}
    )

    result = await db.update_profile(
        "owner-id",
        ProfileUpdateRequest(
            name="Owner",
            username="owner",
            description="",
            links=[],
            avatar_url=f"{PRIVATE_URL}/new.png",
        ),
    )

    live_where = mock_listing.return_value.find_first.await_args.kwargs["where"]
    assert live_where == {
        "owningUserId": "owner-id",
        "isDeleted": False,
        "hasApprovedVersion": True,
    }
    if published:
        publish.assert_awaited_once_with([f"{PRIVATE_URL}/new.png"], ["owner-id"])
        mock_profile.return_value.update_many.assert_awaited_once_with(
            where={"id": "profile-id", "avatarUrl": f"{PRIVATE_URL}/new.png"},
            data={"avatarUrl": f"{PUBLIC_URL}/new.png"},
        )
        assert result.avatar_url == f"{PUBLIC_URL}/new.png"
    else:
        publish.assert_not_awaited()
        assert result.avatar_url == f"{PRIVATE_URL}/new.png"


@pytest.mark.asyncio(loop_scope="session")
async def test_update_profile_saves_when_publishing_the_avatar_fails(
    mocker, public_media_bucket
):
    profile = _avatar_profile(f"{PRIVATE_URL}/new.png")
    mock_profile = mocker.patch("prisma.models.Profile.prisma")
    mock_profile.return_value.find_first = AsyncMock(return_value=profile)
    mock_profile.return_value.update = AsyncMock(return_value=profile)
    mocker.patch("prisma.models.StoreListing.prisma").return_value.find_first = (
        AsyncMock(return_value=mocker.MagicMock())
    )
    _publish_mock(mocker, side_effect=Exception("GCS is down"))

    result = await db.update_profile(
        "owner-id",
        ProfileUpdateRequest(
            name="Owner",
            username="owner",
            description="",
            links=[],
            avatar_url=f"{PRIVATE_URL}/new.png",
        ),
    )

    assert result.avatar_url == f"{PRIVATE_URL}/new.png"
    mock_profile.return_value.update.assert_awaited_once()


@pytest.mark.asyncio(loop_scope="session")
async def test_avatar_publish_does_not_overwrite_a_newer_avatar(
    mocker, public_media_bucket
):
    saved = _avatar_profile(f"{PRIVATE_URL}/first.png")
    row = [saved]

    def update(where, data):
        row[0] = row[0].model_copy(update=dict(data))
        return row[0]

    def update_many(where, data):
        if all(getattr(row[0], key) == value for key, value in where.items()):
            update(where, data)
            return 1
        return 0

    mock_profile = mocker.patch("prisma.models.Profile.prisma")
    mock_profile.return_value.update = AsyncMock(side_effect=update)
    mock_profile.return_value.update_many = AsyncMock(side_effect=update_many)
    mock_profile.return_value.find_unique = AsyncMock(side_effect=lambda where: row[0])
    mocker.patch("prisma.models.StoreListing.prisma").return_value.find_first = (
        AsyncMock(return_value=mocker.MagicMock())
    )

    async def publish_while_a_newer_avatar_is_saved(urls, user_id):
        row[0] = row[0].model_copy(update={"avatarUrl": f"{PUBLIC_URL}/second.png"})
        return {f"{PRIVATE_URL}/first.png": f"{PUBLIC_URL}/first.png"}

    _publish_mock(mocker, side_effect=publish_while_a_newer_avatar_is_saved)

    result = await db._publish_live_creator_avatar("owner-id", saved)

    assert row[0].avatarUrl == f"{PUBLIC_URL}/second.png"
    assert result.avatarUrl == f"{PUBLIC_URL}/second.png"


@pytest.mark.asyncio(loop_scope="session")
async def test_approve_keeps_the_published_avatar_when_the_version_write_fails(
    mocker, public_media_bucket, review_mocks
):
    _publish_mock(
        mocker,
        return_value={
            f"{PRIVATE_URL}/a.png": f"{PUBLIC_URL}/a.png",
            f"{PRIVATE_URL}/avatar.png": f"{PUBLIC_URL}/avatar.png",
        },
    )
    save_review = review_mocks.slv.update.side_effect

    def fail_the_media_write(where, data, include=None):
        if review_mocks.slv.update.await_count > 1:
            raise Exception("database is down")
        return save_review(where, data, include)

    review_mocks.slv.update.side_effect = fail_the_media_write

    result = await _review(is_approved=True)

    assert result.status == prisma.enums.SubmissionStatus.APPROVED
    assert result.image_urls[0] == f"{PRIVATE_URL}/a.png"
    review_mocks.profile.update_many.assert_awaited_once_with(
        where={"id": "profile-id", "avatarUrl": f"{PRIVATE_URL}/avatar.png"},
        data={"avatarUrl": f"{PUBLIC_URL}/avatar.png"},
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_approve_publishes_media_uploaded_by_org_members(
    mocker, public_media_bucket, review_mocks
):
    review_mocks.version.StoreListing.owningOrgId = "org-id"
    review_mocks.members.find_many.return_value = [
        mocker.MagicMock(userId="owner-id"),
        mocker.MagicMock(userId="member-id"),
    ]
    publish = _publish_mock(mocker, return_value={})

    await _review(is_approved=True)

    assert review_mocks.members.find_many.await_args.kwargs["where"] == {
        "orgId": "org-id",
        "status": prisma.enums.OrgMemberStatus.ACTIVE,
    }
    assert publish.await_args_list[-1].args[1] == {"owner-id", "member-id"}


@pytest.mark.asyncio(loop_scope="session")
async def test_reject_publishes_the_media_of_the_reactivated_version(
    mocker, public_media_bucket, review_mocks
):
    approved = _approved_version_of_listing_live_at(review_mocks, "version-id")
    previous = approved.model_copy(
        update={"id": "previous-id", "imageUrls": [f"{PRIVATE_URL}/old.png"]}
    )
    review_mocks.slv.find_unique.side_effect = lambda where, include=None: (
        previous if where["id"] == "previous-id" else approved
    )
    review_mocks.slv.find_first.return_value = previous
    publish = _publish_mock(mocker, return_value={})

    await _review(is_approved=False)

    assert (
        call(
            [
                f"{PRIVATE_URL}/old.png",
                f"{PRIVATE_URL}/../videos/v.mp4",
                f"{PRIVATE_URL}/demo.png",
            ],
            {"owner-id"},
        )
        in publish.await_args_list
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_reactivation_skips_media_for_a_withdrawn_version(
    mocker, public_media_bucket, review_mocks
):
    review_mocks.slv.find_unique.return_value = review_mocks.version.model_copy(
        update={"submissionStatus": prisma.enums.SubmissionStatus.REJECTED}
    )
    publish = _publish_mock(mocker, return_value={})
    await db._publish_reactivated_media("version-id")
    publish.assert_not_awaited()
    review_mocks.slv.update_many.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_reject_completes_when_the_reactivated_version_fails_to_load(
    mocker, public_media_bucket, review_mocks
):
    approved = _approved_version_of_listing_live_at(review_mocks, "version-id")
    previous = review_mocks.version.model_copy(update={"id": "previous-id"})

    def find_unique(where, include=None):
        if where["id"] == "previous-id":
            raise prisma.errors.PrismaError("database is down")
        return approved

    review_mocks.slv.find_unique.side_effect = find_unique
    review_mocks.slv.find_first.return_value = previous
    publish = _publish_mock(mocker, return_value={})

    result = await _review(is_approved=False)

    assert result.status == prisma.enums.SubmissionStatus.REJECTED
    publish.assert_not_awaited()


def _approved_version_of_listing_live_at(review_mocks, active_version_id: str):
    review_mocks.locked_review.return_value = [
        submission_review_state.LockedReviewTarget(
            active_version_id=active_version_id,
            is_deleted=False,
            submission_status=prisma.enums.SubmissionStatus.APPROVED,
        )
    ]
    listing = review_mocks.version.StoreListing.model_copy(
        update={"activeVersionId": active_version_id, "hasApprovedVersion": True}
    )
    return review_mocks.version.model_copy(
        update={
            "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
            "StoreListing": listing,
        }
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_rejecting_an_older_approved_version_leaves_the_live_one(
    review_mocks,
):
    """#16872: pulling an old version moved the live page to another one."""
    review_mocks.slv.find_unique.return_value = _approved_version_of_listing_live_at(
        review_mocks, "live-version-id"
    )

    result = await _review(is_approved=False)

    assert result.status == prisma.enums.SubmissionStatus.REJECTED
    review_mocks.listing.update.assert_not_awaited()
    review_mocks.slv.find_first.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
async def test_rejecting_the_live_version_falls_back_to_the_newest_approved_one(
    review_mocks,
):
    """#16872: the fallback took whichever approved row came first, the oldest."""
    review_mocks.slv.find_unique.return_value = _approved_version_of_listing_live_at(
        review_mocks, "version-id"
    )
    newest_other = review_mocks.version.model_copy(update={"id": "v2-id", "version": 2})
    review_mocks.slv.find_first.return_value = newest_other

    await _review(is_approved=False)

    assert review_mocks.slv.find_first.await_args.kwargs["order"] == {"version": "desc"}
    review_mocks.listing.update.assert_awaited_once_with(
        where={"id": "listing-id"},
        data={"ActiveVersion": {"connect": {"id": "v2-id"}}},
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_organizations_submissions_are_counted_on_their_own(mocker):
    """The stats count the user's submissions in every organization; paging an
    organization's listing by that total ran out early or late."""
    mock_store_sub = mocker.patch("prisma.models.StoreSubmission.prisma")
    mock_store_sub.return_value.find_many = AsyncMock(return_value=[])
    mock_store_sub.return_value.count = AsyncMock(return_value=2)
    mocker.patch(
        "backend.api.features.store.db.query_raw_with_schema",
        AsyncMock(
            return_value=[
                SubmissionStats(
                    total=7, approved=3, pending=2, total_runs=99, average_rating=3.9
                )
            ]
        ),
    )
    mocker.patch.object(db, "get_user_team_ids", AsyncMock(return_value=[]))

    result = await db.get_store_submissions(
        user_id="user-id", page=1, page_size=20, organization_id="org-a"
    )

    assert result.pagination.total_items == 2
    count_where = mock_store_sub.return_value.count.call_args.kwargs["where"]
    assert (
        count_where == mock_store_sub.return_value.find_many.call_args.kwargs["where"]
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_submission_in_an_organization_needs_a_graph_from_it(mocker):
    """The user owns graphs in each of their organizations; submitting for one
    must not publish another's, nor a tenant-less one or another team's."""
    mocker.patch(
        "prisma.models.OrgMember.prisma",
        return_value=MagicMock(find_first=AsyncMock(return_value=MagicMock())),
    )
    find_graph = AsyncMock(return_value=None)
    mocker.patch(
        "prisma.models.AgentGraph.prisma",
        return_value=MagicMock(find_first=find_graph),
    )

    with pytest.raises(NotFoundError):
        await db.create_store_submission(
            user_id="user-id",
            graph_id="graph-1",
            graph_version=1,
            slug="agent",
            name="Agent",
            sub_heading="An agent",
            organization_id="org-a",
        )

    where = find_graph.call_args.kwargs["where"]
    assert where["organizationId"] == "org-a"
    assert where["teamId"] is None
    assert "OR" not in where


@pytest.mark.asyncio(loop_scope="session")
async def test_a_closed_accounts_creator_page_is_not_found(mocker):
    """Closing an account hides its creator page until it is reopened."""
    creator = mocker.patch("prisma.models.Creator.prisma")
    creator.return_value.find_unique = AsyncMock(return_value=MagicMock(num_agents=1))
    profile = mocker.patch("prisma.models.Profile.prisma")
    profile.return_value.find_unique = AsyncMock(
        return_value=MagicMock(userId="closed-user")
    )
    is_closed = mocker.patch.object(
        db, "is_account_closed", AsyncMock(return_value=True)
    )

    with pytest.raises(db.store_exceptions.CreatorNotFoundError):
        await db.get_store_creator("creator")

    profile.return_value.find_unique.assert_awaited_once_with(
        where={"username": "creator"}
    )
    is_closed.assert_awaited_once_with("closed-user")


@pytest.mark.asyncio(loop_scope="session")
async def test_get_store_submissions_search_escapes_like_wildcards(mocker):
    mock_store_sub = mocker.patch("prisma.models.StoreSubmission.prisma")
    mock_store_sub.return_value.find_many = AsyncMock(return_value=[])
    mock_store_sub.return_value.count = AsyncMock(return_value=0)
    mocker.patch(
        "backend.api.features.store.db.query_raw_with_schema",
        AsyncMock(
            return_value=[
                SubmissionStats(
                    total=0, approved=0, pending=0, total_runs=0, average_rating=0
                )
            ]
        ),
    )

    await db.get_store_submissions(
        user_id="user-id", page=1, page_size=20, search_query="my_agent%"
    )

    where = mock_store_sub.return_value.find_many.call_args.kwargs["where"]
    assert where["OR"][0] == {
        "name": {"contains": r"my\_agent\%", "mode": "insensitive"}
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_admin_listings_match_owner_emails_in_the_listings_query(mocker):
    """The owner-email match is a join in the listings query itself, so no
    capped lookup of matching users can drop owners from the page or the
    total, and the term is escaped there too."""
    users = mocker.patch("prisma.models.User.prisma")
    listings = mocker.patch("prisma.models.StoreListing.prisma")
    listings.return_value.find_many = AsyncMock(return_value=[])
    listings.return_value.count = AsyncMock(return_value=0)

    await db.get_admin_listings_with_versions(search_query="first_last")

    users.assert_not_called()
    where = listings.return_value.find_many.call_args.kwargs["where"]
    pattern = {"contains": r"first\_last", "mode": "insensitive"}
    assert where["OR"][0] == {"slug": pattern}
    assert {"OwningUser": {"is": {"email": pattern}}} in where["OR"]
    assert listings.return_value.count.call_args.kwargs["where"] == where
