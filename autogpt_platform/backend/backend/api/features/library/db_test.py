import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import prisma.actions
import prisma.enums
import prisma.errors
import prisma.fields
import prisma.models
import prisma.types
import pytest

from backend.api.features.experts import experts_db
from backend.api.features.store.store_listing_versions import (
    installable_store_version_where,
)
from backend.data.db import connect
from backend.data.includes import library_agent_include
from backend.data.user import get_or_create_user
from backend.util.exceptions import (
    MissingConfigError,
    NotAuthorizedError,
    NotFoundError,
)
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer, join_test_org

from . import db
from . import model as library_model
from ._add_to_library import restore_existing_library_agent
from .exceptions import LibraryAgentInAnotherOrganizationError


@pytest.fixture(autouse=True)
def allow_security_barriers(mocker):
    @asynccontextmanager
    async def allow(*_args, **_kwargs):
        yield True

    mocker.patch.object(db, "live_resource_access_barrier", allow)
    mocker.patch.object(db, "checked_writes", allow)
    mocker.patch.object(db, "refuse_without_access", AsyncMock())
    mocker.patch.object(db, "agent_graph_attachment_barrier", allow)
    mocker.patch.object(db, "agent_graph_view_barrier", allow)
    # Where a row written without an org goes: the user's personal org and
    # its default team, read here without a database.
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        new=AsyncMock(return_value=("org-personal", "team-default")),
    )


@pytest.fixture(autouse=True)
def _under_the_preset_cap(mocker):
    # The cap's query is proven against a real database in preset_count_test.py.
    mocker.patch.object(db, "check_preset_count", new=AsyncMock())


@pytest.fixture(autouse=True)
def _a_persons_workflows(mocker):
    # These tests are about a person's library entries. A team's or
    # organization's entry is proven against a real database in
    # shared_entries_db_test.py.
    mocker.patch.object(
        db.shared_entries, "shared_owner_here", new=AsyncMock(return_value=None)
    )


@pytest.mark.parametrize("expert_id", [None, "expert-1"])
@pytest.mark.asyncio
async def test_list_presets_filters_exact_expert_scope(mocker, expert_id):
    client = MagicMock(
        find_many=AsyncMock(return_value=[]),
        count=AsyncMock(return_value=0),
    )
    mocker.patch("prisma.models.AgentPreset.prisma", return_value=client)

    await db.list_presets(
        user_id="user-1",
        page=2,
        page_size=25,
        expert_id=expert_id,
        filter_by_expert=True,
    )

    expected_where = {
        "userId": "user-1",
        "isDeleted": False,
        "expertId": expert_id,
    }
    client.find_many.assert_awaited_once_with(
        where=expected_where,
        skip=25,
        take=25,
        include=db.AGENT_PRESET_INCLUDE,
    )
    client.count.assert_awaited_once_with(where=expected_where)


@pytest.mark.asyncio
async def test_get_library_agent_id_by_graph_id_uses_exact_scope(mocker):
    row = MagicMock(id="library-team-b")
    client = MagicMock(find_many=AsyncMock(return_value=[row]))
    mocker.patch("prisma.models.LibraryAgent.prisma", return_value=client)

    result = await db.get_library_agent_id_by_graph_id(
        "user-1", "graph-1", "org-1", "team-b"
    )

    assert result == "library-team-b"
    client.find_many.assert_awaited_once_with(
        where={
            "agentGraphId": "graph-1",
            "OR": [{"userId": "user-1"}, {"userId": None}],
            "organizationId": "org-1",
            "teamId": "team-b",
            "isDeleted": False,
        },
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )


@pytest.mark.asyncio
async def test_library_agent_refs_keep_same_graph_in_each_scope(mocker):
    client = MagicMock(
        find_many=AsyncMock(
            return_value=[
                SimpleNamespace(
                    id="library-a",
                    userId="user-1",
                    isArchived=False,
                    agentGraphId="graph-1",
                    agentGraphVersion=1,
                    name="Team A",
                    imageUrl=None,
                    isDeleted=False,
                    organizationId="org-1",
                    teamId="team-a",
                ),
                SimpleNamespace(
                    id="library-b",
                    userId="user-1",
                    isArchived=False,
                    agentGraphId="graph-1",
                    agentGraphVersion=1,
                    name="Team B",
                    imageUrl=None,
                    isDeleted=False,
                    organizationId="org-1",
                    teamId="team-b",
                ),
            ]
        )
    )
    mocker.patch("prisma.models.LibraryAgent.prisma", return_value=client)

    refs = await db.get_library_agent_refs_by_graph_ids("user-1", ["graph-1"])

    assert {(ref.id, ref.organization_id, ref.team_id) for ref in refs} == {
        ("library-a", "org-1", "team-a"),
        ("library-b", "org-1", "team-b"),
    }


@pytest.mark.asyncio
async def test_get_library_agents(mocker):
    # Mock data
    mock_user_created = [
        prisma.models.AgentGraph(
            id="agent1",
            version=1,
            name="Test Agent 1",
            description="Test Description 1",
            userId="test-user",
            ownerType="USER",
            isActive=True,
            createdAt=datetime.now(),
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            organizationId="org-1",
        )
    ]

    mock_library_agents = [
        prisma.models.LibraryAgent(
            id="ua1",
            scopeKey="__scope__",
            userId="test-user",
            ownerType="USER",
            agentGraphId="agent2",
            settings="{}",  # type: ignore
            agentGraphVersion=1,
            isCreatedByUser=False,
            isDeleted=False,
            isArchived=False,
            isHidden=False,
            createdAt=datetime.now(),
            updatedAt=datetime.now(),
            isFavorite=False,
            useGraphIsActiveVersion=True,
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            AgentGraph=prisma.models.AgentGraph(
                id="agent2",
                version=1,
                name="Test Agent 2",
                description="Test Description 2",
                userId="other-user",
                ownerType="USER",
                isActive=True,
                createdAt=datetime.now(),
                visibility=prisma.enums.ResourceVisibility.PRIVATE,
                organizationId="org-1",
            ),
            organizationId="org-1",
        )
    ]

    # Mock prisma calls
    mock_agent_graph = mocker.patch("prisma.models.AgentGraph.prisma")
    mock_agent_graph.return_value.find_many = mocker.AsyncMock(
        return_value=mock_user_created
    )

    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mocker.AsyncMock(
        return_value=mock_library_agents
    )
    mock_library_agent.return_value.count = mocker.AsyncMock(return_value=1)

    # Function-scoped-loop tests must never run real prisma queries: a pooled
    # connection created here would outlive this test's event loop and break
    # later session-loop tests with "Event loop is closed".
    mock_slv = mocker.patch("prisma.models.StoreListingVersion.prisma")
    mock_slv.return_value.find_many = mocker.AsyncMock(return_value=[])

    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={}),
    )

    # Call function
    result = await db.list_library_agents("test-user")

    # Verify results
    assert len(result.agents) == 1
    assert result.agents[0].id == "ua1"
    assert result.agents[0].name == "Test Agent 2"
    assert result.agents[0].description == "Test Description 2"
    assert result.agents[0].graph_id == "agent2"
    assert result.agents[0].graph_version == 1
    assert result.agents[0].can_access_graph is False
    assert result.agents[0].is_latest_version is True
    assert result.pagination.total_items == 1
    assert result.pagination.total_pages == 1
    assert result.pagination.current_page == 1
    assert result.pagination.page_size == 50


@pytest.mark.asyncio
async def test_resolve_unique_library_agent_scope_returns_exact_consumer_scope(mocker):
    client = MagicMock(
        find_many=AsyncMock(
            return_value=[
                MagicMock(organizationId="org-1", teamId="team-a"),
                MagicMock(organizationId="org-1", teamId="team-a"),
            ]
        )
    )
    mocker.patch.object(prisma.models.LibraryAgent, "prisma", return_value=client)

    assert await db.resolve_unique_library_agent_scope("user-1", "graph-1", 3) == (
        "org-1",
        "team-a",
    )
    client.find_many.assert_awaited_once_with(
        where={
            "userId": "user-1",
            "agentGraphId": "graph-1",
            "agentGraphVersion": 3,
            "isDeleted": False,
            "isArchived": False,
        }
    )


@pytest.mark.asyncio
async def test_resolve_unique_library_agent_scope_rejects_ambiguous_teams(mocker):
    client = MagicMock(
        find_many=AsyncMock(
            return_value=[
                MagicMock(organizationId="org-1", teamId="team-a"),
                MagicMock(organizationId="org-1", teamId="team-b"),
            ]
        )
    )
    mocker.patch.object(prisma.models.LibraryAgent, "prisma", return_value=client)

    assert await db.resolve_unique_library_agent_scope("user-1", "graph-1", 3) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "is_hidden_arg, expected_in_where",
    [
        (False, False),  # only non-hidden
        (True, True),  # only hidden
        (None, "absent"),  # all (no filter applied)
    ],
)
async def test_list_library_agents_is_hidden_filter(
    mocker, is_hidden_arg, expected_in_where
):
    """Verify the is_hidden tri-state correctly maps to the where clause:
    True/False set isHidden to that value, None omits the key entirely."""
    mock_agent_graph = mocker.patch("prisma.models.AgentGraph.prisma")
    mock_agent_graph.return_value.find_many = mocker.AsyncMock(return_value=[])

    mock_find_many = mocker.AsyncMock(return_value=[])
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mock_find_many
    mock_library_agent.return_value.count = mocker.AsyncMock(return_value=0)

    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={}),
    )

    await db.list_library_agents("test-user", is_hidden=is_hidden_arg)

    where = mock_find_many.call_args.kwargs["where"]
    if expected_in_where == "absent":
        assert "isHidden" not in where
    else:
        assert where["isHidden"] is expected_in_where


@pytest.mark.asyncio
async def test_list_library_agents_search_matches_snapshot_and_graph(mocker):
    """Search must match the snapshotted LibraryAgent name/description (shown on
    the card for downloaded agents) as well as the underlying graph's values."""
    mock_agent_graph = mocker.patch("prisma.models.AgentGraph.prisma")
    mock_agent_graph.return_value.find_many = mocker.AsyncMock(return_value=[])

    mock_find_many = mocker.AsyncMock(return_value=[])
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mock_find_many
    mock_library_agent.return_value.count = mocker.AsyncMock(return_value=0)

    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={}),
    )

    await db.list_library_agents("test-user", search_term="Published Title")

    where = mock_find_many.call_args.kwargs["where"]
    assert {"name": {"contains": "Published Title", "mode": "insensitive"}} in where[
        "OR"
    ]
    assert {
        "description": {"contains": "Published Title", "mode": "insensitive"}
    } in where["OR"]
    assert {
        "AgentGraph": {
            "is": {"name": {"contains": "Published Title", "mode": "insensitive"}}
        }
    } in where["OR"]
    assert {
        "AgentGraph": {
            "is": {
                "description": {"contains": "Published Title", "mode": "insensitive"}
            }
        }
    } in where["OR"]


@pytest.mark.asyncio
async def test_list_library_agents_exposes_matching_store_version_id(mocker):
    """The list response carries the approved StoreListingVersion id matching
    the agent's exact graph_id + graph_version, so install flows stay
    version-stable instead of resolving the listing's current active version."""
    mock_library_agents = [
        prisma.models.LibraryAgent(
            id="ua1",
            scopeKey="__scope__",
            userId="test-user",
            ownerType="USER",
            agentGraphId="agent2",
            settings=cast(prisma.fields.Json, "{}"),
            agentGraphVersion=3,
            isCreatedByUser=False,
            isDeleted=False,
            isArchived=False,
            isHidden=False,
            createdAt=datetime.now(),
            updatedAt=datetime.now(),
            isFavorite=False,
            useGraphIsActiveVersion=True,
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            organizationId="org-1",
            AgentGraph=prisma.models.AgentGraph(
                id="agent2",
                version=3,
                name="Test Agent 2",
                description="Test Description 2",
                userId="other-user",
                ownerType="USER",
                isActive=True,
                createdAt=datetime.now(),
                visibility=prisma.enums.ResourceVisibility.PRIVATE,
                organizationId="org-1",
            ),
        )
    ]

    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mocker.AsyncMock(
        return_value=mock_library_agents
    )
    mock_library_agent.return_value.count = mocker.AsyncMock(return_value=1)

    matching_version = MagicMock(
        id="slv-exact", agentGraphId="agent2", agentGraphVersion=3
    )
    older_matching_version = MagicMock(
        id="slv-older", agentGraphId="agent2", agentGraphVersion=3
    )
    wrong_version = MagicMock(
        id="slv-other-version", agentGraphId="agent2", agentGraphVersion=4
    )
    mock_slv = mocker.patch("prisma.models.StoreListingVersion.prisma")
    mock_slv_find_many = mocker.AsyncMock(
        return_value=[wrong_version, matching_version, older_matching_version]
    )
    mock_slv.return_value.find_many = mock_slv_find_many

    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={}),
    )

    result = await db.list_library_agents("test-user")

    assert result.agents[0].store_listing_version_id == "slv-exact"
    where = mock_slv_find_many.call_args.kwargs["where"]
    assert where["OR"] == [{"agentGraphId": "agent2", "agentGraphVersion": 3}]
    assert where["submissionStatus"] == prisma.enums.SubmissionStatus.APPROVED
    assert where["isDeleted"] is False
    assert where["isAvailable"] is True
    assert where["StoreListing"] == {"is": {"isDeleted": False}}
    assert mock_slv_find_many.call_args.kwargs["distinct"] == [
        "agentGraphId",
        "agentGraphVersion",
    ]
    assert mock_slv_find_many.call_args.kwargs["order"] == [
        {"agentGraphId": "asc"},
        {"agentGraphVersion": "asc"},
        {"createdAt": "desc"},
        {"id": "desc"},
    ]


@pytest.mark.asyncio
async def test_list_library_agents_store_version_lookup_fails_soft(mocker):
    """A failing StoreListingVersion lookup must not break the library list;
    agents just come back without a store_listing_version_id."""
    mock_library_agents = [
        prisma.models.LibraryAgent(
            id="ua1",
            scopeKey="__scope__",
            userId="test-user",
            ownerType="USER",
            agentGraphId="agent2",
            settings=cast(prisma.fields.Json, "{}"),
            agentGraphVersion=1,
            isCreatedByUser=False,
            isDeleted=False,
            isArchived=False,
            isHidden=False,
            createdAt=datetime.now(),
            updatedAt=datetime.now(),
            isFavorite=False,
            useGraphIsActiveVersion=True,
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            organizationId="org-1",
            AgentGraph=prisma.models.AgentGraph(
                id="agent2",
                version=1,
                name="Test Agent 2",
                description="Test Description 2",
                userId="other-user",
                ownerType="USER",
                isActive=True,
                createdAt=datetime.now(),
                visibility=prisma.enums.ResourceVisibility.PRIVATE,
                organizationId="org-1",
            ),
        )
    ]

    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mocker.AsyncMock(
        return_value=mock_library_agents
    )
    mock_library_agent.return_value.count = mocker.AsyncMock(return_value=1)

    mock_slv = mocker.patch("prisma.models.StoreListingVersion.prisma")
    mock_slv.return_value.find_many = mocker.AsyncMock(
        side_effect=RuntimeError("db down")
    )

    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={}),
    )

    result = await db.list_library_agents("test-user")

    assert len(result.agents) == 1
    assert result.agents[0].store_listing_version_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs, expected_and",
    [
        ({}, None),
        # An explicitly empty allow-list still restricts (to nothing), unlike
        # an omitted one.
        (
            {"library_agent_ids": []},
            [{"OR": [{"id": {"in": []}}, {"agentGraphId": {"in": []}}]}],
        ),
        (
            {"graph_ids": []},
            [{"OR": [{"id": {"in": []}}, {"agentGraphId": {"in": []}}]}],
        ),
        (
            {"library_agent_ids": [], "graph_ids": []},
            [{"OR": [{"id": {"in": []}}, {"agentGraphId": {"in": []}}]}],
        ),
        (
            {"library_agent_ids": ["lib-1"], "graph_ids": ["graph-2"]},
            [
                {
                    "OR": [
                        {"id": {"in": ["lib-1"]}},
                        {"agentGraphId": {"in": ["graph-2"]}},
                    ]
                }
            ],
        ),
        (
            {"graph_ids": ["graph-2"], "organization_id": "org-1"},
            [
                {
                    "OR": [
                        {"organizationId": "org-1", "teamId": None},
                        {"organizationId": "org-1", "teamId": {"in": ["team-1"]}},
                    ]
                },
                {"OR": [{"id": {"in": []}}, {"agentGraphId": {"in": ["graph-2"]}}]},
            ],
        ),
        # Exactly the organization's home, on top of what the person can see.
        (
            {"exact_place": True, "organization_id": "org-1"},
            [
                {
                    "OR": [
                        {"organizationId": "org-1", "teamId": None},
                        {"organizationId": "org-1", "teamId": {"in": ["team-1"]}},
                    ]
                },
                {"organizationId": "org-1", "teamId": None},
            ],
        ),
    ],
)
async def test_list_library_agents_id_allow_list_is_in_the_query(
    mocker, kwargs, expected_and
):
    """An id allow-list must reach the query, so page_size limits the allowed
    agents rather than the whole library (#14572)."""
    mock_agent_graph = mocker.patch("prisma.models.AgentGraph.prisma")
    mock_agent_graph.return_value.find_many = mocker.AsyncMock(return_value=[])

    mock_find_many = mocker.AsyncMock(return_value=[])
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mock_find_many
    mock_library_agent.return_value.count = mocker.AsyncMock(return_value=0)

    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={}),
    )

    mocker.patch.object(
        db,
        "get_user_team_memberships",
        new=mocker.AsyncMock(return_value=[MagicMock(teamId="team-1")]),
    )

    await db.list_library_agents("test-user", **kwargs)

    assert mock_find_many.call_args.kwargs["where"].get("AND") == expected_and


@pytest.mark.asyncio(loop_scope="session")
async def test_add_agent_to_library(mocker):
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        AsyncMock(return_value=("org-fallback", "team-fallback")),
    )
    # Mock data
    mock_store_listing_data = prisma.models.StoreListingVersion(
        id="version123",
        version=1,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        agentGraphId="agent1",
        agentGraphVersion=1,
        name="Test Agent",
        subHeading="Test Agent Subheading",
        imageUrls=["https://example.com/image.jpg"],
        description="Test Description",
        categories=["test"],
        isFeatured=False,
        isDeleted=False,
        isAvailable=True,
        storeListingId="listing123",
        submissionStatus=prisma.enums.SubmissionStatus.APPROVED,
        AgentGraph=prisma.models.AgentGraph(
            id="agent1",
            version=1,
            name="Test Agent",
            description="Test Description",
            userId="creator",
            ownerType="USER",
            isActive=True,
            createdAt=datetime.now(),
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            organizationId="org-1",
        ),
        organizationId="org-1",
    )

    mock_library_agent_data = prisma.models.LibraryAgent(
        id="ua1",
        scopeKey="__scope__",
        userId="test-user",
        ownerType="USER",
        agentGraphId=mock_store_listing_data.agentGraphId,
        settings="{}",  # type: ignore
        agentGraphVersion=1,
        isCreatedByUser=False,
        isDeleted=False,
        isArchived=False,
        isHidden=False,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        isFavorite=False,
        useGraphIsActiveVersion=True,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        AgentGraph=mock_store_listing_data.AgentGraph,
        organizationId="org-1",
    )

    # Mock prisma calls
    mock_store_listing_version = mocker.patch(
        "prisma.models.StoreListingVersion.prisma"
    )
    mock_store_listing_version.return_value.find_first = mocker.AsyncMock(
        return_value=mock_store_listing_data
    )

    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_unique = mocker.AsyncMock(return_value=None)
    mock_library_agent.return_value.create = mocker.AsyncMock(
        return_value=mock_library_agent_data
    )

    # Mock _fetch_schedule_info used by add_graph_to_library
    mocker.patch(
        "backend.api.features.library._add_to_library._fetch_schedule_info",
        new=mocker.AsyncMock(return_value={}),
    )

    # Mock graph_db.get_graph, called by resolve_graph_model_for_library
    mock_graph_db = mocker.patch(
        "backend.api.features.library._add_to_library.graph_db"
    )
    mock_graph_model = mocker.Mock()
    mock_graph_model.id = "agent1"
    mock_graph_model.version = 1
    mock_graph_model.nodes = []
    mock_graph_db.get_graph = mocker.AsyncMock(return_value=mock_graph_model)

    # Mock the model conversion
    mock_from_db = mocker.patch(
        "backend.api.features.library.model.LibraryAgent.from_db"
    )
    mock_from_db.return_value = mocker.Mock()
    mocker.patch(
        "backend.api.features.library._add_to_library._fetch_schedule_info",
        AsyncMock(return_value=MagicMock()),
    )

    # Call function
    await db.add_store_agent_to_library("version123", "test-user")

    # Verify mocks called correctly
    resolve_call = mock_store_listing_version.return_value.find_first.call_args
    assert resolve_call.kwargs["where"] == {
        "id": "version123",
        "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
        "isDeleted": False,
        "isAvailable": True,
        "StoreListing": {"is": {"isDeleted": False}},
    }
    assert resolve_call.kwargs["include"] == {"AgentGraph": True}
    # Check that create was called with the expected data including settings
    create_call_args = mock_library_agent.return_value.create.call_args
    assert create_call_args is not None

    # Verify the create data structure
    create_data = create_call_args.kwargs["data"]
    expected_create = {
        "User": {"connect": {"id": "test-user"}},
        "AgentGraph": {"connect": {"graphVersionId": {"id": "agent1", "version": 1}}},
        "isCreatedByUser": False,
        "useGraphIsActiveVersion": False,
    }
    for key, value in expected_create.items():
        assert create_data[key] == value

    # Check that settings field is present and is a SafeJson object
    assert "settings" in create_data
    assert hasattr(create_data["settings"], "__class__")  # Should be a SafeJson object

    # Check include parameter
    assert create_call_args.kwargs["include"] == library_agent_include(
        "test-user", include_nodes=False, include_executions=False
    )


@pytest.mark.asyncio
async def test_add_agent_to_library_reuses_existing_without_loading_graph(mocker):
    agent_graph = MagicMock(id="agent1", version=1)
    store_version = MagicMock(
        id="version123",
        agentGraphId="agent1",
        agentGraphVersion=1,
        AgentGraph=agent_graph,
        description="Marketplace description",
        imageUrls=["https://example.com/agent.png"],
    )
    store_version.name = "Marketplace agent"
    # Found in the personal org and default team the add targets.
    existing = MagicMock(id="library-agent", organizationId="org-personal")
    restored = MagicMock(id="library-agent")
    converted = MagicMock(id="library-agent")

    store_client = mocker.patch("prisma.models.StoreListingVersion.prisma")
    store_client.return_value.find_first = mocker.AsyncMock(return_value=store_version)
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_unique = mocker.AsyncMock(return_value=existing)
    library_client.return_value.update = mocker.AsyncMock(return_value=restored)
    library_client.return_value.create = mocker.AsyncMock()
    get_graph = mocker.patch(
        "backend.api.features.library._add_to_library.graph_db.get_graph",
        new=mocker.AsyncMock(),
    )
    mocker.patch(
        "backend.api.features.library._add_to_library._fetch_schedule_info",
        new=mocker.AsyncMock(return_value={}),
    )
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        new=mocker.AsyncMock(return_value=("org-personal", "team-default")),
    )
    from_db = mocker.patch(
        "backend.api.features.library.model.LibraryAgent.from_db",
        return_value=converted,
    )

    result = await db.add_store_agent_to_library("version123", "test-user")

    assert result is converted
    get_graph.assert_not_awaited()
    library_client.return_value.create.assert_not_awaited()
    update_call = library_client.return_value.update.call_args
    assert update_call.kwargs["where"] == {
        "userId_agentGraphId_agentGraphVersion_scopeKey": {
            "userId": "test-user",
            "agentGraphId": "agent1",
            "agentGraphVersion": 1,
            "scopeKey": "org-personal:team-default",
        }
    }
    # Restored where it was found, the personal org and its default team.
    assert update_call.kwargs["data"] == {
        "isDeleted": False,
        "isArchived": False,
        "name": "Marketplace agent",
        "description": "Marketplace description",
        "imageUrl": "https://example.com/agent.png",
        "organizationId": "org-personal",
        "teamId": "team-default",
    }
    from_db.assert_called_once_with(
        restored,
        schedule_info={},
    )


@pytest.fixture
def add_to_library_steps(mocker) -> dict[str, MagicMock]:
    """Stub the resolve/restore/create helpers the add path is built from."""
    store_version = MagicMock(id="version123")
    graph = MagicMock(id="agent1", version=1)
    return {
        "resolve": mocker.patch.object(
            db,
            "resolve_store_version_for_library",
            AsyncMock(return_value=store_version),
        ),
        "restore": mocker.patch.object(
            db, "restore_existing_library_agent", AsyncMock(return_value=None)
        ),
        "graph": mocker.patch.object(
            db, "resolve_graph_model_for_library", AsyncMock(return_value=graph)
        ),
        "add": mocker.patch.object(
            db,
            "add_graph_to_library",
            AsyncMock(return_value=MagicMock(id="library-agent")),
        ),
        "track": mocker.patch.object(db, "track_listing_added_to_library"),
    }


@pytest.mark.asyncio
async def test_first_marketplace_add_sends_listing_added_to_library(
    add_to_library_steps,
):
    await db.add_store_agent_to_library("version123", "test-user")

    add_to_library_steps["track"].assert_called_once_with(
        user_id="test-user",
        store_listing_version_id="version123",
        graph_id="agent1",
        library_agent_id="library-agent",
    )


@pytest.mark.asyncio
async def test_re_adding_a_marketplace_agent_sends_nothing(add_to_library_steps):
    add_to_library_steps["restore"].return_value = MagicMock(id="library-agent")

    await db.add_store_agent_to_library("version123", "test-user")

    add_to_library_steps["track"].assert_not_called()


@pytest.mark.asyncio
async def test_system_install_of_a_listing_sends_nothing(add_to_library_steps):
    # An expert's preloads and workflows are installed for the user, not
    # picked by them; `workflow_installed_on_expert` covers those.
    library_agent = await db.add_store_agent_to_library(
        "version123", "test-user", track_listing_added=False
    )

    assert library_agent.id == "library-agent"
    add_to_library_steps["add"].assert_awaited_once()
    add_to_library_steps["track"].assert_not_called()


@pytest.mark.asyncio
async def test_add_store_agent_to_library_forwards_custom_name(add_to_library_steps):
    await db.add_store_agent_to_library(
        "version123", "test-user", custom_name="  Custom Workflow  "
    )

    assert (
        add_to_library_steps["restore"].await_args.kwargs["custom_name"]
        == "Custom Workflow"
    )
    assert (
        add_to_library_steps["add"].await_args.kwargs["custom_name"]
        == "Custom Workflow"
    )


@pytest.mark.asyncio
async def test_restore_existing_library_agent_persists_custom_name(mocker):
    agent_graph = MagicMock(id="agent1", version=1)
    store_version = MagicMock(
        id="version123",
        agentGraphId="agent1",
        agentGraphVersion=1,
        AgentGraph=agent_graph,
        description="Marketplace description",
        imageUrls=["https://example.com/agent.png"],
    )
    store_version.name = "Marketplace agent"
    existing = MagicMock(id="library-agent", organizationId="org-personal")
    restored = MagicMock(id="library-agent")
    converted = MagicMock(id="library-agent")

    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_unique = mocker.AsyncMock(return_value=existing)
    library_client.return_value.update = mocker.AsyncMock(return_value=restored)
    mocker.patch(
        "backend.api.features.library._add_to_library._fetch_schedule_info",
        new=mocker.AsyncMock(return_value={}),
    )
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        new=mocker.AsyncMock(return_value=("org-personal", "team-default")),
    )
    mocker.patch(
        "backend.api.features.library.model.LibraryAgent.from_db",
        return_value=converted,
    )

    result = await restore_existing_library_agent(
        store_version, "test-user", custom_name="  Restored Custom Name  "
    )

    assert result is converted
    update_call = library_client.return_value.update.call_args
    assert update_call.kwargs["data"]["name"] == "Restored Custom Name"


@pytest.mark.asyncio
async def test_transactional_marketplace_add_sends_nothing(add_to_library_steps):
    # The caller's transaction may still roll back; its own event covers it.
    await db.add_store_agent_to_library_in_transaction(
        "version123",
        "test-user",
        tx=MagicMock(),
        organization_id=None,
        team_id=None,
    )

    add_to_library_steps["track"].assert_not_called()


@pytest.mark.asyncio
async def test_restore_existing_library_agent_handles_deleted_update(mocker):
    from backend.api.features.library._add_to_library import (
        restore_existing_library_agent,
    )

    agent_graph = MagicMock(id="agent1", version=1)
    store_version = MagicMock(id="version123", AgentGraph=agent_graph)
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        new=mocker.AsyncMock(return_value=("org-personal", "team-default")),
    )
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    # Found in the personal org and default team the restore looks in.
    library_client.return_value.find_unique = mocker.AsyncMock(
        return_value=MagicMock(id="library-agent", organizationId="org-personal")
    )
    library_client.return_value.update = mocker.AsyncMock(return_value=None)
    fetch_schedule_info = mocker.patch(
        "backend.api.features.library._add_to_library._fetch_schedule_info",
        new=mocker.AsyncMock(),
    )
    from_db = mocker.patch("backend.api.features.library.model.LibraryAgent.from_db")

    result = await restore_existing_library_agent(store_version, "test-user")

    assert result is None
    fetch_schedule_info.assert_not_awaited()
    from_db.assert_not_called()


@pytest.mark.asyncio
async def test_add_agent_to_library_not_found(mocker):
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        AsyncMock(return_value=("org-fallback", "team-fallback")),
    )
    # Mock prisma calls
    mock_store_listing_version = mocker.patch(
        "prisma.models.StoreListingVersion.prisma"
    )
    mock_store_listing_version.return_value.find_first = mocker.AsyncMock(
        return_value=None
    )

    # Call function and verify exception
    with pytest.raises(db.NotFoundError):
        await db.add_store_agent_to_library("version123", "test-user")

    # Verify mock called correctly
    mock_store_listing_version.return_value.find_first.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_library_agent_by_graph_id_excludes_archived(mocker):
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mocker.AsyncMock(return_value=[])

    result = await db.get_library_agent_by_graph_id("test-user", "agent1", 7)

    assert result is None
    mock_library_agent.return_value.find_many.assert_called_once()
    where = mock_library_agent.return_value.find_many.call_args.kwargs["where"]
    assert where == {
        "agentGraphId": "agent1",
        "userId": "test-user",
        "isDeleted": False,
        "isArchived": False,
        "agentGraphVersion": 7,
    }


@pytest.mark.asyncio
async def test_get_library_agent_by_graph_id_can_include_archived(mocker):
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mocker.AsyncMock(return_value=[])

    result = await db.get_library_agent_by_graph_id(
        "test-user",
        "agent1",
        7,
        include_archived=True,
    )

    assert result is None
    mock_library_agent.return_value.find_many.assert_called_once()
    where = mock_library_agent.return_value.find_many.call_args.kwargs["where"]
    assert where == {
        "agentGraphId": "agent1",
        "userId": "test-user",
        "isDeleted": False,
        "agentGraphVersion": 7,
    }


@pytest.mark.asyncio
async def test_get_library_agent_by_graph_id_can_require_exact_org_home_scope(mocker):
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mocker.AsyncMock(return_value=[])
    get_team_ids = mocker.patch.object(
        db, "get_user_team_ids", new=AsyncMock(return_value=["team-a", "team-b"])
    )
    result = await db.get_library_agent_by_graph_id(
        "test-user",
        "agent1",
        7,
        organization_id="org-1",
        team_id_restriction=None,
        exact_scope=True,
    )

    assert result is None
    get_team_ids.assert_not_awaited()
    where = mock_library_agent.return_value.find_many.await_args.kwargs["where"]
    assert where == {
        "agentGraphId": "agent1",
        "organizationId": "org-1",
        "teamId": None,
        "isDeleted": False,
        "isArchived": False,
        "agentGraphVersion": 7,
    }


@pytest.mark.asyncio
async def test_get_library_agent_can_require_exact_org_home_scope(mocker):
    candidate = MagicMock(
        userId="test-user",
        isDeleted=False,
        organizationId="org-1",
        teamId="team-a",
    )
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_unique = AsyncMock(return_value=candidate)

    with pytest.raises(NotFoundError, match="Library agent #agent1 not found"):
        await db.get_library_agent(
            "agent1",
            "test-user",
            organization_id="org-1",
            team_id_restriction=None,
            exact_scope=True,
        )


@pytest.mark.asyncio
async def test_update_agent_version_isolated_to_exact_library_scope(mocker):
    row = MagicMock(id="agent-team-a", organizationId="org-1", teamId="team-a")
    updated_row = MagicMock(id="agent-team-a")
    duplicate = MagicMock(id="agent-team-a-dup", organizationId="org-1")
    client = MagicMock(
        find_first_or_raise=AsyncMock(return_value=row),
        find_many=AsyncMock(return_value=[duplicate]),
        delete_many=AsyncMock(return_value=1),
        update=AsyncMock(return_value=updated_row),
    )

    @asynccontextmanager
    async def fake_transaction():
        yield MagicMock()

    mocker.patch.object(db, "transaction", fake_transaction)
    mocker.patch.object(db.graph_db, "lock_library_entries", AsyncMock())
    mocker.patch("prisma.models.LibraryAgent.prisma", return_value=client)
    mocker.patch(
        "prisma.models.ExpertWorkflow.prisma",
        return_value=MagicMock(
            delete_many=AsyncMock(), find_many=AsyncMock(return_value=[])
        ),
    )
    # The target version is the user's own.
    mocker.patch(
        "prisma.models.AgentGraph.prisma",
        return_value=MagicMock(
            find_unique=AsyncMock(
                return_value=MagicMock(userId="user-1", organizationId="org-1")
            )
        ),
    )
    mocker.patch.object(db.graph_db, "get_sub_graphs", AsyncMock(return_value=[]))
    mocker.patch.object(db, "schedule_library_agent_embedding")
    mocker.patch.object(db, "_fetch_schedule_info", AsyncMock(return_value=[]))
    result = MagicMock()
    mocker.patch.object(library_model.LibraryAgent, "from_db", return_value=result)

    assert (
        await db.update_agent_version_in_library(
            user_id="user-1",
            agent_graph_id="graph-1",
            agent_graph_version=2,
            organization_id="org-1",
            team_id="team-a",
        )
        is result
    )

    scope_key = db.library_scope_key("org-1", "team-a")
    client.find_first_or_raise.assert_awaited_once_with(
        where={
            "userId": "user-1",
            "agentGraphId": "graph-1",
            "scopeKey": scope_key,
        }
    )
    # Only an entry on the target version in the same scope gives way.
    client.find_many.assert_awaited_once_with(
        where={
            "userId": "user-1",
            "agentGraphId": "graph-1",
            "agentGraphVersion": 2,
            "scopeKey": scope_key,
            "id": {"not": "agent-team-a"},
        }
    )
    client.delete_many.assert_awaited_once_with(
        where={"id": {"in": ["agent-team-a-dup"]}}
    )
    update_data = client.update.await_args.kwargs["data"]
    assert set(update_data) == {"AgentGraph"}


@pytest.mark.asyncio
async def test_get_folder_org_home_scope_excludes_team_folders(mocker):
    client = MagicMock(find_first=AsyncMock(return_value=None))
    mocker.patch("prisma.models.LibraryFolder.prisma", return_value=client)

    with pytest.raises(NotFoundError):
        await db.get_folder(
            "folder-1",
            "user-1",
            organization_id="org-1",
            team_id_restriction=None,
        )

    client.find_first.assert_awaited_once_with(
        where={
            "id": "folder-1",
            "userId": "user-1",
            "isDeleted": False,
            "organizationId": "org-1",
            "teamId": None,
        },
        include=db.LIBRARY_FOLDER_INCLUDE,
    )


@pytest.mark.asyncio
async def test_fetch_folders_org_home_scope_excludes_team_folders(mocker):
    client = MagicMock(find_many=AsyncMock(return_value=[]))
    mocker.patch("prisma.models.LibraryFolder.prisma", return_value=client)

    await db._fetch_user_folders(
        "user-1",
        include_relations=False,
        organization_id="org-1",
        team_id_restriction=None,
    )

    client.find_many.assert_awaited_once_with(
        where={
            "userId": "user-1",
            "isDeleted": False,
            "organizationId": "org-1",
            "teamId": None,
        },
        order={"createdAt": "asc"},
        include=None,
    )


@pytest.mark.asyncio
async def test_a_folder_listing_reads_only_where_its_reach_filter_matches(mocker):
    client = MagicMock(find_many=AsyncMock(return_value=[]))
    mocker.patch("prisma.models.LibraryFolder.prisma", return_value=client)
    reach: prisma.types.LibraryFolderWhereInput = {"organizationId": "org-1"}

    await db.list_folders(
        "user-1", parent_id="folder-1", include_relations=False, reach=reach
    )
    await db.get_folder_tree("user-1", reach=reach)

    assert [
        awaited.kwargs["where"] for awaited in client.find_many.await_args_list
    ] == [
        {
            "userId": "user-1",
            "isDeleted": False,
            "parentId": "folder-1",
            "AND": [reach],
        },
        {"userId": "user-1", "isDeleted": False, "AND": [reach]},
    ]


@pytest.mark.asyncio
async def test_create_preset_rejects_expert_outside_enforced_scope(mocker):
    mocker.patch.object(
        db,
        "_resolve_private_expert_tenancy_or_not_found",
        AsyncMock(return_value=("personal-org", "personal-team")),
    )
    get_graph = mocker.patch.object(db.graph_db, "get_graph", AsyncMock())

    with pytest.raises(NotFoundError, match="Expert #expert-1 not found"):
        await db._create_preset_locked(
            "user-1",
            library_model.LibraryAgentPresetCreatable(
                graph_id="graph-1",
                graph_version=1,
                inputs={},
                credentials={},
                name="Preset",
                description="",
            ),
            expert_id="expert-1",
            organization_id="shared-org",
            team_id="shared-team",
            enforce_scope=True,
        )

    get_graph.assert_not_awaited()


@pytest.mark.asyncio
async def test_update_folder_write_keeps_exact_scope_predicate(mocker):
    folder = MagicMock()
    get_folder = mocker.patch.object(db, "get_folder", AsyncMock(return_value=folder))
    client = MagicMock(update_many=AsyncMock(return_value=1))
    mocker.patch("prisma.models.LibraryFolder.prisma", return_value=client)

    result = await db.update_folder(
        "folder-1",
        "user-1",
        name="Renamed",
        organization_id="org-1",
        team_id_restriction=None,
    )

    assert result is folder
    client.update_many.assert_awaited_once_with(
        where={
            "id": "folder-1",
            "userId": "user-1",
            "organizationId": "org-1",
            "teamId": None,
            "isDeleted": False,
        },
        data={"name": "Renamed"},
    )
    assert get_folder.await_count == 2


@pytest.mark.asyncio
async def test_bulk_move_org_home_scope_excludes_team_agents(mocker):
    client = MagicMock(
        find_many=AsyncMock(return_value=[]),
        update_many=AsyncMock(),
    )
    mocker.patch("prisma.models.LibraryAgent.prisma", return_value=client)

    with pytest.raises(NotFoundError, match="not found in your library: agent-team-a"):
        await db.bulk_move_agents_to_folder(
            ["agent-team-a"],
            None,
            "user-1",
            organization_id="org-1",
            team_id_restriction=None,
        )

    # A library entry's ID or its workflow's ID, in the org home only.
    assert client.find_many.await_args.kwargs["where"] == {
        "OR": [
            {"id": {"in": ["agent-team-a"]}},
            {"agentGraphId": {"in": ["agent-team-a"]}},
        ],
        "userId": "user-1",
        "isDeleted": False,
        "organizationId": "org-1",
        "teamId": None,
    }
    client.update_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_library_agent_by_graph_id_resolves_granted_source_row(mocker):
    mocker.patch.object(
        db, "get_user_team_ids", new=AsyncMock(return_value=["viewer-team"])
    )
    granted_agent = MagicMock(
        id="granted-agent",
        AgentGraph=MagicMock(),
        agentGraphId="agent1",
        organizationId="org-1",
        teamId="owner-team",
    )
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_many = AsyncMock(return_value=[])
    library_client.return_value.find_first = AsyncMock(
        side_effect=[granted_agent, granted_agent]
    )
    grant = MagicMock(
        organizationId="org-1",
        followLatest=False,
        agentGraphVersion=7,
    )
    resolve_grants = mocker.patch.object(
        db, "resolve_graph_grants", new=AsyncMock(return_value=[grant])
    )
    granted_graph = MagicMock(
        version=7,
        userId="owner-user",
        organizationId="org-1",
        createdAt=datetime(2026, 1, 1, tzinfo=timezone.utc),
        updatedAt=datetime(2026, 1, 2, tzinfo=timezone.utc),
        description="Shared description",
    )
    granted_graph.name = "Shared graph"
    graph_client = mocker.patch("prisma.models.AgentGraph.prisma")
    graph_client.return_value.find_first = AsyncMock(return_value=granted_graph)
    mocker.patch.object(db.graph_db, "get_sub_graphs", new=AsyncMock(return_value=[]))
    expected = MagicMock()
    sanitized = MagicMock()
    expected.model_copy.return_value = sanitized
    mocker.patch.object(db.library_model.LibraryAgent, "from_db", return_value=expected)
    mocker.patch.object(db, "_fetch_schedule_info", new=AsyncMock(return_value={}))

    result = await db.get_library_agent_by_graph_id(
        "viewer-user",
        "agent1",
        7,
        organization_id="org-1",
        team_id_restriction="viewer-team",
        include_granted=True,
    )

    assert result is sanitized
    resolve_grants.assert_awaited_once_with(
        "viewer-user",
        "agent1",
        capability=db.GrantCapability.VIEW,
        organization_id="org-1",
        team_id_restriction="viewer-team",
    )
    graph_client.return_value.find_first.assert_awaited_once_with(
        where={"id": "agent1", "organizationId": "org-1", "version": 7},
        order={"version": "desc"},
    )
    assert library_client.return_value.find_first.await_args_list[0].kwargs[
        "where"
    ] == {
        "agentGraphId": "agent1",
        "agentGraphVersion": 7,
        "userId": "owner-user",
        "organizationId": "org-1",
        "isDeleted": False,
        "isArchived": False,
    }
    sanitized_fields = expected.model_copy.call_args.kwargs["update"]
    assert sanitized_fields["organization_id"] == "org-1"
    assert sanitized_fields["team_id"] == "viewer-team"
    assert sanitized_fields["name"] == "Shared graph"
    assert sanitized_fields["description"] == "Shared description"
    assert sanitized_fields["folder_id"] is None
    assert sanitized_fields["is_favorite"] is False
    assert sanitized_fields["settings"] == db.GraphSettings()


@pytest.mark.asyncio
async def test_a_teammates_entry_is_left_out_through_a_grant_too(mocker):
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_many = AsyncMock(return_value=[])
    grant = MagicMock(organizationId="org-1", followLatest=False, agentGraphVersion=7)
    mocker.patch.object(db, "resolve_graph_grants", AsyncMock(return_value=[grant]))
    graph_client = mocker.patch("prisma.models.AgentGraph.prisma")
    graph_client.return_value.find_first = AsyncMock(
        return_value=MagicMock(version=7, userId="teammate", organizationId="org-1")
    )

    result = await db.get_library_agent_by_graph_id(
        "viewer-user",
        "agent1",
        7,
        organization_id="org-1",
        team_id_restriction="viewer-team",
        exact_scope=True,
        include_granted=True,
        leave_out_teammates=True,
    )

    assert result is None
    library_client.return_value.find_first.assert_not_called()


@pytest.mark.asyncio
async def test_get_library_agent_by_graph_id_conceals_ungranted_source_row(mocker):
    mocker.patch.object(
        db, "get_user_team_ids", new=AsyncMock(return_value=["viewer-team"])
    )
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_many = AsyncMock(return_value=[])
    resolve_grants = mocker.patch.object(
        db, "resolve_graph_grants", new=AsyncMock(return_value=[])
    )

    result = await db.get_library_agent_by_graph_id(
        "viewer-user",
        "agent1",
        7,
        organization_id="org-1",
        team_id_restriction="viewer-team",
        include_granted=True,
    )

    assert result is None
    resolve_grants.assert_awaited_once()
    library_client.return_value.find_many.assert_awaited_once()
    library_client.return_value.find_first.assert_not_called()


@pytest.mark.asyncio
async def test_update_graph_in_library_allows_archived_library_agent(mocker):
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        AsyncMock(return_value=("org-fallback", "team-fallback")),
    )
    graph = mocker.Mock(id="graph-id")
    existing_version = mocker.Mock(
        version=1, is_active=True, organization_id=None, team_id=None
    )
    graph_model = mocker.Mock(id="graph-id", is_active=False, nodes=[])
    tenancy = {"organization_id": "org-fallback", "team_id": "team-fallback"}
    created_graph = mocker.Mock(id="graph-id", version=2, is_active=False, **tenancy)
    current_library_agent = mocker.Mock()
    updated_library_agent = mocker.Mock(**tenancy)

    mocker.patch(
        "backend.api.features.library.db.graph_db.is_others_graph",
        new=mocker.AsyncMock(return_value=False),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.get_graph_all_versions",
        new=mocker.AsyncMock(return_value=[existing_version]),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.make_graph_model",
        return_value=graph_model,
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.create_graph",
        new=mocker.AsyncMock(return_value=created_graph),
    )
    mock_get_library_agent = mocker.patch(
        "backend.api.features.library.db.get_library_agent_by_graph_id",
        new=mocker.AsyncMock(return_value=current_library_agent),
    )
    mock_update_library_agent = mocker.patch(
        "backend.api.features.library.db.update_agent_version_in_library",
        new=mocker.AsyncMock(return_value=updated_library_agent),
    )
    mock_clear_unowned = mocker.patch(
        "backend.api.features.library.db.clear_unowned_auto_credentials",
        new=mocker.AsyncMock(),
    )

    result_graph, result_library_agent = await db.update_graph_in_library(
        graph,
        "test-user",
    )

    assert result_graph is created_graph
    assert result_library_agent is updated_library_agent
    assert graph_model.version == 2
    graph_model.reassign_ids.assert_called_once_with(
        user_id="test-user", reassign_graph_id=False
    )
    # An inactive version skips activation but still drops files picked with
    # someone else's credentials.
    mock_clear_unowned.assert_awaited_once_with(
        graph_model, "test-user", organization_id=None
    )
    mock_get_library_agent.assert_awaited_once_with(
        "test-user",
        "graph-id",
        include_archived=True,
        organization_id=None,
        team_id_restriction=None,
        exact_scope=True,
        owner_of_version=1,
    )
    # The entry goes with the version, into the personal org a pre-org
    # workflow's new version is saved in.
    mock_update_library_agent.assert_awaited_once_with(
        "test-user",
        "graph-id",
        2,
        organization_id=None,
        team_id=None,
        library_agent_id=current_library_agent.id,
        organization_ids=None,
        version_tenancy=("org-fallback", "team-fallback"),
    )


@pytest.mark.asyncio
async def test_update_graph_requires_exact_target_wrapper_before_create(mocker):
    graph = mocker.Mock(id="graph-id")
    existing_version = mocker.Mock(version=1, is_active=True)
    mocker.patch.object(
        db, "writable_organization_ids", AsyncMock(return_value=frozenset({"org-1"}))
    )
    mocker.patch.object(db.graph_db, "assert_graph_within", AsyncMock())
    mocker.patch(
        "backend.api.features.library.db.graph_db.get_graph_all_versions",
        new=mocker.AsyncMock(return_value=[existing_version]),
    )
    mocker.patch(
        "backend.api.features.library.db.get_library_agent_by_graph_id",
        new=mocker.AsyncMock(return_value=None),
    )
    create_graph = mocker.patch(
        "backend.api.features.library.db.graph_db.create_graph",
        new=mocker.AsyncMock(),
    )

    with pytest.raises(NotFoundError, match="Library agent not found"):
        await db._update_graph_in_library_locked(
            graph,
            "test-user",
            organization_id="org-1",
            team_id="team-target",
        )

    create_graph.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("move", [True, False])
async def test_update_graph_in_library_moves_webhook_presets_only_when_asked(
    mocker, move: bool
):
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        AsyncMock(return_value=("org-fallback", "team-fallback")),
    )
    graph_model = mocker.Mock(id="graph-id", is_active=True, nodes=[])
    mocker.patch(
        "backend.api.features.library.db.graph_db.is_others_graph",
        new=mocker.AsyncMock(return_value=False),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.get_graph_all_versions",
        new=mocker.AsyncMock(
            return_value=[
                mocker.Mock(
                    version=1, is_active=True, organization_id=None, team_id=None
                )
            ]
        ),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.make_graph_model",
        return_value=graph_model,
    )
    mocker.patch(
        "backend.api.features.library.db.before_graph_activate",
        new=mocker.AsyncMock(return_value=graph_model),
    )
    tenancy = {"organization_id": "org-fallback", "team_id": "team-fallback"}
    mocker.patch(
        "backend.api.features.library.db.graph_db.create_graph",
        new=mocker.AsyncMock(
            return_value=mocker.Mock(
                id="graph-id",
                version=2,
                is_active=True,
                webhook_input_node=object(),
                **tenancy,
            )
        ),
    )
    mocker.patch(
        "backend.api.features.library.db.get_library_agent_by_graph_id",
        new=mocker.AsyncMock(return_value=mocker.Mock()),
    )
    mocker.patch(
        "backend.api.features.library.db.update_agent_version_in_library",
        new=mocker.AsyncMock(return_value=mocker.Mock(**tenancy)),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.set_graph_active_version",
        new=mocker.AsyncMock(),
    )
    mocker.patch(
        "backend.api.features.library.db.on_graph_deactivate", new=mocker.AsyncMock()
    )
    migrate = mocker.patch(
        "backend.api.features.library.db.migrate_webhook_presets_to_new_version",
        new=mocker.AsyncMock(),
    )

    await db.update_graph_in_library(
        mocker.Mock(id="graph-id"), "test-user", move_webhook_presets=move
    )

    assert migrate.await_count == (1 if move else 0)


@pytest.mark.asyncio
async def test_a_save_whose_replaced_version_fails_to_deactivate_still_returns(
    mocker, caplog: pytest.LogCaptureFixture
):
    """Called in process, as a request's handler calls it, outside any checked
    write: the replaced version's deregistration runs once the save is made,
    and its failure is logged rather than failing the save."""
    graph_model = mocker.Mock(id="graph-id", is_active=True, nodes=[])
    # A graph from before organizations: its new version joins no workspace,
    # so its library entry stays where it is.
    created = mocker.Mock(
        id="graph-id",
        version=2,
        is_active=True,
        webhook_input_node=None,
        organization_id=None,
        team_id=None,
    )
    mocker.patch(
        "backend.api.features.library.db._tenancy_of_graph",
        new=mocker.AsyncMock(return_value=(None, None)),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.is_others_graph",
        new=mocker.AsyncMock(return_value=False),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.get_graph_all_versions",
        new=mocker.AsyncMock(return_value=[mocker.Mock(version=1, is_active=True)]),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.make_graph_model",
        return_value=graph_model,
    )
    mocker.patch(
        "backend.api.features.library.db.before_graph_activate",
        new=mocker.AsyncMock(return_value=graph_model),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.create_graph",
        new=mocker.AsyncMock(return_value=created),
    )
    mocker.patch(
        "backend.api.features.library.db.get_library_agent_by_graph_id",
        new=mocker.AsyncMock(return_value=mocker.Mock()),
    )
    mocker.patch(
        "backend.api.features.library.db.update_agent_version_in_library",
        new=mocker.AsyncMock(),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.set_graph_active_version",
        new=mocker.AsyncMock(),
    )
    mocker.patch(
        "backend.api.features.library.db.on_graph_deactivate",
        new=mocker.AsyncMock(side_effect=RuntimeError("the provider is down")),
    )

    saved, _ = await db.update_graph_in_library(mocker.Mock(id="graph-id"), "test-user")

    assert saved is created
    assert "after a newer one was saved" in caplog.text


@pytest.mark.asyncio
async def test_create_graph_in_library_tags_the_graph_and_entry_with_the_tenant(
    mocker,
):
    """An External API call creates the agent in its credential's organization."""
    graph_model = mocker.Mock(is_active=False)
    created_graph = mocker.Mock(id="graph-id", version=1)
    library_agent = mocker.Mock()
    mocker.patch(
        "backend.api.features.library.db.graph_db.is_others_graph",
        new=mocker.AsyncMock(return_value=False),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.make_graph_model",
        return_value=graph_model,
    )
    mocker.patch(
        "backend.api.features.library.db.clear_unowned_auto_credentials",
        new=mocker.AsyncMock(),
    )
    create_graph = mocker.patch(
        "backend.api.features.library.db.graph_db.create_graph",
        new=mocker.AsyncMock(return_value=created_graph),
    )
    create_entry = mocker.patch(
        "backend.api.features.library.db.create_library_agent",
        new=mocker.AsyncMock(return_value=[library_agent]),
    )

    await db.create_graph_in_library(
        mocker.Mock(), "test-user", organization_id="org-1", team_id="team-1"
    )

    create_graph.assert_awaited_once_with(
        graph_model,
        "test-user",
        organization_id="org-1",
        team_id="team-1",
        save_key=None,
    )
    assert create_entry.await_args.kwargs["organization_id"] == "org-1"
    assert create_entry.await_args.kwargs["team_id"] == "team-1"


@pytest.mark.asyncio
async def test_create_library_agent_uses_upsert():
    """create_library_agent should use upsert (not create) to handle duplicates."""
    mock_graph = MagicMock()
    mock_graph.id = "graph-1"
    mock_graph.version = 1
    mock_graph.user_id = "user-1"
    mock_graph.nodes = []
    mock_graph.sub_graphs = []
    # A workflow with no workspace yet: the add goes to the personal org.
    mock_graph.organization_id = None
    mock_graph.team_id = None

    mock_upserted = MagicMock(name="UpsertedLibraryAgent")

    @asynccontextmanager
    async def fake_tx():
        yield None

    with (
        patch("backend.api.features.library.db.transaction", fake_tx),
        patch("prisma.models.LibraryAgent.prisma") as mock_prisma,
        patch("prisma.models.AgentGraph.prisma") as mock_graph_prisma,
        patch(
            "backend.api.features.library.db.add_generated_agent_image",
            new=AsyncMock(),
        ),
        patch(
            "backend.api.features.library.model.LibraryAgent.from_db",
            return_value=MagicMock(),
        ),
        patch(
            "backend.data.tenancy.personal_org_tenancy",
            new=AsyncMock(return_value=("org-personal", "team-default")),
        ),
    ):
        mock_graph_prisma.return_value.find_first = AsyncMock(return_value=MagicMock())
        mock_prisma.return_value.upsert = AsyncMock(return_value=mock_upserted)

        result = await db.create_library_agent(mock_graph, "user-1")

    assert len(result) == 1
    upsert_call = mock_prisma.return_value.upsert.call_args
    assert upsert_call is not None
    # Verify the upsert where clause uses the composite unique key
    where = upsert_call.kwargs["where"]
    assert "userId_agentGraphId_agentGraphVersion_scopeKey" in where
    # Verify the upsert data has both create and update branches
    data = upsert_call.kwargs["data"]
    assert "create" in data
    assert "update" in data
    # Verify update branch restores soft-deleted/archived agents
    assert data["update"]["isDeleted"] is False
    assert data["update"]["isArchived"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("is_hidden", [True, False])
async def test_create_library_agent_preserves_is_hidden_in_upsert(is_hidden):
    """When create_library_agent is called with is_hidden, both branches
    of the upsert must persist that value — re-adding a soft-deleted
    trigger agent should keep it hidden, and creating a fresh hidden
    agent should land hidden in the DB."""
    mock_graph = MagicMock()
    mock_graph.id = "graph-1"
    mock_graph.version = 1
    mock_graph.user_id = "user-1"
    mock_graph.nodes = []
    mock_graph.sub_graphs = []
    # A workflow with no workspace yet: the add goes to the personal org.
    mock_graph.organization_id = None
    mock_graph.team_id = None

    @asynccontextmanager
    async def fake_tx():
        yield None

    with (
        patch("backend.api.features.library.db.transaction", fake_tx),
        patch("prisma.models.LibraryAgent.prisma") as mock_prisma,
        patch("prisma.models.AgentGraph.prisma") as mock_graph_prisma,
        patch(
            "backend.api.features.library.db.add_generated_agent_image",
            new=AsyncMock(),
        ),
        patch(
            "backend.api.features.library.model.LibraryAgent.from_db",
            return_value=MagicMock(),
        ),
        patch(
            "backend.data.tenancy.personal_org_tenancy",
            new=AsyncMock(return_value=("org-personal", "team-default")),
        ),
    ):
        mock_graph_prisma.return_value.find_first = AsyncMock(return_value=MagicMock())
        mock_prisma.return_value.upsert = AsyncMock(return_value=MagicMock())
        await db.create_library_agent(mock_graph, "user-1", is_hidden=is_hidden)

    data = mock_prisma.return_value.upsert.call_args.kwargs["data"]
    assert data["create"]["isHidden"] is is_hidden
    assert data["update"]["isHidden"] is is_hidden


@pytest.mark.asyncio
async def test_list_favorite_library_agents(mocker):
    mock_library_agents = [
        prisma.models.LibraryAgent(
            id="fav1",
            scopeKey="__scope__",
            userId="test-user",
            ownerType="USER",
            agentGraphId="agent-fav",
            settings="{}",  # type: ignore
            agentGraphVersion=1,
            isCreatedByUser=False,
            isDeleted=False,
            isArchived=False,
            isHidden=False,
            createdAt=datetime.now(),
            updatedAt=datetime.now(),
            isFavorite=True,
            useGraphIsActiveVersion=True,
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            AgentGraph=prisma.models.AgentGraph(
                id="agent-fav",
                version=1,
                name="Favorite Agent",
                description="My Favorite",
                userId="other-user",
                ownerType="USER",
                isActive=True,
                createdAt=datetime.now(),
                visibility=prisma.enums.ResourceVisibility.PRIVATE,
                organizationId="org-1",
            ),
            organizationId="org-1",
        )
    ]

    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mocker.AsyncMock(
        return_value=mock_library_agents
    )
    mock_library_agent.return_value.count = mocker.AsyncMock(return_value=1)

    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={"agent-fav": 7}),
    )

    result = await db.list_favorite_library_agents("test-user")

    assert len(result.agents) == 1
    assert result.agents[0].id == "fav1"
    assert result.agents[0].name == "Favorite Agent"
    assert result.agents[0].graph_id == "agent-fav"
    assert result.pagination.total_items == 1
    assert result.pagination.total_pages == 1
    assert result.pagination.current_page == 1
    assert result.pagination.page_size == 50

    where = mock_library_agent.return_value.find_many.call_args.kwargs["where"]
    assert where["userId"] == "test-user"
    assert where["isFavorite"] is True
    assert "OR" not in where
    assert "isHidden" not in where
    assert "AND" not in where


@pytest.mark.asyncio
async def test_list_favorite_library_agents_searches_on_the_server(mocker):
    """A search reaches the query, so favorites that are not paged in yet
    still match, the same way the main library list searches."""
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mocker.AsyncMock(return_value=[])
    mock_library_agent.return_value.count = mocker.AsyncMock(return_value=12)
    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={}),
    )
    mocker.patch(
        "backend.api.features.library.db._fetch_schedule_info",
        new=mocker.AsyncMock(return_value={}),
    )

    result = await db.list_favorite_library_agents(
        "test-user", search_term="report", page=2, page_size=10
    )

    find_many = mock_library_agent.return_value.find_many.call_args.kwargs
    where = find_many["where"]
    assert where["userId"] == "test-user"
    assert where["isFavorite"] is True
    assert {"name": {"contains": "report", "mode": "insensitive"}} in where["OR"]
    assert {
        "AgentGraph": {"is": {"name": {"contains": "report", "mode": "insensitive"}}}
    } in where["OR"]
    assert find_many["skip"] == 10
    assert find_many["take"] == 10
    assert find_many["order"] == {"updatedAt": "desc"}
    assert result.pagination.total_items == 12
    assert result.pagination.total_pages == 2


@pytest.mark.asyncio
async def test_get_library_agent_exposes_matching_store_version_id(mocker):
    agent_graph = MagicMock(id="graph-id", version=7)
    library_agent = MagicMock(
        id="library-id",
        userId="test-user",
        isDeleted=False,
        organizationId=None,
        teamId=None,
        agentGraphId="graph-id",
        agentGraphVersion=7,
        isArchived=False,
        AgentGraph=agent_graph,
    )
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_unique = mocker.AsyncMock(
        return_value=library_agent
    )
    mock_library_agent.return_value.find_first = mocker.AsyncMock(
        return_value=library_agent
    )
    mocker.patch(
        "backend.api.features.library.db._fetch_store_listing",
        new=mocker.AsyncMock(return_value=None),
    )
    mocker.patch(
        "backend.api.features.library.db._fetch_schedule_info",
        new=mocker.AsyncMock(return_value={}),
    )
    mocker.patch(
        "backend.api.features.library.db._fetch_matching_store_version_ids",
        new=mocker.AsyncMock(return_value={("graph-id", 7): "slv-exact"}),
    )
    mocker.patch.object(
        db.graph_db, "get_sub_graphs", new=mocker.AsyncMock(return_value=[])
    )
    converted = MagicMock()
    mock_from_db = mocker.patch.object(
        library_model.LibraryAgent, "from_db", return_value=converted
    )

    result = await db.get_library_agent("library-id", "test-user")

    assert result is converted
    assert mock_from_db.call_args.kwargs["store_listing_version_id"] == "slv-exact"


@pytest.mark.asyncio
async def test_get_library_agent_rejects_missing_graph(mocker):
    library_agent = MagicMock(
        id="library-id",
        userId="test-user",
        isDeleted=False,
        organizationId=None,
        teamId=None,
        AgentGraph=None,
    )
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_unique = mocker.AsyncMock(
        return_value=library_agent
    )
    mock_library_agent.return_value.find_first = mocker.AsyncMock(
        return_value=library_agent
    )
    mock_from_db = mocker.patch.object(library_model.LibraryAgent, "from_db")

    with pytest.raises(
        NotFoundError, match="Agent graph for library agent #library-id not found"
    ):
        await db.get_library_agent("library-id", "test-user")

    mock_from_db.assert_not_called()


@pytest.mark.asyncio
async def test_get_library_agent_cancels_its_schedule_read_when_its_check_fails(
    mocker,
):
    """The schedules are read from the scheduler beside the entry. When the
    scope's check fails as it lets go, after the entry was read, that read is
    cancelled, not left running."""
    library_agent = MagicMock(
        id="library-id",
        userId="test-user",
        isDeleted=False,
        organizationId="org-1",
        teamId="team-1",
        agentGraphId="graph-1",
    )
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_unique = mocker.AsyncMock(
        return_value=library_agent
    )
    asked, cancelled = asyncio.Event(), asyncio.Event()

    async def unanswered_schedules(*_args, **_kwargs):
        asked.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def read_once_the_scheduler_is_asked(*_args, **_kwargs):
        await asked.wait()
        return MagicMock()

    mocker.patch.object(db, "_fetch_schedule_info", unanswered_schedules)
    mocker.patch.object(
        db, "_get_checked_library_agent", read_once_the_scheduler_is_asked
    )

    @asynccontextmanager
    async def fails_as_it_lets_go(*_args, **_kwargs):
        yield True
        raise RuntimeError("the check's transaction didn't commit")

    mocker.patch.object(db, "live_resource_access_barrier", fails_as_it_lets_go)

    with pytest.raises(RuntimeError, match="didn't commit"):
        await db.get_library_agent("library-id", "test-user")
    async with asyncio.timeout(10):
        await cancelled.wait()


@pytest.mark.asyncio
async def test_get_library_agent_loads_the_graphs_store_listing(mocker):
    """The listing is looked up by graph id with the relations `from_db`
    reads, so the library page keeps its marketplace info."""
    library_agent = MagicMock(
        id="library-id",
        userId="test-user",
        isDeleted=False,
        organizationId=None,
        teamId=None,
        agentGraphId="graph-1",
        agentGraphVersion=1,
        isArchived=False,
        AgentGraph=MagicMock(id="graph-1"),
    )
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_unique = mocker.AsyncMock(
        return_value=library_agent
    )
    mock_library_agent.return_value.find_first = mocker.AsyncMock(
        return_value=library_agent
    )
    mocker.patch.object(
        db, "_fetch_matching_store_version_ids", mocker.AsyncMock(return_value={})
    )
    listing = MagicMock(name="store-listing")
    mock_store_listing = mocker.patch("prisma.models.StoreListing.prisma")
    mock_store_listing.return_value.find_first = mocker.AsyncMock(return_value=listing)
    mocker.patch.object(db, "_fetch_schedule_info", mocker.AsyncMock(return_value={}))
    mocker.patch.object(
        db.graph_db, "get_sub_graphs", mocker.AsyncMock(return_value=[])
    )
    mock_from_db = mocker.patch.object(library_model.LibraryAgent, "from_db")

    await db.get_library_agent("library-id", "test-user")

    mock_store_listing.return_value.find_first.assert_awaited_once_with(
        where={
            "agentGraphId": "graph-1",
            "isDeleted": False,
            "hasApprovedVersion": True,
        },
        include={"ActiveVersion": True, "CreatorProfile": True},
    )
    assert mock_from_db.call_args.kwargs["store_listing"] is listing


@pytest.mark.asyncio
async def test_list_library_agents_skips_failed_agent(mocker):
    """Agents that fail parsing should be skipped — covers the except branch."""
    mock_library_agents = [
        prisma.models.LibraryAgent(
            id="ua-bad",
            scopeKey="__scope__",
            userId="test-user",
            ownerType="USER",
            agentGraphId="agent-bad",
            settings="{}",  # type: ignore
            agentGraphVersion=1,
            isCreatedByUser=False,
            isDeleted=False,
            isArchived=False,
            isHidden=False,
            createdAt=datetime.now(),
            updatedAt=datetime.now(),
            isFavorite=False,
            useGraphIsActiveVersion=True,
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            AgentGraph=prisma.models.AgentGraph(
                id="agent-bad",
                version=1,
                name="Bad Agent",
                description="",
                userId="other-user",
                ownerType="USER",
                isActive=True,
                createdAt=datetime.now(),
                visibility=prisma.enums.ResourceVisibility.PRIVATE,
                organizationId="org-1",
            ),
            organizationId="org-1",
        )
    ]

    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mocker.AsyncMock(
        return_value=mock_library_agents
    )
    mock_library_agent.return_value.count = mocker.AsyncMock(return_value=1)

    mock_slv = mocker.patch("prisma.models.StoreListingVersion.prisma")
    mock_slv.return_value.find_many = mocker.AsyncMock(return_value=[])

    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={}),
    )
    mocker.patch(
        "backend.api.features.library.model.LibraryAgent.from_db",
        side_effect=Exception("parse error"),
    )

    result = await db.list_library_agents("test-user")

    assert len(result.agents) == 0
    assert result.pagination.total_items == 1


@pytest.mark.asyncio
async def test_list_trigger_agents_filters_by_parent_graph_id(mocker):
    """list_trigger_agents queries hidden LibraryAgents whose graph
    contains an AgentExecutorBlock node whose constantInput.graph_id
    matches the parent's graph_id. Verify the filter is wired up
    correctly — this is the load-bearing logic since the relationship
    is derived (no link table)."""
    parent_agent = library_model.LibraryAgent(
        id="parent-id",
        graph_id="parent-graph-id",
        graph_version=1,
        name="Parent",
        description="The parent",
        image_url=None,
        creator_name="",
        creator_image_url="",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
        credentials_input_schema={"type": "object", "properties": {}},
        has_external_trigger=False,
        has_human_in_the_loop=False,
        status=library_model.LibraryAgentStatus.COMPLETED,
        new_output=False,
        can_access_graph=True,
        is_latest_version=True,
        is_favorite=False,
        is_hidden=False,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new=mocker.AsyncMock(return_value=parent_agent),
    )

    trigger_prisma = prisma.models.LibraryAgent(
        id="trig-1",
        scopeKey="__scope__",
        userId="test-user",
        ownerType="USER",
        agentGraphId="trig-graph-id",
        settings="{}",  # type: ignore
        agentGraphVersion=1,
        isCreatedByUser=True,
        isDeleted=False,
        isArchived=False,
        isHidden=True,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        isFavorite=False,
        useGraphIsActiveVersion=True,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        AgentGraph=prisma.models.AgentGraph(
            id="trig-graph-id",
            version=1,
            name="Trigger Agent",
            description="Watches for new stuff",
            userId="test-user",
            ownerType="USER",
            isActive=True,
            createdAt=datetime.now(),
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            organizationId="org-1",
        ),
        organizationId="org-1",
    )

    mock_find_many = mocker.AsyncMock(return_value=[trigger_prisma])
    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_many = mock_find_many

    result = await db.list_trigger_agents(
        user_id="test-user", library_agent_id="parent-id"
    )

    assert len(result) == 1
    assert result[0].id == "trig-1"
    assert result[0].graph_id == "trig-graph-id"

    # Verify the where clause filters on the parent's graph_id via the
    # AgentExecutorBlock's constantInput JSON path — the core of the
    # derived-relationship query.
    where = mock_find_many.call_args.kwargs["where"]
    assert where["userId"] == "test-user"
    assert where["isHidden"] is True
    assert where["isDeleted"] is False
    assert where["isArchived"] is False
    nodes_some = where["AgentGraph"]["is"]["Nodes"]["some"]
    assert nodes_some["agentBlockId"] == db._AGENT_EXECUTOR_BLOCK_ID
    assert nodes_some["constantInput"]["path"] == ["graph_id"]
    assert nodes_some["constantInput"]["equals"] == prisma.Json("parent-graph-id")


@pytest.mark.asyncio
async def test_list_trigger_agents_skips_get_library_agent_when_parent_graph_id_passed(
    mocker,
):
    """When the caller passes parent_graph_id explicitly, the function
    must skip the redundant get_library_agent lookup and use the
    provided graph_id directly. Regression for a Sentry-flagged double
    lookup from list_agent_triggers."""
    get_lib_spy = mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new=mocker.AsyncMock(),
    )
    mock_find_many = mocker.AsyncMock(return_value=[])
    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_many = mock_find_many
    mocker.patch(
        "backend.api.features.library.db._fetch_schedule_info",
        new=mocker.AsyncMock(return_value={}),
    )

    result = await db.list_trigger_agents(
        user_id="test-user",
        library_agent_id="parent-id",
        parent_graph_id="explicit-graph-id",
    )

    assert result == []
    get_lib_spy.assert_not_called()
    nodes_some = mock_find_many.call_args.kwargs["where"]["AgentGraph"]["is"]["Nodes"][
        "some"
    ]
    assert nodes_some["constantInput"]["equals"] == prisma.Json("explicit-graph-id")


@pytest.mark.asyncio
async def test_list_trigger_agents_propagates_schedule_info(mocker):
    """Trigger agents have schedules — _fetch_schedule_info must be
    called and its result threaded through LibraryAgent.from_db so the
    `is_scheduled` / `next_scheduled_run` fields are accurate.
    Regression for a Sentry finding."""
    parent_agent = library_model.LibraryAgent(
        id="parent-id",
        graph_id="parent-graph-id",
        graph_version=1,
        name="Parent",
        description="",
        image_url=None,
        creator_name="",
        creator_image_url="",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
        credentials_input_schema={"type": "object", "properties": {}},
        has_external_trigger=False,
        has_human_in_the_loop=False,
        status=library_model.LibraryAgentStatus.COMPLETED,
        new_output=False,
        can_access_graph=True,
        is_latest_version=True,
        is_favorite=False,
        is_hidden=False,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new=mocker.AsyncMock(return_value=parent_agent),
    )

    trigger_prisma = prisma.models.LibraryAgent(
        id="trig-1",
        scopeKey="__scope__",
        userId="test-user",
        ownerType="USER",
        agentGraphId="trig-graph-id",
        settings="{}",  # type: ignore
        agentGraphVersion=1,
        isCreatedByUser=True,
        isDeleted=False,
        isArchived=False,
        isHidden=True,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        isFavorite=False,
        useGraphIsActiveVersion=True,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        AgentGraph=prisma.models.AgentGraph(
            id="trig-graph-id",
            version=1,
            name="Trigger Agent",
            description="",
            userId="test-user",
            ownerType="USER",
            isActive=True,
            createdAt=datetime.now(),
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            organizationId="org-1",
        ),
        organizationId="org-1",
    )
    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_many = mocker.AsyncMock(return_value=[trigger_prisma])

    schedule_info = library_model.ScheduleInfo(
        next_runs={"trig-graph-id": "2026-05-01T08:00:00+00:00"}
    )
    schedule_spy = mocker.patch(
        "backend.api.features.library.db._fetch_schedule_info",
        new=mocker.AsyncMock(return_value=schedule_info),
    )

    result = await db.list_trigger_agents(
        user_id="test-user", library_agent_id="parent-id"
    )

    schedule_spy.assert_awaited_once_with("test-user", exact_scope=True)
    assert len(result) == 1
    assert result[0].is_scheduled is True
    assert result[0].next_scheduled_run is not None


@pytest.mark.asyncio
async def test_list_trigger_agents_returns_empty_when_no_triggers(mocker):
    """When the parent has no trigger agents, return an empty list
    rather than raising — the Triggers tab hides itself in that case."""
    parent_agent = library_model.LibraryAgent(
        id="parent-id",
        graph_id="parent-graph-id",
        graph_version=1,
        name="Parent",
        description="",
        image_url=None,
        creator_name="",
        creator_image_url="",
        input_schema={"type": "object", "properties": {}},
        output_schema={"type": "object", "properties": {}},
        credentials_input_schema={"type": "object", "properties": {}},
        has_external_trigger=False,
        has_human_in_the_loop=False,
        status=library_model.LibraryAgentStatus.COMPLETED,
        new_output=False,
        can_access_graph=True,
        is_latest_version=True,
        is_favorite=False,
        is_hidden=False,
        created_at=datetime.now(),
        updated_at=datetime.now(),
    )
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new=mocker.AsyncMock(return_value=parent_agent),
    )

    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_many = mocker.AsyncMock(return_value=[])

    result = await db.list_trigger_agents(
        user_id="test-user", library_agent_id="parent-id"
    )
    assert result == []


@pytest.mark.asyncio
async def test_fetch_execution_counts_empty_graph_ids():
    result = await db._fetch_execution_counts("user-1", [])
    assert result == {}


@pytest.mark.asyncio
async def test_fetch_execution_counts_uses_group_by(mocker):
    mock_prisma = mocker.patch("prisma.models.AgentGraphExecution.prisma")
    mock_prisma.return_value.group_by = mocker.AsyncMock(
        return_value=[
            {
                "agentGraphId": "graph-1",
                "agentGraphVersion": 1,
                "organizationId": "org-1",
                "teamId": None,
                "_count": {"_all": 5},
            },
            {
                "agentGraphId": "graph-2",
                "agentGraphVersion": 2,
                "organizationId": "org-1",
                "teamId": "team-1",
                "_count": {"_all": 2},
            },
        ]
    )

    result = await db._fetch_execution_counts(
        "user-1",
        [
            MagicMock(
                agentGraphId="graph-1",
                agentGraphVersion=1,
                organizationId="org-1",
                teamId=None,
            ),
            MagicMock(
                agentGraphId="graph-2",
                agentGraphVersion=2,
                organizationId="org-1",
                teamId="team-1",
            ),
            MagicMock(
                agentGraphId="graph-3",
                agentGraphVersion=3,
                organizationId=None,
                teamId=None,
            ),
        ],
    )

    assert result == {
        ("graph-1", 1, "org-1", None): 5,
        ("graph-2", 2, "org-1", "team-1"): 2,
    }
    mock_prisma.return_value.group_by.assert_called_once_with(
        by=["agentGraphId", "agentGraphVersion", "organizationId", "teamId"],
        where={
            "userId": "user-1",
            "isDeleted": False,
            "OR": [
                {
                    "agentGraphId": "graph-1",
                    "agentGraphVersion": 1,
                    "organizationId": "org-1",
                    "teamId": None,
                },
                {
                    "agentGraphId": "graph-2",
                    "agentGraphVersion": 2,
                    "organizationId": "org-1",
                    "teamId": "team-1",
                },
                {
                    "agentGraphId": "graph-3",
                    "agentGraphVersion": 3,
                    "organizationId": None,
                    "teamId": None,
                },
            ],
        },
        count=True,
    )


@pytest.mark.asyncio
async def test_create_preset_inherits_graph_org(mocker):
    """A preset lives in the same org/team as the graph it runs
    (resource-follows-parent), regardless of the caller's active org, when
    the caller belongs to it."""
    membership = mocker.patch.object(
        db,
        "resolve_member_tenancy",
        new=AsyncMock(side_effect=lambda user_id, org_id, team_id: (org_id, team_id)),
    )
    created_row = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-1",
        userId="test-user",
        name="My Preset",
        description="",
        agentGraphId="graph-1",
        agentGraphVersion=2,
        isActive=True,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        InputPresets=[],
        organizationId="org-1",
    )

    mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(
            return_value=MagicMock(
                organization_id="org-of-graph", team_id="team-of-graph"
            )
        ),
    )
    mock_preset_client = AsyncMock()
    mock_preset_client.create.return_value = created_row
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )
    result = await db.create_preset(
        user_id="test-user",
        preset=library_model.LibraryAgentPresetCreatable(
            inputs={},
            credentials={},
            graph_id="graph-1",
            graph_version=2,
            name="My Preset",
            description="",
            is_active=True,
        ),
    )

    assert result.id == "preset-1"
    membership.assert_awaited_once_with("test-user", "org-of-graph", "team-of-graph")
    create_data = mock_preset_client.create.call_args.kwargs["data"]
    assert create_data["organizationId"] == "org-of-graph"
    assert create_data["teamId"] == "team-of-graph"


@pytest.mark.asyncio
async def test_a_preset_on_someone_elses_workflow_stays_in_the_users_org(mocker):
    """The workflow can be in an org the user isn't in. A preset they save on
    it goes to their own org and team."""
    mocker.patch.object(
        db,
        "resolve_member_tenancy",
        new=AsyncMock(return_value=("own-org", "own-team")),
    )
    mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(
            return_value=MagicMock(organization_id="other-org", team_id="other-team")
        ),
    )
    mock_preset_client = AsyncMock()
    mock_preset_client.create.return_value = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-3",
        userId="test-user",
        name="My Preset",
        description="",
        agentGraphId="graph-1",
        agentGraphVersion=2,
        isActive=True,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        InputPresets=[],
        organizationId="org-1",
    )
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    await db.create_preset(
        user_id="test-user",
        preset=library_model.LibraryAgentPresetCreatable(
            inputs={},
            credentials={},
            graph_id="graph-1",
            graph_version=2,
            name="My Preset",
            description="",
            is_active=True,
        ),
    )

    create_data = mock_preset_client.create.call_args.kwargs["data"]
    assert (create_data["organizationId"], create_data["teamId"]) == (
        "own-org",
        "own-team",
    )


@pytest.mark.asyncio
async def test_create_preset_from_a_tenantless_graph_goes_to_the_personal_org(mocker):
    """A graph with no org gives its preset none to inherit: the preset goes to
    the user's personal org and its default team."""
    created_row = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-2",
        userId="test-user",
        name="My Preset",
        description="",
        agentGraphId="graph-1",
        agentGraphVersion=2,
        isActive=True,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        InputPresets=[],
        organizationId="org-1",
    )

    mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(return_value=MagicMock(organization_id=None, team_id=None)),
    )
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        AsyncMock(return_value=("org-personal", "team-default")),
    )
    mock_preset_client = AsyncMock()
    mock_preset_client.create.return_value = created_row
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )
    await db.create_preset(
        user_id="test-user",
        preset=library_model.LibraryAgentPresetCreatable(
            inputs={},
            credentials={},
            graph_id="graph-1",
            graph_version=2,
            name="My Preset",
            description="",
            is_active=True,
        ),
    )

    create_data = mock_preset_client.create.call_args.kwargs["data"]
    assert create_data["organizationId"] == "org-personal"
    assert create_data["teamId"] == "team-default"


@pytest.mark.asyncio
async def test_create_preset_rejects_personal_marketplace_graph_without_wrapper(
    mocker,
):
    """NULL tenant equality must not make a publisher graph caller-owned."""
    mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(
            return_value=MagicMock(
                user_id="publisher",
                organization_id=None,
                team_id=None,
            )
        ),
    )
    library_lookup = mocker.patch.object(
        db, "get_library_agent_by_graph_id", new=AsyncMock(return_value=None)
    )
    webhook_lookup = mocker.patch.object(
        db.integrations_db, "get_webhook", new=AsyncMock()
    )
    mock_preset_client = AsyncMock()
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    with pytest.raises(NotFoundError, match="not found or not accessible"):
        await db.create_preset(
            user_id="consumer",
            preset=library_model.LibraryAgentPresetCreatable(
                inputs={},
                credentials={},
                graph_id="marketplace-graph",
                graph_version=1,
                name="Consumer preset",
                description="",
                is_active=True,
            ),
            webhook_id="consumer-webhook",
            organization_id=None,
            team_id=None,
            enforce_scope=True,
        )

    library_lookup.assert_awaited_once_with(
        "consumer",
        "marketplace-graph",
        1,
        organization_id=None,
        team_id_restriction=None,
        exact_scope=True,
    )
    webhook_lookup.assert_not_awaited()
    mock_preset_client.create.assert_not_awaited()


@pytest.mark.asyncio
async def test_create_preset_rejects_inaccessible_graph(mocker):
    """A caller can't create a preset bound to a graph they can't access:
    get_graph() returns None → NotFoundError, no row written (GHSA-4m2w-qfr5-9f3v)."""
    mocker.patch.object(db.graph_db, "get_graph", new=AsyncMock(return_value=None))
    mock_preset_client = AsyncMock()
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )
    with pytest.raises(NotFoundError):
        await db.create_preset(
            user_id="attacker",
            preset=library_model.LibraryAgentPresetCreatable(
                inputs={},
                credentials={},
                graph_id="victim-graph",
                graph_version=1,
                name="x",
                description="",
                is_active=True,
            ),
        )

    mock_preset_client.create.assert_not_called()


@pytest.mark.asyncio
async def test_create_preset_rejects_foreign_webhook(mocker):
    """A caller can't bind another user's webhook to their preset:
    NotFoundError, no row written (GHSA-4m2w-qfr5-9f3v)."""
    mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(return_value=MagicMock(organization_id=None, team_id=None)),
    )
    get_webhook_mock = AsyncMock(return_value=MagicMock(user_id="victim"))
    mocker.patch.object(db.integrations_db, "get_webhook", new=get_webhook_mock)
    mock_preset_client = AsyncMock()
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    with pytest.raises(NotFoundError):
        await db.create_preset(
            user_id="attacker",
            preset=library_model.LibraryAgentPresetCreatable(
                inputs={},
                credentials={},
                graph_id="graph-1",
                graph_version=1,
                name="x",
                description="",
                is_active=True,
            ),
            webhook_id="victim-webhook",
        )

    get_webhook_mock.assert_awaited_once_with("victim-webhook")
    mock_preset_client.create.assert_not_called()


@pytest.mark.asyncio
async def test_create_preset_accepts_own_webhook(mocker):
    """Binding the caller's OWN webhook is allowed and persisted."""
    created_row = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-own-wh",
        userId="owner",
        name="My Preset",
        description="",
        agentGraphId="graph-1",
        agentGraphVersion=1,
        isActive=True,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        InputPresets=[],
        organizationId="org-1",
    )
    mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(return_value=MagicMock(organization_id=None, team_id=None)),
    )
    mocker.patch(
        "backend.data.tenancy.personal_org_tenancy",
        AsyncMock(return_value=("org-personal", "team-default")),
    )
    mocker.patch.object(
        db.integrations_db,
        "get_webhook",
        new=AsyncMock(
            return_value=MagicMock(user_id="owner", organization_id=None, team_id=None)
        ),
    )
    mock_preset_client = AsyncMock()
    mock_preset_client.create.return_value = created_row
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    await db.create_preset(
        user_id="owner",
        preset=library_model.LibraryAgentPresetCreatable(
            inputs={},
            credentials={},
            graph_id="graph-1",
            graph_version=1,
            name="My Preset",
            description="",
            is_active=True,
        ),
        webhook_id="own-webhook",
    )

    create_data = mock_preset_client.create.call_args.kwargs["data"]
    assert create_data["webhookId"] == "own-webhook"


@pytest.mark.asyncio
async def test_create_preset_rejects_own_webhook_from_different_tenancy(mocker):
    mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(
            return_value=MagicMock(
                user_id="owner",
                organization_id="consumer-org",
                team_id="consumer-team",
            )
        ),
    )
    mocker.patch.object(
        db.integrations_db,
        "get_webhook",
        new=AsyncMock(
            return_value=MagicMock(
                user_id="owner",
                organization_id="publisher-org",
                team_id="publisher-team",
            )
        ),
    )
    mock_preset_client = AsyncMock()
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    with pytest.raises(NotFoundError, match="Webhook"):
        await db.create_preset(
            user_id="owner",
            preset=library_model.LibraryAgentPresetCreatable(
                inputs={},
                credentials={},
                graph_id="graph-1",
                graph_version=1,
                name="My Preset",
                description="",
                is_active=True,
            ),
            webhook_id="publisher-webhook",
            organization_id="consumer-org",
            team_id="consumer-team",
            enforce_scope=True,
        )

    mock_preset_client.create.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_create_expert_preset_forces_personal_tenancy(mocker):
    # create_preset opens a real transaction for the expert-attribution row
    # lock, so this test must run on the session loop the Prisma client is
    # bound to (function-loop runs die with "Event bound to a different event
    # loop"). The lock query itself is mocked: the test DB has no Expert row.
    await connect()
    created_row = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-expert",
        userId="owner",
        name="Expert Preset",
        description="",
        agentGraphId="graph-1",
        agentGraphVersion=1,
        isActive=True,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        InputPresets=[],
        organizationId="personal-org",
        teamId="personal-team",
        expertId="expert-1",
    )
    mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(
            return_value=MagicMock(organization_id="shared-org", team_id="shared-team")
        ),
    )
    mocker.patch.object(
        db,
        "get_library_agent_by_graph_id",
        new=AsyncMock(
            return_value=MagicMock(
                organization_id="personal-org", team_id="personal-team"
            )
        ),
    )
    tenancy = mocker.patch(
        "backend.api.features.experts.experts_db.resolve_private_expert_tenancy",
        new=AsyncMock(return_value=("personal-org", "personal-team")),
    )
    mocker.patch.object(
        db,
        "resolve_attributable_expert",
        new=AsyncMock(return_value="expert-1"),
    )
    mock_preset_client = AsyncMock()
    mock_preset_client.create.return_value = created_row
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    await db.create_preset(
        user_id="owner",
        preset=library_model.LibraryAgentPresetCreatable(
            inputs={},
            credentials={},
            graph_id="graph-1",
            graph_version=1,
            name="Expert Preset",
            description="",
            is_active=True,
        ),
        expert_id="expert-1",
    )

    tenancy.assert_awaited_once_with("owner", "expert-1")
    create_data = mock_preset_client.create.await_args.kwargs["data"]
    assert create_data["organizationId"] == "personal-org"
    assert create_data["teamId"] == "personal-team"
    assert create_data["expertId"] == "expert-1"


@pytest.mark.asyncio(loop_scope="session")
async def test_create_expert_preset_accepts_matching_private_webhook(mocker):
    # Session loop + real connection for the same reason as
    # test_create_expert_preset_forces_personal_tenancy above.
    await connect()
    created_row = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-expert",
        userId="owner",
        name="Expert Preset",
        description="",
        agentGraphId="graph-1",
        agentGraphVersion=1,
        isActive=True,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        InputPresets=[],
        organizationId="personal-org",
        teamId="personal-team",
        expertId="expert-1",
    )
    mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(
            return_value=MagicMock(organization_id="shared-org", team_id="shared-team")
        ),
    )
    mocker.patch.object(
        db,
        "get_library_agent_by_graph_id",
        new=AsyncMock(
            return_value=MagicMock(
                organization_id="personal-org", team_id="personal-team"
            )
        ),
    )
    mocker.patch.object(
        db.integrations_db,
        "get_webhook",
        new=AsyncMock(
            return_value=MagicMock(
                user_id="owner",
                organization_id="personal-org",
                team_id="personal-team",
            )
        ),
    )
    mocker.patch.object(
        experts_db,
        "resolve_private_expert_tenancy",
        new=AsyncMock(return_value=("personal-org", "personal-team")),
    )
    mocker.patch.object(
        db,
        "resolve_attributable_expert",
        new=AsyncMock(return_value="expert-1"),
    )
    mock_preset_client = AsyncMock()
    mock_preset_client.create.return_value = created_row
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    await db.create_preset(
        user_id="owner",
        preset=library_model.LibraryAgentPresetCreatable(
            inputs={},
            credentials={},
            graph_id="graph-1",
            graph_version=1,
            name="Expert Preset",
            description="",
            is_active=True,
        ),
        webhook_id="private-webhook",
        expert_id="expert-1",
    )

    create_data = mock_preset_client.create.await_args.kwargs["data"]
    assert create_data["webhookId"] == "private-webhook"
    assert create_data["organizationId"] == "personal-org"
    assert create_data["teamId"] == "personal-team"
    assert create_data["expertId"] == "expert-1"


@pytest.mark.asyncio
async def test_create_expert_preset_rejects_shared_webhook(mocker):
    mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(
            return_value=MagicMock(organization_id="shared-org", team_id="shared-team")
        ),
    )
    mocker.patch.object(
        db.integrations_db,
        "get_webhook",
        new=AsyncMock(
            return_value=MagicMock(
                user_id="owner",
                organization_id="shared-org",
                team_id="shared-team",
            )
        ),
    )
    mocker.patch(
        "backend.api.features.experts.experts_db.resolve_private_expert_tenancy",
        new=AsyncMock(return_value=("personal-org", "personal-team")),
    )
    mocker.patch.object(
        db,
        "get_library_agent_by_graph_id",
        new=AsyncMock(
            return_value=MagicMock(
                organization_id="personal-org",
                team_id="personal-team",
            )
        ),
    )
    mock_preset_client = AsyncMock()
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    with pytest.raises(NotFoundError, match="Webhook"):
        await db.create_preset(
            user_id="owner",
            preset=library_model.LibraryAgentPresetCreatable(
                inputs={},
                credentials={},
                graph_id="graph-1",
                graph_version=1,
                name="Expert Preset",
                description="",
                is_active=True,
            ),
            webhook_id="shared-webhook",
            expert_id="expert-1",
        )

    mock_preset_client.create.assert_not_called()


@pytest.mark.parametrize(
    "inputs, credentials",
    [
        ({"topic": "news"}, {}),
        (
            {},
            {
                "credentials": library_model.CredentialsMetaInput(
                    id="cred-1", provider="github", type="api_key"
                )
            },
        ),
    ],
    ids=["agent-without-credentials", "agent-without-inputs"],
)
@pytest.mark.asyncio
async def test_update_preset_accepts_an_empty_inputs_or_credentials_map(
    mocker, inputs, credentials
):
    mocker.patch.object(
        db,
        "get_preset",
        new=AsyncMock(return_value=MagicMock(id="preset-1", expert_id=None)),
    )

    @asynccontextmanager
    async def fake_tx():
        yield AsyncMock()

    mock_preset_client = AsyncMock()
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )
    row_client = AsyncMock()
    row_client.count.return_value = 0
    mocker.patch.object(
        prisma.models.AgentNodeExecutionInputOutput, "prisma", return_value=row_client
    )
    mocker.patch.object(db, "transaction", fake_tx)
    mocker.patch.object(
        library_model.LibraryAgentPreset, "from_db", return_value=MagicMock()
    )

    await db.update_preset(
        user_id="owner", preset_id="preset-1", inputs=inputs, credentials=credentials
    )

    created = mock_preset_client.update.await_args.kwargs["data"]["InputPresets"]
    assert {row["name"] for row in created["create"]} == {*inputs, *credentials}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "inputs, credentials, saved",
    [({"topic": "x"}, {}, ["topic"]), ({}, {}, []), ({"topic": "x"}, None, None)],
)
async def test_new_inputs_need_credentials_alongside_which_may_be_empty(
    mocker, inputs, credentials, saved
):
    """Inputs and credentials share their rows, so one is never replaced alone;
    either may be `{}`, as for a preset that needs no credentials."""
    mocker.patch.object(
        db, "get_preset", new=AsyncMock(return_value=MagicMock(expert_id=None))
    )

    @asynccontextmanager
    async def fake_tx():
        yield AsyncMock()

    preset_client = AsyncMock()
    mocker.patch.object(prisma.models.AgentPreset, "prisma", return_value=preset_client)
    row_client = AsyncMock()
    row_client.count.return_value = 0
    mocker.patch.object(
        prisma.models.AgentNodeExecutionInputOutput, "prisma", return_value=row_client
    )
    mocker.patch.object(db, "transaction", fake_tx)
    mocker.patch.object(
        library_model.LibraryAgentPreset, "from_db", return_value=MagicMock()
    )

    update = db.update_preset(
        user_id="owner",
        preset_id="preset-1",
        inputs=inputs,
        credentials=credentials,
    )

    if saved is None:
        with pytest.raises(ValueError):
            await update
        preset_client.update.assert_not_awaited()
        return
    await update
    rows = preset_client.update.await_args.kwargs["data"]["InputPresets"]["create"]
    assert [row["name"] for row in rows] == saved


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "description, written",
    [("", {"description": ""}), (None, {})],
    ids=["emptied", "not-sent"],
)
async def test_update_preset_saves_an_emptied_description(mocker, description, written):
    """The Library's template view sends "" when its Description field is
    emptied; only None leaves the description as it was."""
    mocker.patch.object(
        db, "get_preset", new=AsyncMock(return_value=MagicMock(expert_id=None))
    )

    @asynccontextmanager
    async def fake_tx():
        yield None

    preset_client = AsyncMock()
    mocker.patch.object(prisma.models.AgentPreset, "prisma", return_value=preset_client)
    mocker.patch.object(db, "transaction", fake_tx)
    mocker.patch.object(
        library_model.LibraryAgentPreset, "from_db", return_value=MagicMock()
    )

    await db.update_preset(
        user_id="owner", preset_id="preset-1", description=description
    )

    assert preset_client.update.await_args.kwargs["data"] == written


@pytest.mark.asyncio
async def test_update_expert_preset_rehomes_on_metadata_only_update(mocker):
    current = MagicMock(
        id="preset-1",
        name="Old name",
        expert_id="expert-1",
        organization_id="old-personal-org",
        team_id="old-personal-team",
    )
    mocker.patch.object(
        db,
        "get_preset",
        new=AsyncMock(return_value=current),
    )
    tenancy = mocker.patch(
        "backend.api.features.experts.experts_db.resolve_private_expert_tenancy",
        new=AsyncMock(return_value=("current-personal-org", "current-personal-team")),
    )

    @asynccontextmanager
    async def fake_tx():
        yield None

    mock_preset_client = AsyncMock()
    mock_preset_client.update.return_value = MagicMock()
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )
    mocker.patch.object(db, "transaction", fake_tx)
    mocker.patch.object(
        library_model.LibraryAgentPreset,
        "from_db",
        return_value=MagicMock(),
    )

    await db.update_preset(
        user_id="owner",
        preset_id="preset-1",
        name="New name",
        is_active=True,
    )

    tenancy.assert_awaited_once_with("owner", "expert-1")
    update_data = mock_preset_client.update.await_args.kwargs["data"]
    assert update_data == {
        "organizationId": "current-personal-org",
        "teamId": "current-personal-team",
        "name": "New name",
        "isActive": True,
    }


@pytest.mark.asyncio
async def test_update_expert_preset_fails_before_mutation_when_expert_is_unavailable(
    mocker,
):
    mocker.patch.object(
        db,
        "get_preset",
        new=AsyncMock(
            return_value=MagicMock(name="Preset", expert_id="unavailable-expert")
        ),
    )
    mocker.patch(
        "backend.api.features.experts.experts_db.resolve_private_expert_tenancy",
        new=AsyncMock(side_effect=experts_db.ExpertNotFoundError("unavailable-expert")),
    )
    mock_preset_client = AsyncMock()
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    with pytest.raises(NotFoundError, match="Preset #preset-1 not found"):
        await db.update_preset(
            user_id="attacker",
            preset_id="preset-1",
            is_active=True,
        )

    mock_preset_client.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_expert_preset_propagates_transient_tenancy_failure(mocker):
    mocker.patch.object(
        db,
        "get_preset",
        new=AsyncMock(return_value=MagicMock(name="Preset", expert_id="expert-1")),
    )
    mocker.patch.object(
        experts_db,
        "resolve_private_expert_tenancy",
        new=AsyncMock(side_effect=RuntimeError("database unavailable")),
    )
    mock_preset_client = AsyncMock()
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    with pytest.raises(RuntimeError, match="database unavailable"):
        await db.update_preset(
            user_id="owner",
            preset_id="preset-1",
            is_active=True,
        )

    mock_preset_client.update.assert_not_called()


@pytest.mark.asyncio
async def test_update_expert_preset_maps_missing_workspace_before_mutation(mocker):
    mocker.patch.object(
        db,
        "get_preset",
        new=AsyncMock(return_value=MagicMock(name="Preset", expert_id="expert-1")),
    )
    mocker.patch.object(
        experts_db,
        "resolve_private_expert_tenancy",
        new=AsyncMock(
            side_effect=experts_db.ExpertPrivateTenancyNotFoundError("expert-1")
        ),
    )
    mock_preset_client = AsyncMock()
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )

    with pytest.raises(MissingConfigError, match="still being set up"):
        await db.update_preset(
            user_id="owner",
            preset_id="preset-1",
            is_active=True,
        )

    mock_preset_client.update.assert_not_called()


@pytest.mark.asyncio
async def test_creatable_preset_model_has_no_webhook_id_field():
    """The public create request model must not expose `webhook_id`; a
    webhook-triggered preset may only be made via setup-trigger
    (GHSA-4m2w-qfr5-9f3v)."""
    assert "webhook_id" not in library_model.LibraryAgentPresetCreatable.model_fields

    # A client that smuggles `webhook_id` into the JSON body has it ignored,
    # not persisted onto the preset.
    parsed = library_model.LibraryAgentPresetCreatable.model_validate(
        {
            "graph_id": "graph-1",
            "graph_version": 1,
            "inputs": {},
            "credentials": {},
            "name": "x",
            "description": "",
            "webhook_id": "victim-webhook",
        }
    )
    assert not hasattr(parsed, "webhook_id")


@pytest.mark.asyncio
async def test_set_preset_webhook_rejects_foreign_webhook(mocker):
    """set_preset_webhook must reject a webhook owned by another user
    (GHSA-4m2w-qfr5-9f3v)."""
    existing = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-1",
        userId="owner",
        name="p",
        description="",
        agentGraphId="graph-1",
        agentGraphVersion=1,
        isActive=True,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        InputPresets=[],
        organizationId="org-1",
    )
    mock_preset_client = AsyncMock()
    mock_preset_client.find_unique.return_value = existing
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )
    mocker.patch.object(
        db,
        "get_preset",
        new=AsyncMock(return_value=MagicMock(organization_id=None, team_id=None)),
    )
    mocker.patch.object(
        db.integrations_db,
        "get_webhook",
        new=AsyncMock(return_value=MagicMock(user_id="attacker")),
    )

    with pytest.raises(NotFoundError):
        await db.set_preset_webhook("owner", "preset-1", "foreign-webhook")

    mock_preset_client.update.assert_not_called()


@pytest.mark.asyncio
async def test_set_preset_webhook_rejects_own_webhook_from_different_tenancy(mocker):
    existing = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-1",
        userId="owner",
        name="p",
        description="",
        agentGraphId="graph-1",
        agentGraphVersion=1,
        isActive=True,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        InputPresets=[],
        organizationId="consumer-org",
        teamId="consumer-team",
    )
    mock_preset_client = AsyncMock()
    mock_preset_client.find_unique.return_value = existing
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )
    mocker.patch.object(
        db,
        "get_preset",
        new=AsyncMock(
            return_value=MagicMock(
                organization_id="consumer-org", team_id="consumer-team"
            )
        ),
    )
    mocker.patch.object(
        db.integrations_db,
        "get_webhook",
        new=AsyncMock(
            return_value=MagicMock(
                user_id="owner",
                organization_id="publisher-org",
                team_id="publisher-team",
            )
        ),
    )

    with pytest.raises(NotFoundError, match="Webhook"):
        await db.set_preset_webhook("owner", "preset-1", "publisher-webhook")

    mock_preset_client.update.assert_not_called()


@pytest.mark.asyncio
async def test_set_expert_preset_webhook_rehomes_legacy_preset(mocker):
    existing = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-1",
        userId="owner",
        name="p",
        description="",
        agentGraphId="graph-1",
        agentGraphVersion=1,
        isActive=True,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        InputPresets=[],
        organizationId="shared-org",
        teamId="shared-team",
        expertId="expert-1",
    )
    mock_preset_client = AsyncMock()
    mock_preset_client.find_unique.return_value = existing
    mock_preset_client.update.return_value = existing.model_copy(
        update={"organizationId": "personal-org", "teamId": "personal-team"}
    )
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )
    mocker.patch.object(
        db,
        "get_preset",
        new=AsyncMock(
            return_value=MagicMock(organization_id="shared-org", team_id="shared-team")
        ),
    )
    mocker.patch.object(
        db.integrations_db,
        "get_webhook",
        new=AsyncMock(
            return_value=MagicMock(
                user_id="owner",
                organization_id="personal-org",
                team_id="personal-team",
            )
        ),
    )
    mocker.patch(
        "backend.api.features.experts.experts_db.resolve_private_expert_tenancy",
        new=AsyncMock(return_value=("personal-org", "personal-team")),
    )

    await db.set_preset_webhook("owner", "preset-1", "personal-webhook")

    update_data = mock_preset_client.update.await_args.kwargs["data"]
    assert update_data["Webhook"] == {"connect": {"id": "personal-webhook"}}
    assert update_data["organizationId"] == "personal-org"
    assert update_data["Team"] == {"connect": {"id": "personal-team"}}
    assert "teamId" not in update_data


@pytest.mark.asyncio
async def test_set_expert_preset_webhook_rejects_stale_webhook_without_rehome(mocker):
    existing = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-1",
        userId="owner",
        name="p",
        description="",
        agentGraphId="graph-1",
        agentGraphVersion=1,
        isActive=True,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        InputPresets=[],
        organizationId="old-personal-org",
        teamId="old-personal-team",
        expertId="expert-1",
    )
    mock_preset_client = AsyncMock()
    mock_preset_client.find_unique.return_value = existing
    mocker.patch.object(
        prisma.models.AgentPreset, "prisma", return_value=mock_preset_client
    )
    mocker.patch.object(
        db,
        "get_preset",
        new=AsyncMock(
            return_value=MagicMock(
                organization_id="old-personal-org", team_id="old-personal-team"
            )
        ),
    )
    mocker.patch.object(
        db.integrations_db,
        "get_webhook",
        new=AsyncMock(
            return_value=MagicMock(
                user_id="owner",
                organization_id="old-personal-org",
                team_id="old-personal-team",
            )
        ),
    )
    mocker.patch(
        "backend.api.features.experts.experts_db.resolve_private_expert_tenancy",
        new=AsyncMock(return_value=("current-personal-org", "current-personal-team")),
    )

    with pytest.raises(NotFoundError, match="Webhook"):
        await db.set_preset_webhook("owner", "preset-1", "stale-webhook")

    mock_preset_client.update.assert_not_called()


@pytest.mark.asyncio
async def test_create_library_agent_tags_adders_org():
    """Library entries are the ADDING user's bookmarks: explicit org/team
    params are written to the row; with none supplied, the user's personal
    org (default team) is resolved — matching the migration invariant."""
    mock_graph = MagicMock()
    mock_graph.id = "graph-1"
    mock_graph.version = 1
    mock_graph.user_id = "user-1"
    mock_graph.nodes = []
    mock_graph.sub_graphs = []
    # A workflow with no workspace yet: the add goes to the personal org.
    mock_graph.organization_id = None
    mock_graph.team_id = None

    @asynccontextmanager
    async def fake_tx():
        yield None

    default_team = AsyncMock(return_value=("org-personal", "team-default"))
    with (
        patch("backend.api.features.library.db.transaction", fake_tx),
        patch("prisma.models.LibraryAgent.prisma") as mock_prisma,
        patch("prisma.models.AgentGraph.prisma") as mock_graph_prisma,
        patch(
            "backend.api.features.library.db.add_generated_agent_image",
            new=AsyncMock(),
        ),
        patch(
            "backend.api.features.library.model.LibraryAgent.from_db",
            return_value=MagicMock(),
        ),
        patch(
            "backend.data.tenancy.personal_org_tenancy",
            new=default_team,
        ),
    ):
        mock_graph_prisma.return_value.find_first = AsyncMock(return_value=MagicMock())
        mock_prisma.return_value.upsert = AsyncMock(return_value=MagicMock())

        # Explicit org context (e.g. graph-create route passing ctx)
        await db.create_library_agent(
            mock_graph, "user-1", organization_id="org-ctx", team_id="team-ctx"
        )
        create = mock_prisma.return_value.upsert.call_args.kwargs["data"]["create"]
        assert create["organizationId"] == "org-ctx"
        assert create["Team"] == {"connect": {"id": "team-ctx"}}
        default_team.assert_not_called()

        # No org context → personal-org fallback
        await db.create_library_agent(mock_graph, "user-1")
        create = mock_prisma.return_value.upsert.call_args.kwargs["data"]["create"]
        assert create["organizationId"] == "org-personal"
        assert create["Team"] == {"connect": {"id": "team-default"}}
        default_team.assert_awaited_once()


def _library_agent_prisma(
    *,
    id: str,
    graph_id: str,
    is_hidden: bool,
    user_id: str = "test-user",
    organization_id: str = "org-1",
    team_id: str = "team-1",
) -> prisma.models.LibraryAgent:
    """Build a minimal LibraryAgent prisma row for delete-cascade tests."""
    return prisma.models.LibraryAgent(
        id=id,
        userId=user_id,
        ownerType="USER",
        agentGraphId=graph_id,
        settings="{}",  # type: ignore
        agentGraphVersion=1,
        isCreatedByUser=True,
        isDeleted=False,
        isArchived=False,
        isHidden=is_hidden,
        createdAt=datetime.now(),
        updatedAt=datetime.now(),
        isFavorite=False,
        useGraphIsActiveVersion=True,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        organizationId=organization_id,
        teamId=team_id,
        scopeKey=f"{organization_id}:{team_id}",
        AgentGraph=prisma.models.AgentGraph(
            id=graph_id,
            version=1,
            name="Agent",
            description="",
            userId=user_id,
            ownerType="USER",
            isActive=True,
            createdAt=datetime.now(),
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            organizationId=organization_id,
            teamId=team_id,
        ),
    )


@pytest.mark.asyncio
async def test_delete_library_agent_cascades_to_trigger_agents(mocker):
    """Deleting an action (parent) agent must also clean up the hidden
    trigger agents that exist only to drive it."""
    action = _library_agent_prisma(
        id="action-id", graph_id="action-graph", is_hidden=False
    )
    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_unique = mocker.AsyncMock(return_value=action)
    mock_prisma.return_value.update_many = mocker.AsyncMock(return_value=1)
    mocker.patch.object(db, "_cleanup_schedules_for_graph", new=mocker.AsyncMock())
    mocker.patch.object(db, "_cleanup_webhooks_for_graph", new=mocker.AsyncMock())
    cascade = mocker.patch.object(
        db, "_cleanup_trigger_agents_for_graph", new=mocker.AsyncMock()
    )

    await db.delete_library_agent("action-id", "test-user", soft_delete=True)

    cascade.assert_awaited_once_with(
        action_graph_id="action-graph",
        user_id="test-user",
        soft_delete=True,
        organization_id="org-1",
        team_id="team-1",
    )


@pytest.mark.asyncio
async def test_delete_library_agent_skips_cascade_for_hidden_agent(mocker):
    """A trigger agent (hidden) has no triggers of its own, so deleting one
    must NOT kick off a cascade lookup."""
    trigger = _library_agent_prisma(id="trig-id", graph_id="trig-graph", is_hidden=True)
    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_unique = mocker.AsyncMock(return_value=trigger)
    mock_prisma.return_value.update_many = mocker.AsyncMock(return_value=1)
    mocker.patch.object(db, "_cleanup_schedules_for_graph", new=mocker.AsyncMock())
    mocker.patch.object(db, "_cleanup_webhooks_for_graph", new=mocker.AsyncMock())
    cascade = mocker.patch.object(
        db, "_cleanup_trigger_agents_for_graph", new=mocker.AsyncMock()
    )

    await db.delete_library_agent("trig-id", "test-user", soft_delete=True)

    cascade.assert_not_called()


@pytest.mark.asyncio
async def test_cleanup_trigger_agents_deletes_sole_sink_trigger(mocker):
    """A trigger whose only AgentExecutorBlock sink is the deleted action
    agent gets deleted."""
    trigger = _library_agent_prisma(id="trig-id", graph_id="trig-graph", is_hidden=True)
    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_many = mocker.AsyncMock(return_value=[trigger])
    mocker.patch.object(
        db, "_trigger_targets_other_graph", new=mocker.AsyncMock(return_value=False)
    )
    recursive_delete = mocker.patch.object(
        db, "delete_library_agent", new=mocker.AsyncMock()
    )

    await db._cleanup_trigger_agents_for_graph(
        action_graph_id="action-graph",
        user_id="test-user",
        soft_delete=True,
        organization_id="org-1",
        team_id="team-1",
    )

    recursive_delete.assert_awaited_once_with(
        library_agent_id="trig-id",
        user_id="test-user",
        soft_delete=True,
        organization_id="org-1",
        team_id_restriction="team-1",
    )
    # Candidate query must be scoped to hidden, non-deleted agents of the
    # user whose graph runs the action agent via AgentExecutorBlock.
    where = mock_prisma.return_value.find_many.call_args.kwargs["where"]
    assert where["userId"] == "test-user"
    assert where["isHidden"] is True
    assert where["isDeleted"] is False
    assert where["isArchived"] is False
    assert where["organizationId"] == "org-1"
    assert where["teamId"] == "team-1"
    nodes_some = where["AgentGraph"]["is"]["Nodes"]["some"]
    assert nodes_some["agentBlockId"] == db._AGENT_EXECUTOR_BLOCK_ID
    assert nodes_some["constantInput"]["equals"] == prisma.Json("action-graph")


@pytest.mark.asyncio
async def test_cleanup_trigger_agents_keeps_trigger_with_other_sinks(mocker):
    """A trigger that also drives a different action agent is kept — the
    deleted agent is not its only sink."""
    trigger = _library_agent_prisma(id="trig-id", graph_id="trig-graph", is_hidden=True)
    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_many = mocker.AsyncMock(return_value=[trigger])
    mocker.patch.object(
        db, "_trigger_targets_other_graph", new=mocker.AsyncMock(return_value=True)
    )
    recursive_delete = mocker.patch.object(
        db, "delete_library_agent", new=mocker.AsyncMock()
    )

    await db._cleanup_trigger_agents_for_graph(
        action_graph_id="action-graph",
        user_id="test-user",
        soft_delete=True,
        organization_id="org-1",
        team_id="team-1",
    )

    recursive_delete.assert_not_called()


def _executor_node(graph_id: str | None, node_id: str = "n") -> prisma.models.AgentNode:
    """Build an AgentExecutorBlock node targeting ``graph_id`` (omit the key
    when None). ``constantInput`` is passed as a JSON *string* on purpose:
    Prisma model construction validates Json fields from raw JSON and parses
    them, so ``node.constantInput`` is a dict afterward — matching how Prisma
    deserializes DB rows (a plain dict here raises a Json validation error)."""
    payload = {"graph_id": graph_id} if graph_id is not None else {}
    return prisma.models.AgentNode(
        id=node_id,
        agentBlockId=db._AGENT_EXECUTOR_BLOCK_ID,
        agentGraphId="trig-graph",
        agentGraphVersion=1,
        # Prisma Json fields validate from a raw JSON string and parse it, so
        # cast str -> fields.Json (a plain dict raises a Json validation error).
        constantInput=cast(prisma.fields.Json, json.dumps(payload)),
        metadata=cast(prisma.fields.Json, "{}"),
    )


async def _trigger_targets_other(mocker, nodes) -> bool:
    mock_prisma = mocker.patch("prisma.models.AgentNode.prisma")
    mock_prisma.return_value.find_many = mocker.AsyncMock(return_value=nodes)
    return await db._trigger_targets_other_graph(
        trigger_graph_id="trig-graph",
        trigger_graph_version=1,
        action_graph_id="action-graph",
        user_id="test-user",
        organization_id="org-1",
        team_id="team-1",
    )


@pytest.mark.asyncio
async def test_trigger_targets_other_graph_detects_extra_sink(mocker):
    """True when the trigger has an AgentExecutorBlock pointing at a graph
    other than the one being deleted, False when all sinks point at it."""
    assert (
        await _trigger_targets_other(
            mocker,
            [_executor_node("other-graph", "n1"), _executor_node("action-graph", "n2")],
        )
        is True
    )
    assert (
        await _trigger_targets_other(mocker, [_executor_node("action-graph")]) is False
    )


@pytest.mark.asyncio
async def test_trigger_targets_other_graph_empty_nodes(mocker):
    """No AgentExecutorBlock nodes → not targeting anything else → the trigger
    is treated as a sole-sink orphan and will be deleted."""
    assert await _trigger_targets_other(mocker, []) is False


@pytest.mark.asyncio
async def test_trigger_targets_other_graph_ignores_missing_graph_id(mocker):
    """A malformed node with no graph_id is not a distinct target, so it never
    keeps an orphan alive: alongside a sole action-graph sink the result is
    still False."""
    assert (
        await _trigger_targets_other(
            mocker, [_executor_node(None, "n1"), _executor_node("action-graph", "n2")]
        )
        is False
    )


@pytest.mark.asyncio
async def test_cleanup_trigger_agents_handles_concurrent_delete(mocker):
    """If a trigger is already gone (recursive delete raises NotFoundError),
    the cleanup loop swallows it and continues."""
    trigger = _library_agent_prisma(id="trig-id", graph_id="trig-graph", is_hidden=True)
    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_many = mocker.AsyncMock(return_value=[trigger])
    mocker.patch.object(
        db, "_trigger_targets_other_graph", new=mocker.AsyncMock(return_value=False)
    )
    mocker.patch.object(
        db,
        "delete_library_agent",
        new=mocker.AsyncMock(side_effect=NotFoundError("gone")),
    )

    # Must not raise.
    await db._cleanup_trigger_agents_for_graph(
        action_graph_id="action-graph",
        user_id="test-user",
        soft_delete=True,
        organization_id="org-1",
        team_id="team-1",
    )


@pytest.mark.asyncio
async def test_cleanup_trigger_agents_propagates_soft_delete_false(mocker):
    """soft_delete=False reaches the recursive delete_library_agent call."""
    trigger = _library_agent_prisma(id="trig-id", graph_id="trig-graph", is_hidden=True)
    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_many = mocker.AsyncMock(return_value=[trigger])
    mocker.patch.object(
        db, "_trigger_targets_other_graph", new=mocker.AsyncMock(return_value=False)
    )
    recursive_delete = mocker.patch.object(
        db, "delete_library_agent", new=mocker.AsyncMock()
    )

    await db._cleanup_trigger_agents_for_graph(
        action_graph_id="action-graph",
        user_id="test-user",
        soft_delete=False,
        organization_id="org-1",
        team_id="team-1",
    )

    recursive_delete.assert_awaited_once_with(
        library_agent_id="trig-id",
        user_id="test-user",
        soft_delete=False,
        organization_id="org-1",
        team_id_restriction="team-1",
    )


@pytest.mark.asyncio
async def test_cleanup_trigger_agents_processes_each_independently(mocker):
    """With several candidates, only the sole-sink triggers are deleted; ones
    that also drive another agent are kept."""
    sole = _library_agent_prisma(id="sole", graph_id="sole-graph", is_hidden=True)
    multi = _library_agent_prisma(id="multi", graph_id="multi-graph", is_hidden=True)
    mock_prisma = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_prisma.return_value.find_many = mocker.AsyncMock(return_value=[sole, multi])
    # sole → no other sink (delete); multi → has another sink (keep)
    mocker.patch.object(
        db,
        "_trigger_targets_other_graph",
        new=mocker.AsyncMock(side_effect=[False, True]),
    )
    recursive_delete = mocker.patch.object(
        db, "delete_library_agent", new=mocker.AsyncMock()
    )

    await db._cleanup_trigger_agents_for_graph(
        action_graph_id="action-graph",
        user_id="test-user",
        soft_delete=True,
        organization_id="org-1",
        team_id="team-1",
    )

    recursive_delete.assert_awaited_once_with(
        library_agent_id="sole",
        user_id="test-user",
        soft_delete=True,
        organization_id="org-1",
        team_id_restriction="team-1",
    )


# ── create_folder tenancy (SECRT-2488) ──────────────────────────────────────


def _folder_row() -> prisma.models.LibraryFolder:
    now = datetime.now()
    return prisma.models.LibraryFolder(
        id="folder-1",
        userId="u1",
        name="F",
        createdAt=now,
        updatedAt=now,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        organizationId="org-1",
    )


@pytest.mark.asyncio
async def test_create_folder_stamps_ctx_tenancy(mocker):
    """An explicit org/team lands the new folder in that team."""
    prisma_folder = mocker.patch("prisma.models.LibraryFolder.prisma")
    create_mock = AsyncMock(return_value=_folder_row())
    prisma_folder.return_value.create = create_mock
    # A user with no folders yet, under the folder count limit.
    prisma_folder.return_value.count = AsyncMock(return_value=0)

    await db.create_folder(
        user_id="u1", name="F", organization_id="org-1", team_id="team-1"
    )

    data = create_mock.call_args.kwargs["data"]
    assert data["organizationId"] == "org-1"
    assert data["Team"] == {"connect": {"id": "team-1"}}


@pytest.mark.asyncio
async def test_create_folder_without_context_goes_to_the_personal_org(mocker):
    """No org context -> the user's personal org and its default team."""
    prisma_folder = mocker.patch("prisma.models.LibraryFolder.prisma")
    create_mock = AsyncMock(return_value=_folder_row())
    prisma_folder.return_value.create = create_mock
    # A user with no folders yet, under the folder count limit.
    prisma_folder.return_value.count = AsyncMock(return_value=0)

    await db.create_folder(user_id="u1", name="F")

    data = create_mock.call_args.kwargs["data"]
    assert data["organizationId"] == "org-personal"
    assert data["Team"] == {"connect": {"id": "team-default"}}


@pytest.mark.asyncio
async def test_fork_library_agent_allows_team_viewer_and_forwards_tenancy(mocker):
    """A non-owner with live source access can fork into their active team."""
    candidate = MagicMock(
        userId="owner",
        isDeleted=False,
        organizationId="source-org",
        teamId="source-team",
        agentGraphId="g1",
        agentGraphVersion=1,
        settings={
            "human_in_the_loop_safe_mode": True,
            "sensitive_action_safe_mode": False,
        },
    )
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_unique = AsyncMock(return_value=candidate)
    source_get_mock = mocker.patch.object(
        db.graph_db,
        "get_graph",
        new=AsyncMock(return_value=MagicMock(id="g1", version=1)),
    )
    new_graph = MagicMock()
    fork_mock = mocker.patch.object(
        db.graph_db, "fork_graph", new=AsyncMock(return_value=new_graph)
    )
    mocker.patch.object(
        db, "before_graph_activate", new=AsyncMock(return_value=new_graph)
    )
    create_mock = mocker.patch.object(
        db, "create_library_agent", new=AsyncMock(return_value=[MagicMock()])
    )

    await db.fork_library_agent(
        "la-1", "u1", organization_id="source-org", team_id="team-1"
    )

    # The forked graph rows must be tenanted too, not just the library entry.
    assert fork_mock.await_args.kwargs["organization_id"] == "source-org"
    assert fork_mock.await_args.kwargs["team_id"] == "team-1"
    assert fork_mock.await_args.kwargs["source_organization_id"] == "source-org"
    assert fork_mock.await_args.kwargs["source_team_id"] == "source-team"
    assert source_get_mock.await_args.kwargs == {
        "user_id": "u1",
        "organization_id": "source-org",
        "team_id": "source-team",
        "for_export": True,
    }
    assert create_mock.await_args.kwargs["organization_id"] == "source-org"
    assert create_mock.await_args.kwargs["team_id"] == "team-1"


@pytest.mark.asyncio
async def test_fork_library_agent_refuses_where_the_caller_may_not_create(mocker):
    """The copy is written where the request acts, under a check there for
    creating, taken before the source is read: refused, nothing is copied."""
    candidate = MagicMock(
        userId="u1",
        isDeleted=False,
        organizationId="org-1",
        teamId="team-1",
        agentGraphId="g1",
        agentGraphVersion=1,
        settings={},
    )
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_unique = AsyncMock(return_value=candidate)
    checked: list[str] = []

    @asynccontextmanager
    async def may_only_view(_user_id, _org_id, _team_id, access, *_args, **_kwargs):
        checked.append(access)
        yield access != "create"

    mocker.patch.object(db, "live_resource_access_barrier", may_only_view)
    mocker.patch.object(
        db.graph_db, "get_graph", new=AsyncMock(return_value=MagicMock())
    )
    new_graph = MagicMock()
    fork_mock = mocker.patch.object(
        db.graph_db, "fork_graph", new=AsyncMock(return_value=new_graph)
    )
    mocker.patch.object(
        db, "before_graph_activate", new=AsyncMock(return_value=new_graph)
    )
    create_mock = mocker.patch.object(
        db, "create_library_agent", new=AsyncMock(return_value=[MagicMock()])
    )

    with pytest.raises(NotAuthorizedError, match="Resource scope is inactive"):
        await db.fork_library_agent(
            "la-1", "u1", organization_id="org-1", team_id="team-2"
        )

    assert checked == ["create"]
    fork_mock.assert_not_awaited()
    create_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_fork_library_agent_conceals_non_owner_cross_org_copy(mocker):
    candidate = MagicMock(
        userId="owner",
        isDeleted=False,
        organizationId="source-org",
        teamId="source-team",
        agentGraphId="g1",
        agentGraphVersion=1,
    )
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_unique = AsyncMock(return_value=candidate)
    source_get_mock = mocker.patch.object(db.graph_db, "get_graph", new=AsyncMock())

    with pytest.raises(NotFoundError, match="Library agent #la-1 not found"):
        await db.fork_library_agent(
            "la-1", "viewer", organization_id="target-org", team_id="target-team"
        )

    source_get_mock.assert_not_awaited()
    assert library_client.return_value.find_unique.await_count == 1


@pytest.mark.asyncio
async def test_fork_library_agent_conceals_owner_cross_org_copy(mocker):
    candidate = MagicMock(
        userId="owner",
        isDeleted=False,
        organizationId="source-org",
        teamId="source-team",
        agentGraphId="g1",
        agentGraphVersion=1,
    )
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_unique = AsyncMock(return_value=candidate)
    source_get_mock = mocker.patch.object(db.graph_db, "get_graph", new=AsyncMock())

    with pytest.raises(NotFoundError, match="Library agent #la-1 not found"):
        await db.fork_library_agent(
            "la-1", "owner", organization_id="target-org", team_id="target-team"
        )

    source_get_mock.assert_not_awaited()
    assert library_client.return_value.find_unique.await_count == 1


@pytest.mark.asyncio
async def test_fork_library_agent_conceals_inaccessible_source(mocker):
    candidate = MagicMock(
        userId="owner",
        isDeleted=False,
        organizationId="source-org",
        teamId="source-team",
        agentGraphId="g1",
        agentGraphVersion=1,
        AgentGraph=MagicMock(),
    )
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_unique = AsyncMock(return_value=candidate)
    mocker.patch.object(db.graph_db, "get_graph", new=AsyncMock(return_value=None))
    fork_mock = mocker.patch.object(db.graph_db, "fork_graph", new=AsyncMock())

    with pytest.raises(NotFoundError, match="Library agent #la-1 not found"):
        await db.fork_library_agent(
            "la-1", "viewer", organization_id="source-org", team_id="target-team"
        )

    fork_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_fork_library_agent_conceals_source_changed_under_barrier(mocker):
    candidate = MagicMock(
        userId="owner",
        isDeleted=False,
        organizationId="source-org",
        teamId="source-team",
        agentGraphId="g1",
        agentGraphVersion=1,
        AgentGraph=MagicMock(),
    )
    changed = MagicMock(
        userId="owner",
        isDeleted=False,
        organizationId="source-org",
        teamId="different-source-team",
        agentGraphId="g1",
        agentGraphVersion=1,
        AgentGraph=MagicMock(),
    )
    library_client = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_client.return_value.find_unique = AsyncMock(
        side_effect=[candidate, changed]
    )
    source_get_mock = mocker.patch.object(db.graph_db, "get_graph", new=AsyncMock())
    fork_mock = mocker.patch.object(db.graph_db, "fork_graph", new=AsyncMock())

    with pytest.raises(NotFoundError, match="Library agent #la-1 not found"):
        await db.fork_library_agent(
            "la-1", "viewer", organization_id="source-org", team_id="target-team"
        )

    source_get_mock.assert_not_awaited()
    fork_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_migrate_webhook_presets_rekeys_input_mask(mocker):
    """Migrating a webhook preset to a newly-activated version re-keys its
    ``_node_input_mask_`` to the new version's trigger node id — otherwise the
    edited agent's new node UUID wouldn't match the stored key and the trigger
    would silently stop firing."""
    new_trigger = MagicMock()
    new_trigger.id = "newnode1-aaaa-bbbb-cccc-000000000000"
    new_trigger.block_id = "block-github"
    new_trigger.block.webhook_config = MagicMock()
    new_graph = MagicMock()
    new_graph.id = "graph-1"
    new_graph.version = 2
    new_graph.webhook_input_node = new_trigger
    new_graph.organization_id = "org-1"
    new_graph.team_id = "team-1"

    # Old pinned version: same trigger block, different node UUID (-> prefix).
    old_trigger = MagicMock()
    old_trigger.id = "oldnode9-dddd-eeee-ffff-111111111111"
    old_trigger.block_id = "block-github"
    old_graph = MagicMock()
    old_graph.webhook_input_node = old_trigger

    preset = MagicMock(id="preset-1", agentGraphVersion=1)

    @asynccontextmanager
    async def fake_tx():
        yield None

    mocker.patch.object(db, "transaction", fake_tx)
    preset_prisma = MagicMock()
    preset_prisma.find_many = AsyncMock(return_value=[preset])
    preset_prisma.update_many = AsyncMock(return_value=1)
    mocker.patch("prisma.models.AgentPreset.prisma", return_value=preset_prisma)

    io_prisma = MagicMock()
    io_prisma.update_many = AsyncMock(return_value=1)
    mocker.patch(
        "prisma.models.AgentNodeExecutionInputOutput.prisma",
        return_value=io_prisma,
    )
    mocker.patch.object(db.graph_db, "get_graph", AsyncMock(return_value=old_graph))

    await db.migrate_webhook_presets_to_new_version("user-1", new_graph)

    io_prisma.update_many.assert_awaited_once_with(
        where={
            "agentPresetId": {"in": ["preset-1"]},
            "name": library_model.node_input_mask_key(old_trigger.id),
            "AgentPreset": {
                "is": {
                    "userId": "user-1",
                    "agentGraphVersion": new_graph.version,
                    "organizationId": "org-1",
                    "teamId": "team-1",
                }
            },
        },
        data={"name": library_model.node_input_mask_key(new_trigger.id)},
    )


@pytest.mark.asyncio
async def test_a_version_move_rekeys_only_the_trigger_config_row(
    triggered_preset_setup: tuple[str, str, str],
):
    """On Postgres: a graph input named with the mask prefix is not the trigger
    config, so it keeps its name while the config row moves to the new node, and
    a preset another activation moved past this version keeps its key."""
    user_id, graph_id, webhook_id = triggered_preset_setup
    preset, bumped = [
        await prisma.models.AgentPreset.prisma().create(
            data={
                "organizationId": "org-test",
                "name": name,
                "description": "",
                "userId": user_id,
                "agentGraphId": graph_id,
                "agentGraphVersion": 1,
                "webhookId": webhook_id,
            }
        )
        for name in ("p", "bumped")
    ]
    old_key = library_model.node_input_mask_key("oldnode1-x")
    # A mask-prefixed graph input that the old trigger node does not name: only
    # the exact key tells it from the config row.
    for preset_id, name, value, minute in (
        (preset.id, "_node_input_mask_note", "hello", 0),
        (preset.id, old_key, {"repo": "a/b"}, 1),
        (bumped.id, old_key, {"repo": "c/d"}, 1),
    ):
        await prisma.models.AgentNodeExecutionInputOutput.prisma().create(
            data={
                "name": name,
                "data": SafeJson(value),
                "agentPresetId": preset_id,
                "time": datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc),
            }
        )
    new_graph = MagicMock(
        id=graph_id,
        version=2,
        webhook_input_node=MagicMock(id="newnode2-x", block_id="block-github"),
        # The presets' organization: a version moves presets only within it.
        organization_id="org-test",
        team_id=None,
    )
    old_graph = MagicMock(
        webhook_input_node=MagicMock(id="oldnode1-x", block_id="block-github")
    )

    # A preset may hold up to MAX_PRESET_INPUT_BYTES per config, so the move must
    # never load the stored inputs to find the row it renames.
    refuse_load = AsyncMock(side_effect=AssertionError("stored inputs were loaded"))
    move_presets = prisma.actions.AgentPresetActions.update_many

    async def move_after_a_concurrent_activation(self, *args, **kwargs):
        await prisma.models.AgentPreset.prisma().update(
            where={"id": bumped.id}, data={"agentGraphVersion": 3}
        )
        return await move_presets(self, *args, **kwargs)

    with (
        patch.object(db.graph_db, "get_graph", AsyncMock(return_value=old_graph)),
        patch.object(
            prisma.actions.AgentNodeExecutionInputOutputActions,
            "find_many",
            refuse_load,
        ),
        patch.object(
            prisma.actions.AgentPresetActions,
            "update_many",
            move_after_a_concurrent_activation,
        ),
    ):
        result = await db.migrate_webhook_presets_to_new_version(user_id, new_graph)
    rows = await prisma.models.AgentNodeExecutionInputOutput.prisma().find_many(
        where={"agentPresetId": preset.id}
    )
    bumped_rows = await prisma.models.AgentNodeExecutionInputOutput.prisma().find_many(
        where={"agentPresetId": bumped.id}
    )

    new_key = library_model.node_input_mask_key("newnode2-x")
    assert result.migrated_count == 1
    assert sorted(row.name for row in rows) == sorted(
        [new_key, "_node_input_mask_note"]
    )
    assert {row.name: row.data for row in rows} == {
        new_key: {"repo": "a/b"},
        "_node_input_mask_note": "hello",
    }
    assert [row.name for row in bumped_rows] == [old_key]


@pytest.mark.asyncio
async def test_a_move_past_an_intermediate_one_leaves_the_key_on_its_own_version(
    triggered_preset_setup: tuple[str, str, str],
):
    """On Postgres: when another activation moves a preset to a version in
    between mid-move, the preset's stored key still names the trigger node of
    the version it ends up pinned to, so webhook delivery unwraps its config."""
    user_id, graph_id, webhook_id = triggered_preset_setup
    preset = await prisma.models.AgentPreset.prisma().create(
        data={
            "organizationId": "org-test",
            "name": "p",
            "description": "",
            "userId": user_id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "webhookId": webhook_id,
        }
    )
    # reassign_ids() gives each version its own trigger node, so each version
    # keys the config differently.
    node_by_version = {1: "oldnode1-x", 2: "midnode2-x", 3: "newnode3-x"}
    await prisma.models.AgentNodeExecutionInputOutput.prisma().create(
        data={
            "name": library_model.node_input_mask_key(node_by_version[1]),
            "data": SafeJson({"repo": "a/b"}),
            "agentPresetId": preset.id,
            "time": datetime(2026, 1, 1, tzinfo=timezone.utc),
        }
    )

    def version_of(version: int):
        return MagicMock(
            id=graph_id,
            version=version,
            organization_id="org-test",
            team_id=None,
            webhook_input_node=MagicMock(
                id=node_by_version[version], block_id="block-github"
            ),
        )

    moved_midway = False

    async def resolve_after_an_intermediate_move(*args, **kwargs):
        # The v2 move commits between the v3 move's candidate read and its
        # transaction, which is what leaves the captured v1 key stale.
        nonlocal moved_midway
        if not moved_midway:
            moved_midway = True
            await db.migrate_webhook_presets_to_new_version(user_id, version_of(2))
        return version_of(1)

    with patch.object(
        db.graph_db,
        "get_graph",
        AsyncMock(side_effect=resolve_after_an_intermediate_move),
    ):
        await db.migrate_webhook_presets_to_new_version(user_id, version_of(3))
    moved = await prisma.models.AgentPreset.prisma().find_unique(
        where={"id": preset.id}
    )
    rows = await prisma.models.AgentNodeExecutionInputOutput.prisma().find_many(
        where={"agentPresetId": preset.id}
    )

    assert moved_midway and moved
    # What delivery does: read the config under the key of the trigger node of
    # the version the preset is pinned to (integrations/router.py).
    _, trigger_config = library_model.split_trigger_inputs(
        {row.name: row.data for row in rows},
        node_by_version[moved.agentGraphVersion],
    )
    assert trigger_config == {"repo": "a/b"}


@pytest.fixture
async def triggered_preset_setup(
    server: SpinTestServer,
) -> AsyncIterator[tuple[str, str, str]]:
    """On Postgres: a user, three versions of one graph and a webhook for the
    preset-move tests, with everything a move touches deleted afterwards."""
    user_id = str(uuid.uuid4())
    await get_or_create_user({"sub": user_id, "email": f"move-{user_id}@example.com"})
    await join_test_org(user_id)
    graph_id = str(uuid.uuid4())
    for version in (1, 2, 3):
        await prisma.models.AgentGraph.prisma().create(
            data={
                "organizationId": "org-test",
                "id": graph_id,
                "version": version,
                "userId": user_id,
            }
        )
    webhook = await prisma.models.IntegrationWebhook.prisma().create(
        data={
            "organizationId": "org-test",
            "userId": user_id,
            "provider": "generic_webhook",
            "credentialsId": "",
            "webhookType": "plain",
            "resource": "",
            "events": [],
            "config": "{}",
            "secret": "",
            "providerWebhookId": "",
        }
    )
    try:
        yield user_id, graph_id, webhook.id
    finally:
        await prisma.models.AgentNodeExecutionInputOutput.prisma().delete_many(
            where={"AgentPreset": {"is": {"agentGraphId": graph_id}}}
        )
        await prisma.models.AgentPreset.prisma().delete_many(
            where={"agentGraphId": graph_id}
        )
        await prisma.models.IntegrationWebhook.prisma().delete(where={"id": webhook.id})
        await prisma.models.AgentGraph.prisma().delete_many(where={"id": graph_id})


@pytest.mark.asyncio
async def test_re_adding_a_listing_leaves_another_organizations_entry_alone(mocker):
    """An entry found in the add's scope but tagged with another organization
    is left alone rather than restored and handed back to this one."""
    delegate = MagicMock()
    delegate.find_unique = AsyncMock(return_value=MagicMock(organizationId="org-b"))
    delegate.update = AsyncMock()
    mocker.patch("prisma.models.LibraryAgent.prisma", return_value=delegate)
    listing_version = MagicMock(AgentGraph=MagicMock(id="graph-1", version=1))

    with pytest.raises(LibraryAgentInAnotherOrganizationError):
        await restore_existing_library_agent(
            listing_version, "user-1", organization_id="org-a"
        )
    delegate.update.assert_not_awaited()


@pytest.fixture
def library_rows(mocker):
    """The LibraryAgent queries inside update_agent_version_in_library."""
    rows = MagicMock()
    rows.find_first_or_raise = AsyncMock(return_value=MagicMock(id="entry-a"))
    rows.find_many = AsyncMock(return_value=[])
    rows.delete_many = AsyncMock()
    rows.update = AsyncMock(return_value=MagicMock())
    rows.update_many = AsyncMock()
    tx = MagicMock()

    def client_for_transaction(client=None):
        assert client is tx, "LibraryAgent queries must use the version transaction"
        return rows

    mocker.patch(
        "prisma.models.LibraryAgent.prisma", side_effect=client_for_transaction
    )
    # The target version: the user's own, in org-a.
    rows.versions = MagicMock(
        find_unique=AsyncMock(
            return_value=MagicMock(userId="test-user", organizationId="org-a")
        )
    )
    mocker.patch("prisma.models.AgentGraph.prisma", return_value=rows.versions)
    # The marketplace version another user's target must have: none.
    rows.listings = MagicMock(find_first=AsyncMock(return_value=None))
    mocker.patch("prisma.models.StoreListingVersion.prisma", return_value=rows.listings)

    @asynccontextmanager
    async def transaction():
        yield tx

    mocker.patch("backend.api.features.library.db.transaction", transaction)
    mocker.patch.object(db.graph_db, "lock_library_entries", AsyncMock())
    mocker.patch(
        "backend.api.features.library.db._fetch_schedule_info",
        new=AsyncMock(return_value={}),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.get_sub_graphs",
        new=AsyncMock(return_value=[]),
    )
    mocker.patch(
        "backend.api.features.library.db.library_model.LibraryAgent.from_db",
        return_value=MagicMock(id="entry-a"),
    )
    mocker.patch("backend.api.features.library.db.schedule_library_agent_embedding")
    return rows


@pytest.mark.asyncio
async def test_a_version_moves_only_the_named_entry_in_the_callers_organizations(
    library_rows,
):
    """The user's first entry for the graph could be another organization's."""
    await db.update_agent_version_in_library(
        "test-user",
        "graph-id",
        2,
        library_agent_id="entry-a",
        organization_ids=frozenset({"org-a"}),
    )

    assert library_rows.update.await_args.kwargs["where"] == {"id": "entry-a"}
    where = library_rows.find_first_or_raise.await_args.kwargs["where"]
    assert where["id"] == "entry-a"
    assert where["AND"] == [{"organizationId": {"in": ["org-a"]}}]


@pytest.mark.asyncio
async def test_another_organizations_entry_on_the_version_is_not_replaced(
    library_rows,
):
    """An entry is unique per user, graph and version, and the one already on
    the version isn't this call's to remove."""
    library_rows.find_many.return_value = [
        MagicMock(id="entry-b", organizationId="org-b")
    ]

    with pytest.raises(LibraryAgentInAnotherOrganizationError):
        await db.update_agent_version_in_library(
            "test-user", "graph-id", 2, organization_ids=frozenset({"org-a"})
        )

    library_rows.delete_many.assert_not_awaited()
    library_rows.update.assert_not_awaited()


@pytest.fixture
def patch_rows(library_rows, mocker):
    mocker.patch.object(
        db,
        "get_library_agent",
        return_value=MagicMock(
            graph_id="graph-id", organization_id="org-a", team_id="team-a"
        ),
    )
    return library_rows


@pytest.mark.asyncio
async def test_a_refused_version_leaves_the_other_fields_unwritten(patch_rows):
    """A missing version must leave the entry unchanged even when PATCH includes other fields."""
    patch_rows.versions.find_unique.return_value = None

    with pytest.raises(NotFoundError):
        await db._update_library_agent_locked(
            "entry-a", "test-user", is_favorite=True, graph_version=99
        )

    patch_rows.update_many.assert_not_awaited()
    patch_rows.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_extra_fields_are_applied_when_the_version_is_accepted(patch_rows):
    await db._update_library_agent_locked(
        "entry-a", "test-user", is_favorite=True, graph_version=2
    )

    patch_rows.update_many.assert_awaited_once_with(
        where={"id": "entry-a", "userId": "test-user"}, data={"isFavorite": True}
    )
    patch_rows.update.assert_awaited_once()


@pytest.mark.parametrize(
    "organization_id, organization_ids",
    [
        ("org-b", frozenset({"org-a"})),
        # An untagged version is the personal org's.
        (None, frozenset({"org-a"})),
    ],
)
@pytest.mark.asyncio
async def test_an_entry_is_not_pointed_at_the_users_version_outside_its_organizations(
    library_rows, organization_id, organization_ids
):
    """Running the entry would run that version, billed where the entry is."""
    library_rows.versions.find_unique.return_value = MagicMock(
        userId="test-user", organizationId=organization_id
    )

    with pytest.raises(NotAuthorizedError):
        await db.update_agent_version_in_library(
            "test-user",
            "graph-id",
            2,
            library_agent_id="entry-a",
            organization_ids=organization_ids,
        )

    library_rows.find_first_or_raise.assert_not_awaited()
    library_rows.update.assert_not_awaited()


@pytest.mark.parametrize("organization_ids", [None, frozenset({"org-a"})])
@pytest.mark.asyncio
async def test_a_marketplace_agent_follows_only_a_version_it_could_be_installed_at(
    library_rows, organization_ids
):
    """A version in the library that was ever submitted can be read, run and
    forked, so pointing a creator's agent at a pending or rejected one would
    unlock it. This takes what adding the agent takes, by the same predicate."""
    library_rows.versions.find_unique.return_value = MagicMock(
        userId="creator", organizationId="creators-org"
    )

    with pytest.raises(NotFoundError):
        await db.update_agent_version_in_library(
            "test-user",
            "graph-id",
            2,
            library_agent_id="entry-a",
            organization_ids=organization_ids,
        )
    library_rows.update.assert_not_awaited()

    library_rows.listings.find_first.return_value = MagicMock()
    await db.update_agent_version_in_library(
        "test-user",
        "graph-id",
        2,
        library_agent_id="entry-a",
        organization_ids=organization_ids,
    )
    library_rows.update.assert_awaited_once()
    assert library_rows.listings.find_first.await_args.kwargs["where"] == {
        "agentGraphId": "graph-id",
        "agentGraphVersion": 2,
        **installable_store_version_where(),
    }


@pytest.mark.asyncio
async def test_without_organizations_the_users_own_versions_move_as_before(
    library_rows,
):
    """The web app's own saves and version picks pass no organization."""
    library_rows.versions.find_unique.return_value = MagicMock(
        userId="test-user", organizationId="org-b"
    )

    await db.update_agent_version_in_library("test-user", "graph-id", 2)

    library_rows.update.assert_awaited_once()


@pytest.mark.parametrize("organization_ids", [None, frozenset({"org-a"})])
@pytest.mark.asyncio
async def test_a_version_that_does_not_exist_is_not_found(
    library_rows, organization_ids
):
    library_rows.versions.find_unique.return_value = None

    with pytest.raises(NotFoundError):
        await db.update_agent_version_in_library(
            "test-user", "graph-id", 9, organization_ids=organization_ids
        )

    library_rows.update.assert_not_awaited()


@pytest.mark.asyncio
async def test_presets_move_only_within_the_callers_organizations(mocker):
    presets = MagicMock(find_many=AsyncMock(return_value=[]))
    mocker.patch("prisma.models.AgentPreset.prisma", return_value=presets)

    await db.migrate_webhook_presets_to_new_version(
        "test-user",
        MagicMock(id="graph-id", version=2),
        organization_ids=frozenset({"org-a", None}),
    )

    # Every row carries an organization, so None among them matches none.
    assert presets.find_many.await_args.kwargs["where"]["AND"] == [
        {"organizationId": {"in": ["org-a"]}}
    ]


@pytest.mark.asyncio
async def test_presets_move_and_rekey_in_one_transaction_within_the_organizations(
    mocker,
):
    """The version bump stays confined to the caller's organizations and the
    mask re-key rides the same transaction, so neither lands without the other."""
    new_trigger = MagicMock(id="newnode1-aaaa", block_id="block-github")
    new_graph = MagicMock(id="graph-1", version=2, webhook_input_node=new_trigger)
    old_graph = MagicMock(
        webhook_input_node=MagicMock(id="oldnode1-bbbb", block_id="block-github")
    )
    mocker.patch.object(db.graph_db, "get_graph", AsyncMock(return_value=old_graph))

    tx = object()

    @asynccontextmanager
    async def fake_tx():
        yield tx

    mocker.patch.object(db, "transaction", fake_tx)
    presets = MagicMock(
        find_many=AsyncMock(return_value=[MagicMock(id="p1", agentGraphVersion=1)]),
        update_many=AsyncMock(return_value=1),
    )
    preset_prisma = mocker.patch(
        "prisma.models.AgentPreset.prisma", return_value=presets
    )
    rows = MagicMock(update_many=AsyncMock(return_value=0))
    rows_prisma = mocker.patch(
        "prisma.models.AgentNodeExecutionInputOutput.prisma", return_value=rows
    )

    await db.migrate_webhook_presets_to_new_version(
        "user-1", new_graph, organization_ids=frozenset({"org-a"})
    )

    assert presets.update_many.await_args.kwargs["where"]["AND"] == [
        {"organizationId": {"in": ["org-a"]}}
    ]
    assert rows.update_many.await_args.kwargs["data"] == {
        "name": library_model.node_input_mask_key(new_trigger.id)
    }
    assert preset_prisma.call_args_list[-1] == call(tx)
    assert rows_prisma.call_args_list == [call(tx)]


@pytest.mark.asyncio
async def test_an_external_save_cannot_version_a_graph_outside_its_organization(
    mocker,
):
    mocker.patch(
        "backend.api.features.library.db.writable_organization_ids",
        new=AsyncMock(return_value=frozenset({"org-a"})),
    )
    mocker.patch(
        "backend.api.features.library.db.graph_db.is_others_graph",
        new=mocker.AsyncMock(return_value=False),
    )
    mocker.patch(
        "backend.data.graph.get_graph_version_owners",
        new=AsyncMock(return_value={("test-user", "org-b")}),
    )
    # The version is built, and its credentials checked, before the save's
    # barrier; refused under it, it is never saved.
    mocker.patch(
        "backend.api.features.library.db.graph_db.make_graph_model",
        return_value=mocker.Mock(id="graph-id", is_active=False, nodes=[]),
    )
    mocker.patch(
        "backend.api.features.library.db.clear_unowned_auto_credentials",
        new=AsyncMock(),
    )
    create = mocker.patch(
        "backend.api.features.library.db.graph_db.create_graph", new=AsyncMock()
    )

    with pytest.raises(NotAuthorizedError):
        await db.update_graph_in_library(
            MagicMock(id="graph-id"), "test-user", organization_id="org-a"
        )

    create.assert_not_awaited()


@pytest.mark.asyncio
async def test_get_folder_agents_map_lists_the_library_once_however_many_folders(
    mocker,
):
    def agent(agent_id: str, folder_id: str | None) -> MagicMock:
        listed = MagicMock(id=agent_id, description=None, folder_id=folder_id)
        listed.name = f"Agent {agent_id}"
        return listed

    def page(*agents: MagicMock) -> MagicMock:
        return MagicMock(agents=list(agents), pagination=MagicMock(total_pages=2))

    list_agents = mocker.patch.object(
        db,
        "list_library_agents",
        AsyncMock(
            side_effect=[
                page(agent("a1", "folder-0"), agent("root", None)),
                page(agent("a2", "folder-0"), agent("other", "not-asked")),
            ]
        ),
    )
    folder_ids = [f"folder-{i}" for i in range(1000)]

    result = await db.get_folder_agents_map("test-user", folder_ids, "org-a")

    assert list(result) == folder_ids
    assert result["folder-0"] == [
        {"id": "a1", "name": "Agent a1", "description": None},
        {"id": "a2", "name": "Agent a2", "description": None},
    ]
    assert not any(result[folder_id] for folder_id in folder_ids[1:])
    assert [call.kwargs["page"] for call in list_agents.await_args_list] == [1, 2]
    assert {
        (c.kwargs["user_id"], c.kwargs["organization_id"], c.kwargs["sort_by"])
        for c in list_agents.await_args_list
    } == {("test-user", "org-a", library_model.LibraryAgentSort.CREATED_AT)}
    assert all("folder_id" not in c.kwargs for c in list_agents.await_args_list)
    assert all(
        c.kwargs["folder_ids"] == folder_ids for c in list_agents.await_args_list
    )


@pytest.mark.asyncio
async def test_get_folder_agents_map_stops_at_its_page_cap(mocker):
    list_agents = mocker.patch.object(
        db,
        "list_library_agents",
        AsyncMock(
            return_value=MagicMock(agents=[], pagination=MagicMock(total_pages=100))
        ),
    )

    await db.get_folder_agents_map("test-user", ["folder-0"], "org-a")

    assert list_agents.await_count == db._FOLDER_AGENTS_MAX_PAGES


@pytest.mark.asyncio
async def test_get_folder_agents_map_warns_when_the_page_cap_truncates(mocker, caplog):
    mocker.patch.object(
        db,
        "list_library_agents",
        AsyncMock(
            return_value=MagicMock(agents=[], pagination=MagicMock(total_pages=100))
        ),
    )

    with caplog.at_level(logging.WARNING, logger="backend.api.features.library.db"):
        await db.get_folder_agents_map("test-user", ["folder-0"], "org-a")

    assert len(caplog.records) == 1
    assert "cap" in caplog.records[0].getMessage()


@pytest.mark.asyncio
async def test_get_folder_agents_map_does_not_warn_when_it_finishes_within_the_cap(
    mocker, caplog
):
    mocker.patch.object(
        db,
        "list_library_agents",
        AsyncMock(
            return_value=MagicMock(agents=[], pagination=MagicMock(total_pages=1))
        ),
    )

    with caplog.at_level(logging.WARNING, logger="backend.api.features.library.db"):
        await db.get_folder_agents_map("test-user", ["folder-0"], "org-a")

    assert caplog.records == []


@pytest.mark.asyncio
async def test_list_library_agents_filters_on_folder_ids(mocker):
    mocker.patch("prisma.models.AgentGraph.prisma").return_value.find_many = (
        mocker.AsyncMock(return_value=[])
    )
    find_many = mocker.AsyncMock(return_value=[])
    library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_agent.return_value.find_many = find_many
    library_agent.return_value.count = mocker.AsyncMock(return_value=0)
    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={}),
    )

    await db.list_library_agents("test-user", folder_ids=["f1", "f2"])

    assert find_many.call_args.kwargs["where"]["folderId"] == {"in": ["f1", "f2"]}


@pytest.mark.asyncio
async def test_list_library_agents_search_escapes_like_wildcards(mocker):
    """`_` in the search term reaches Prisma's `contains` escaped exactly once,
    so it matches a literal underscore (#15660)."""
    mocker.patch("prisma.models.AgentGraph.prisma").return_value.find_many = (
        mocker.AsyncMock(return_value=[])
    )
    mock_find_many = mocker.AsyncMock(return_value=[])
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mock_find_many
    mock_library_agent.return_value.count = mocker.AsyncMock(return_value=0)
    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=mocker.AsyncMock(return_value={}),
    )

    await db.list_library_agents("test-user", search_term="send_email")

    where = mock_find_many.call_args.kwargs["where"]
    pattern = {"contains": r"send\_email", "mode": "insensitive"}
    assert where["OR"] == [
        {"name": pattern},
        {"description": pattern},
        {"AgentGraph": {"is": {"name": pattern}}},
        {"AgentGraph": {"is": {"description": pattern}}},
    ]


@pytest.mark.asyncio
async def test_list_library_agents_search_rejects_nul(mocker):
    mock_library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    mock_library_agent.return_value.find_many = mocker.AsyncMock(return_value=[])

    with pytest.raises(ValueError, match="NUL"):
        await db.list_library_agents("test-user", search_term="a\x00b")
    mock_library_agent.return_value.find_many.assert_not_called()


@pytest.mark.parametrize(("keyed", "asked"), [(False, 1), (True, 2)])
@pytest.mark.asyncio
async def test_a_new_graphs_entry_refused_on_its_key_is_asked_again_only_when_keyed(
    mocker, keyed: bool, asked: int
):
    """Another send of a keyed save can add the entry between the upsert's
    read and its insert, so the upsert is asked once more; an unkeyed save
    has no other send, and its refusal is raised at once."""
    refused = prisma.errors.UniqueViolationError(
        {"user_facing_error": {"message": "Unique constraint failed"}}
    )
    create = mocker.patch(
        "backend.api.features.library.db.create_library_agent",
        new_callable=AsyncMock,
        side_effect=refused,
    )

    with pytest.raises(prisma.errors.UniqueViolationError):
        await db._library_entry_of_new_graph(
            MagicMock(), "user-1", None, False, "org-1", "team-1", keyed=keyed
        )

    assert create.await_count == asked


@pytest.mark.asyncio(loop_scope="session")
async def test_agent_scopes_are_read_by_either_id(server: SpinTestServer):
    """An id names the user's live entries as their own id and as their graph's;
    deleted entries and another user's are left out."""
    user_id, stranger_id = str(uuid.uuid4()), str(uuid.uuid4())
    graph_id = str(uuid.uuid4())
    suffix = graph_id[:8]
    org_a, org_b, org_c, org_d = (f"org-{x}-{suffix}" for x in "abcd")
    orgs = {org_a: user_id, org_b: user_id, org_c: user_id, org_d: stranger_id}
    try:
        for owner in (user_id, stranger_id):
            # Not get_or_create_user: that provisions a personal organization
            # and team per user, which no delete here reaches.
            await prisma.models.User.prisma().create(
                data={"id": owner, "email": f"orgs-{owner}@example.com"}
            )
        # Each entry's organization, with its owner in it: an entry, as a
        # workflow, is tagged only with an organization its owner belongs to.
        for label, owner in orgs.items():
            await prisma.models.Organization.prisma().create(
                data={"id": label, "name": label, "slug": label}
            )
            await prisma.models.OrgMember.prisma().create(
                data={"orgId": label, "userId": owner}
            )
        for version in (1, 2, 3):
            await prisma.models.AgentGraph.prisma().create(
                data={
                    "organizationId": org_a,
                    "id": graph_id,
                    "version": version,
                    "userId": user_id,
                }
            )
        older, archived, deleted, theirs = [
            (
                await prisma.models.LibraryAgent.prisma().create(
                    data={
                        "userId": owner,
                        "agentGraphId": graph_id,
                        "agentGraphVersion": version,
                        "organizationId": organization_id,
                        **state,
                    }
                )
            ).id
            for version, owner, organization_id, state in (
                (1, user_id, org_a, {}),
                (2, user_id, org_b, {"isArchived": True}),
                (3, user_id, org_c, {"isDeleted": True}),
                (1, stranger_id, org_d, {}),
            )
        ]

        scopes = await db.get_library_agent_scopes_by_any_id(
            user_id, [older, archived, graph_id, deleted, theirs, "no-such-id"]
        )

        assert {
            agent_id: sorted(org for org, _ in found)
            for agent_id, found in scopes.items()
        } == {
            older: [org_a],
            archived: [org_b],
            graph_id: [org_a, org_b],
        }
    finally:
        # Both users are this test's own, so their rows go with the graph.
        owners = {"userId": {"in": [user_id, stranger_id]}}
        await prisma.models.LibraryAgent.prisma().delete_many(where=owners)
        await prisma.models.AgentGraph.prisma().delete_many(where={"id": graph_id})
        await prisma.models.User.prisma().delete_many(
            where={"id": {"in": [user_id, stranger_id]}}
        )
        await prisma.models.Organization.prisma().delete_many(
            where={"id": {"in": list(orgs)}}
        )
