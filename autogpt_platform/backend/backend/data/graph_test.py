import inspect
import json
import logging
import traceback
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch
from uuid import UUID, uuid4

import fastapi.exceptions
import prisma
import pytest
from autogpt_libs.auth.models import RequestContext
from prisma.enums import ResourceVisibility, SubmissionStatus
from prisma.models import (
    AgentGraph,
    AgentNode,
    LibraryAgent,
    Organization,
    OrgMember,
    StoreListing,
    StoreListingVersion,
    User,
)
from pytest_snapshot.plugin import Snapshot

import backend.api.features.library.db as library_db
import backend.api.features.store.model as store
from backend.api.features.graphs import routes as graphs_routes
from backend.api.features.orgs.db import get_user_default_team
from backend.api.model import CreateGraph
from backend.blocks import _all_subclasses, load_all_blocks
from backend.blocks._base import Block, BlockSchema
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.autopilot import AUTOPILOT_BLOCK_ID, AutoPilotTransport
from backend.blocks.basic import StoreValueBlock
from backend.blocks.code_executor import ExecuteCodeBlock
from backend.blocks.generic_webhook.triggers import GenericWebhookTriggerBlock
from backend.blocks.google.sheets import GoogleSheetsReadBlock
from backend.blocks.io import (
    AgentGoogleDriveFileInputBlock,
    AgentInputBlock,
    AgentOutputBlock,
)
from backend.blocks.llm import LEGACY_MODEL_MAPPINGS, AITextGeneratorBlock, LLMModel
from backend.blocks.mcp.block import MCPToolBlock
from backend.blocks.sql_query_block import SQLQueryBlock
from backend.data.dynamic_fields import parse_execution_output
from backend.data.graph import (
    SUBMITTED_TO_MARKETPLACE,
    BaseGraph,
    Graph,
    GraphModel,
    Link,
    Node,
    NodeModel,
    _tool_properties,
    clear_sub_graph_refs_owned_by,
    copy_graph,
)
from backend.data.graph import create_graph as db_create_graph
from backend.data.graph import (
    delete_graph,
    find_llm_model_fields,
    foreign_sub_graph_refs,
    fork_graph,
    get_copied_graph_ids,
    get_graph,
    get_graph_all_versions,
    get_graph_at_version,
    get_graph_settings,
    get_owned_graph_scopes,
    get_store_listed_graphs,
    graph_in_library_filter,
    is_graph_version_owner,
    is_others_graph,
    make_graph_model,
    migrate_llm_models,
    validate_graph_execution_permissions,
)
from backend.data.model import CredentialsFieldInfo, SchemaField
from backend.data.tenancy import tenancy_for_new_row
from backend.data.user import DEFAULT_USER_ID
from backend.usecases.sample import create_test_user
from backend.util.exceptions import (
    GraphNotAccessibleError,
    GraphNotInLibraryError,
    NotFoundError,
)
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer, join_test_org


@pytest.fixture(scope="session", autouse=True)
def mock_embedding_functions():
    """Mock embedding functions for all tests to avoid database/API dependencies."""
    with patch(
        "backend.api.features.store.db.ensure_embedding",
        new_callable=AsyncMock,
        return_value=True,
    ):
        yield


@pytest.fixture(autouse=True)
def _enable_google_blocks_for_auto_cred_tests(request, monkeypatch):
    # The Google Sheets / Gmail blocks auto-disable when OAuth client
    # env vars are unset — which is the case in CI. The graph validator
    # short-circuits disabled blocks at graph.py:798 before reaching the
    # auto-credentials branch we want to exercise. Flip the disable
    # flags for the ``test_auto_credentials_*`` group so the validator
    # actually runs the new anti-pattern check; other tests in this
    # file are unaffected.
    if not request.node.name.startswith("test_auto_credentials_"):
        return
    monkeypatch.setattr("backend.blocks.google.sheets.GOOGLE_SHEETS_DISABLED", False)
    monkeypatch.setattr("backend.blocks.google.gmail.GOOGLE_OAUTH_IS_CONFIGURED", True)
    monkeypatch.setattr("backend.blocks.google._auth.GOOGLE_OAUTH_IS_CONFIGURED", True)


@pytest.mark.asyncio(loop_scope="session")
async def test_graph_creation(server: SpinTestServer, snapshot: Snapshot):
    """
    Test the creation of a graph with nodes and links.

    This test ensures that:
    1. A graph can be successfully created with valid connections.
    2. The created graph has the correct structure and properties.

    Args:
        server (SpinTestServer): The test server instance.
    """
    value_block = StoreValueBlock().id
    input_block = AgentInputBlock().id

    graph = Graph(
        id="test_graph",
        name="TestGraph",
        description="Test graph",
        nodes=[
            Node(id="node_1", block_id=value_block),
            Node(id="node_2", block_id=input_block, input_default={"name": "input"}),
            Node(id="node_3", block_id=value_block),
        ],
        links=[
            Link(
                source_id="node_1",
                sink_id="node_2",
                source_name="output",
                sink_name="name",
            ),
        ],
    )
    create_graph = CreateGraph(graph=graph)
    created_graph = await server.agent_server.test_create_graph(
        create_graph, DEFAULT_USER_ID
    )

    assert UUID(created_graph.id)
    assert created_graph.name == "TestGraph"

    assert len(created_graph.nodes) == 3
    assert UUID(created_graph.nodes[0].id)
    assert UUID(created_graph.nodes[1].id)
    assert UUID(created_graph.nodes[2].id)

    nodes = created_graph.nodes
    links = created_graph.links
    assert len(links) == 1
    assert links[0].source_id != links[0].sink_id
    assert links[0].source_id in {nodes[0].id, nodes[1].id, nodes[2].id}
    assert links[0].sink_id in {nodes[0].id, nodes[1].id, nodes[2].id}

    # Create a serializable version of the graph for snapshot testing
    # Remove dynamic IDs to make snapshots reproducible
    graph_data = {
        "name": created_graph.name,
        "description": created_graph.description,
        "nodes_count": len(created_graph.nodes),
        "links_count": len(created_graph.links),
        "node_blocks": [node.block_id for node in created_graph.nodes],
        "link_structure": [
            {"source_name": link.source_name, "sink_name": link.sink_name}
            for link in created_graph.links
        ],
    }
    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(graph_data, indent=2, sort_keys=True), "grph_struct"
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_input_schema(server: SpinTestServer, snapshot: Snapshot):
    """
    Test the get_input_schema method of a created graph.

    This test ensures that:
    1. A graph can be created with a single node.
    2. The input schema of the created graph is correctly generated.
    3. The input schema contains the expected input name and node id.

    Args:
        server (SpinTestServer): The test server instance.
    """
    value_block = StoreValueBlock().id
    input_block = AgentInputBlock().id
    output_block = AgentOutputBlock().id

    graph = Graph(
        name="TestInputSchema",
        description="Test input schema",
        nodes=[
            Node(
                id="node_0_a",
                block_id=input_block,
                input_default={
                    "name": "in_key_a",
                    "title": "Key A",
                    "value": "A",
                    "advanced": True,
                },
                metadata={"id": "node_0_a"},
            ),
            Node(
                id="node_0_b",
                block_id=input_block,
                input_default={"name": "in_key_b", "advanced": True},
                metadata={"id": "node_0_b"},
            ),
            Node(id="node_1", block_id=value_block, metadata={"id": "node_1"}),
            Node(
                id="node_2",
                block_id=output_block,
                input_default={
                    "name": "out_key",
                    "description": "This is an output key",
                },
                metadata={"id": "node_2"},
            ),
        ],
        links=[
            Link(
                source_id="node_0_a",
                sink_id="node_1",
                source_name="result",
                sink_name="input",
            ),
            Link(
                source_id="node_0_b",
                sink_id="node_1",
                source_name="result",
                sink_name="input",
            ),
            Link(
                source_id="node_1",
                sink_id="node_2",
                source_name="output",
                sink_name="value",
            ),
        ],
    )

    create_graph = CreateGraph(graph=graph)
    created_graph = await server.agent_server.test_create_graph(
        create_graph, DEFAULT_USER_ID
    )

    class ExpectedOutputSchema(BlockSchema):
        # Note: Graph output schemas are dynamically generated and don't inherit
        # from BlockSchemaOutput, so we use BlockSchema as the base instead
        out_key: Any = SchemaField(
            description="This is an output key",
            title="out_key",
            advanced=False,
        )

    input_schema = created_graph.input_schema
    input_schema["title"] = "ExpectedInputSchema"
    # Both inputs are advanced, so both are optional, with or without a default.
    assert input_schema == {
        "title": "ExpectedInputSchema",
        "type": "object",
        "properties": {
            "in_key_a": {
                "advanced": True,
                "default": "A",
                "secret": False,
                "title": "Key A",
            },
            "in_key_b": {"advanced": True, "secret": False, "title": "in_key_b"},
        },
        "required": [],
    }

    # Add snapshot testing for the schemas
    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(input_schema, indent=2, sort_keys=True), "grph_in_schm"
    )

    output_schema = created_graph.output_schema
    output_schema["title"] = "ExpectedOutputSchema"
    assert output_schema == ExpectedOutputSchema.jsonschema()

    # Add snapshot testing for the output schema
    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(output_schema, indent=2, sort_keys=True), "grph_out_schm"
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_clean_graph(server: SpinTestServer):
    """
    `stripped_for_export`:
    1. Drops the entire value of any field the block schema declares as a
       `CredentialsMetaInput` (importers must wire up their own credentials).
    2. Drops the value of any field the schema marks `secret: true` via
       `SchemaField(secret=True)`.
    3. Nulls out `webhook_id`.
    4. Leaves every other field in `input_default` untouched, apart from files
       picked with an auto-credentials picker, which are nulled (see
       `test_stripped_for_export_nulls_picked_files`).
    """
    graph = Graph(
        id="test_clean_graph",
        name="Test Clean Graph",
        description="Test graph cleaning",
        nodes=[
            Node(
                block_id=AgentInputBlock().id,
                input_default={
                    "_test_id": "input_node",
                    "name": "test_input",
                    "value": "test value",
                    "description": "Test input description",
                },
            ),
            Node(
                block_id=StoreValueBlock().id,
                input_default={
                    "_test_id": "non_credentials_node",
                    "input": "normal_value",
                    "control_test_input": "should be preserved",
                    "api_key": "left_alone_now",  # pragma: allowlist secret
                    "credentials": {
                        "id": "fake-github-credentials-id",
                        "provider": "github",
                        "type": "api_key",
                    },
                },
            ),
        ],
        links=[],
    )

    create_graph = CreateGraph(graph=graph)
    created_graph = await server.agent_server.test_create_graph(
        create_graph, DEFAULT_USER_ID
    )

    cleaned_graph = await server.agent_server.test_get_graph(
        created_graph.id, created_graph.version, DEFAULT_USER_ID, for_export=True
    )

    input_node = next(
        n for n in cleaned_graph.nodes if n.input_default["_test_id"] == "input_node"
    )
    assert input_node.input_default["name"] == "test_input"
    assert input_node.input_default["value"] == "test value"
    assert input_node.input_default["description"] == "Test input description"
    assert "secret" not in input_node.input_default

    non_credentials_node = next(
        n
        for n in cleaned_graph.nodes
        if n.input_default["_test_id"] == "non_credentials_node"
    )
    assert non_credentials_node.input_default["input"] == "normal_value"
    assert (
        non_credentials_node.input_default["control_test_input"]
        == "should be preserved"
    )
    assert non_credentials_node.input_default["api_key"] == "left_alone_now"
    assert non_credentials_node.input_default["credentials"] == {
        "id": "fake-github-credentials-id",
        "provider": "github",
        "type": "api_key",
    }

    for node in cleaned_graph.nodes:
        assert node.webhook_id is None


def test_stripped_for_export_drops_declared_credentials_field():
    """A field the block schema declares as `CredentialsMetaInput` is dropped
    entirely on export, even when the rest of `input_default` is left alone."""
    node = NodeModel(
        id="n1",
        block_id=ExecuteCodeBlock().id,
        input_default={
            "credentials": {
                "id": "fake-e2b-credentials-id",
                "provider": "e2b",
                "type": "api_key",
            },
            "code": "print('hi')",
        },
        graph_id="g1",
        graph_version=1,
        webhook_id="wh-1",
    )

    stripped = node.stripped_for_export()

    assert "credentials" not in stripped.input_default
    assert stripped.input_default["code"] == "print('hi')"
    assert stripped.webhook_id is None


@pytest.mark.asyncio(loop_scope="session")
async def test_is_graph_version_owner(server: SpinTestServer):
    """A graph version is owned by the user who saved it, by no one else, and a
    missing version is owned by no one."""
    graph = Graph(
        name="Owned graph",
        description="",
        nodes=[Node(block_id=StoreValueBlock().id, input_default={})],
        links=[],
    )
    created = await server.agent_server.test_create_graph(
        CreateGraph(graph=graph), DEFAULT_USER_ID
    )
    other_user = await create_test_user(alt_user=True)

    assert await is_graph_version_owner(created.id, created.version, DEFAULT_USER_ID)
    assert not await is_graph_version_owner(created.id, created.version, other_user.id)
    assert not await is_graph_version_owner(
        created.id, created.version + 1, DEFAULT_USER_ID
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_get_owned_graph_scopes(server: SpinTestServer):
    """A graph carries the tag of the version `get_graph(version=None)` gives
    its owner: the active one, else the newest. Another user's is left out."""
    other_user = await create_test_user(alt_user=True)
    active_id, inactive_id, their_graph_id = str(uuid4()), str(uuid4()), str(uuid4())
    suffix = active_id[:8]
    # Each version's organization, with its owner in it: a graph is tagged
    # only with an organization its owner belongs to.
    orgs = {
        name: (f"{name}-{suffix}", owner)
        for name, owner in (
            ("org-active", DEFAULT_USER_ID),
            ("org-newer", DEFAULT_USER_ID),
            ("org-old", DEFAULT_USER_ID),
            ("org-newest", DEFAULT_USER_ID),
            ("org-theirs", other_user.id),
        )
    }
    try:
        for org_id, owner in orgs.values():
            await Organization.prisma().create(
                data={"id": org_id, "name": org_id, "slug": org_id}
            )
            await OrgMember.prisma().create(data={"orgId": org_id, "userId": owner})
        for graph, version, user_id, organization, is_active in (
            (active_id, 1, DEFAULT_USER_ID, "org-active", True),
            (active_id, 2, DEFAULT_USER_ID, "org-newer", False),
            (inactive_id, 1, DEFAULT_USER_ID, "org-old", False),
            (inactive_id, 2, DEFAULT_USER_ID, "org-newest", False),
            (their_graph_id, 1, other_user.id, "org-theirs", True),
        ):
            await AgentGraph.prisma().create(
                data={
                    "id": graph,
                    "version": version,
                    "userId": user_id,
                    "organizationId": orgs[organization][0],
                    "isActive": is_active,
                }
            )

        scopes = await get_owned_graph_scopes(
            DEFAULT_USER_ID, [active_id, inactive_id, their_graph_id, "no-such-graph"]
        )

        assert scopes == {
            active_id: (orgs["org-active"][0], None),
            inactive_id: (orgs["org-newest"][0], None),
        }
        for graph_id, (organization_id, _) in scopes.items():
            graph = await get_graph(graph_id, None, user_id=DEFAULT_USER_ID)
            assert graph is not None and graph.organization_id == organization_id
    finally:
        # Graphs only: both users are shared, and an active graph left on
        # DEFAULT_USER_ID is one a later test reads as its own.
        await AgentGraph.prisma().delete_many(
            where={"id": {"in": [active_id, inactive_id, their_graph_id]}}
        )
        await Organization.prisma().delete_many(
            where={"id": {"in": [org_id for org_id, _ in orgs.values()]}}
        )


@pytest.mark.asyncio(loop_scope="session")
async def test_access_store_listing_graph(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    """
    Test the access of a store listing graph, and that a reader who doesn't
    own it doesn't get the file the publisher picked [SECRT-1772].
    """
    # Google blocks disable themselves without an OAuth client, as in CI.
    monkeypatch.setattr("backend.blocks.google.sheets.GOOGLE_SHEETS_DISABLED", False)
    graph = Graph(
        id="test_clean_graph",
        name="Test Clean Graph",
        description="Test graph cleaning",
        nodes=[
            Node(
                id="input_node",
                block_id=AgentInputBlock().id,
                input_default={
                    "name": "test_input",
                    "value": "test value",
                    "description": "Test input description",
                },
            ),
            _sheets_node("sheets_node", _picked_file("publisher-cred")),
        ],
        links=[],
    )

    # Create graph and get model. The publisher owns the picked file's
    # credential, so the save keeps it.
    create_graph = CreateGraph(graph=graph)
    with patch(
        "backend.integrations.webhooks.graph_lifecycle_hooks.credentials_manager.store.get_all_creds",
        new=AsyncMock(return_value=[MagicMock(id="publisher-cred")]),
    ):
        created_graph = await server.agent_server.test_create_graph(
            create_graph, DEFAULT_USER_ID
        )

    # Ensure the default user has a Profile (required for store submissions)
    existing_profile = await prisma.models.Profile.prisma().find_first(
        where={"userId": DEFAULT_USER_ID}
    )
    if not existing_profile:
        await prisma.models.Profile.prisma().create(
            data=prisma.types.ProfileCreateInput(
                userId=DEFAULT_USER_ID,
                name="Default User",
                username=f"default-user-{DEFAULT_USER_ID[:8]}",
                description="Default test user profile",
                links=[],
            )
        )

    store_submission_request = store.StoreSubmissionRequest(
        graph_id=created_graph.id,
        graph_version=created_graph.version,
        slug=created_graph.id,
        name="Test name",
        sub_heading="Test sub heading",
        video_url=None,
        image_urls=[],
        description="Test description",
        categories=["operations"],
    )

    # First we check the graph can not be accessed by a different user
    other_user = await create_test_user(alt_user=True)
    with pytest.raises(fastapi.exceptions.HTTPException) as exc_info:
        await server.agent_server.test_get_graph(
            created_graph.id,
            created_graph.version,
            other_user.id,
        )
    assert exc_info.value.status_code == 404
    assert "Workflow" in str(exc_info.value.detail)

    # Now we create a store listing
    store_listing = await server.agent_server.test_create_store_listing(
        store_submission_request, DEFAULT_USER_ID
    )

    if isinstance(store_listing, fastapi.responses.JSONResponse):
        assert False, "Failed to create store listing"

    slv_id = (
        store_listing.listing_version_id
        if store_listing.listing_version_id is not None
        else None
    )

    assert slv_id is not None

    await server.agent_server.test_review_store_listing(
        store.ReviewSubmissionRequest(
            store_listing_version_id=slv_id,
            is_approved=True,
            comments="Test comments",
        ),
        user_id=other_user.id,
    )

    # An approved listing on its own grants nothing: without a library entry
    # the non-owner still can't read the graph.
    with pytest.raises(fastapi.exceptions.HTTPException) as exc_info:
        await server.agent_server.test_get_graph(
            created_graph.id, created_graph.version, other_user.id
        )
    assert exc_info.value.status_code == 404

    # Adding it to their library is what unlocks it — and the install itself
    # has to work without prior access to the graph.
    await library_db.add_store_agent_to_library(
        store_listing_version_id=slv_id, user_id=other_user.id
    )
    got_graph = await server.agent_server.test_get_graph(
        created_graph.id, created_graph.version, other_user.id
    )
    assert got_graph is not None

    # The reader gets the graph without the publisher's picked file or the
    # credentials embedded in it; the publisher still has it.
    owner_graph = await server.agent_server.test_get_graph(
        created_graph.id, created_graph.version, DEFAULT_USER_ID
    )
    sheets_block_id = GoogleSheetsReadBlock().id
    [reader_sheets] = [n for n in got_graph.nodes if n.block_id == sheets_block_id]
    [owner_sheets] = [n for n in owner_graph.nodes if n.block_id == sheets_block_id]
    assert reader_sheets.input_default["spreadsheet"] is None
    assert owner_sheets.input_default["spreadsheet"] == _picked_file("publisher-cred")


# ============================================================================
# Tests for Optional Credentials Feature
# ============================================================================


def test_node_credentials_optional_default():
    """Test that credentials_optional defaults to False when not set in metadata."""
    node = Node(
        id="test_node",
        block_id=StoreValueBlock().id,
        input_default={},
        metadata={},
    )
    assert node.credentials_optional is False


def test_node_credentials_optional_true():
    """Test that credentials_optional returns True when explicitly set."""
    node = Node(
        id="test_node",
        block_id=StoreValueBlock().id,
        input_default={},
        metadata={"credentials_optional": True},
    )
    assert node.credentials_optional is True


def test_node_credentials_optional_false():
    """Test that credentials_optional returns False when explicitly set to False."""
    node = Node(
        id="test_node",
        block_id=StoreValueBlock().id,
        input_default={},
        metadata={"credentials_optional": False},
    )
    assert node.credentials_optional is False


def test_node_credentials_optional_with_other_metadata():
    """Test that credentials_optional works correctly with other metadata present."""
    node = Node(
        id="test_node",
        block_id=StoreValueBlock().id,
        input_default={},
        metadata={
            "position": {"x": 100, "y": 200},
            "customized_name": "My Custom Node",
            "credentials_optional": True,
        },
    )
    assert node.credentials_optional is True
    assert node.metadata["position"] == {"x": 100, "y": 200}
    assert node.metadata["customized_name"] == "My Custom Node"


# ============================================================================
# Tests for CredentialsFieldInfo.combine() field propagation
def test_combine_preserves_is_auto_credential_flag():
    """
    CredentialsFieldInfo.combine() must propagate is_auto_credential and
    input_field_name to the combined result. Regression test for reviewer
    finding that combine() dropped these fields.
    """
    from backend.data.model import CredentialsFieldInfo

    auto_field = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["google"],
            "credentials_types": ["oauth2"],
            "credentials_scopes": ["drive.readonly"],
            "is_auto_credential": True,
            "input_field_name": "spreadsheet",
        },
        by_alias=True,
    )

    # combine() takes *args of (field_info, key) tuples
    combined = CredentialsFieldInfo.combine(
        (auto_field, ("node-1", "credentials")),
        (auto_field, ("node-2", "credentials")),
    )

    assert len(combined) == 1
    group_key = next(iter(combined))
    combined_info, combined_keys = combined[group_key]

    assert combined_info.is_auto_credential is True
    assert combined_info.input_field_name == "spreadsheet"
    assert combined_keys == {("node-1", "credentials"), ("node-2", "credentials")}


def test_combine_preserves_regular_credential_defaults():
    """Regular credentials should have is_auto_credential=False after combine()."""
    from backend.data.model import CredentialsFieldInfo

    regular_field = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["github"],
            "credentials_types": ["api_key"],
            "is_auto_credential": False,
        },
        by_alias=True,
    )

    combined = CredentialsFieldInfo.combine(
        (regular_field, ("node-1", "credentials")),
    )

    group_key = next(iter(combined))
    combined_info, _ = combined[group_key]

    assert combined_info.is_auto_credential is False
    assert combined_info.input_field_name is None


# ============================================================================
# Tests for picker-selected file credentials (SECRT-1772)


def _picked_file(credentials_id: Any) -> dict[str, Any]:
    return {
        "_credentials_id": credentials_id,
        "id": "file-123",
        "name": "test.xlsx",
        "mimeType": "application/vnd.google-apps.spreadsheet",
    }


def _sheets_node(node_id: str, spreadsheet: Any) -> Node:
    return Node(
        id=node_id,
        block_id=GoogleSheetsReadBlock().id,
        input_default={"spreadsheet": spreadsheet, "range": "A1"},
    )


def _graph_of(*nodes: Node, sub_graph_nodes: list[Node] | None = None) -> GraphModel:
    sub_graphs = []
    if sub_graph_nodes:
        sub_graphs.append(
            BaseGraph(
                id="sub-graph", name="Sub", description="Sub", nodes=sub_graph_nodes
            )
        )
    graph = Graph(
        id="test-graph",
        name="Test",
        description="Test",
        nodes=list(nodes),
        sub_graphs=sub_graphs,
    )
    return make_graph_model(graph, user_id="test-user")


def test_reassign_ids_keeps_picked_files():
    """
    [SECRT-1772] Creating and updating a graph both go through reassign_ids,
    which used to null every picker-selected input. Saving your own agent
    kept the range but dropped the Drive file you had just picked.
    """
    graph = _graph_of(_sheets_node("node-1", _picked_file("own-cred")))

    graph.reassign_ids(user_id="test-user", reassign_graph_id=True)

    assert graph.nodes[0].input_default == {
        "spreadsheet": _picked_file("own-cred"),
        "range": "A1",
    }


def test_stripped_for_export_nulls_picked_files():
    """
    [SECRT-1772] Exports, marketplace downloads, forks and copies never carry
    a picked file: it names the owner's file and embeds their credentials. The
    field is nulled, as a fork's always was, and other inputs are untouched,
    including a plain dict that happens to hold a `_credentials_id` key.
    """
    data = {"_credentials_id": "cred-2", "note": "plain data"}
    graph = _graph_of(
        _sheets_node("node-1", _picked_file("cred-1")),
        Node(id="node-2", block_id=StoreValueBlock().id, input_default={"data": data}),
    )

    sheets, store_value = (node.stripped_for_export() for node in graph.nodes)

    assert sheets.input_default == {"spreadsheet": None, "range": "A1"}
    assert store_value.input_default == {"data": data}
    assert graph.nodes[0].input_default["spreadsheet"] == _picked_file("cred-1")


def test_clear_auto_credentials_keeps_only_listed_ids():
    """
    A save keeps files picked with the saving user's own credentials and
    clears the rest, sub-graphs included, along with malformed IDs a raw API
    caller could send. Inputs that aren't pickers are never touched.
    """
    data = {"_credentials_id": "someone-elses-cred"}
    graph = _graph_of(
        _sheets_node("own", _picked_file("own-cred")),
        _sheets_node("foreign", _picked_file("someone-elses-cred")),
        _sheets_node("empty", _picked_file("")),
        _sheets_node("missing", _picked_file(None)),
        _sheets_node("malformed", _picked_file({"id": "own-cred"})),
        Node(id="data", block_id=StoreValueBlock().id, input_default={"data": data}),
        sub_graph_nodes=[_sheets_node("sub", _picked_file("someone-elses-cred"))],
    )

    cleared = graph.clear_auto_credentials(keep_ids={"own-cred"})

    assert [node.id for node, _, _ in cleared] == [
        "foreign",
        "empty",
        "missing",
        "malformed",
        "sub",
    ]
    spreadsheets = {
        node.id: node.input_default["spreadsheet"]
        for node in [*graph.nodes, *graph.sub_graphs[0].nodes]
        if node.block_id == GoogleSheetsReadBlock().id
    }
    assert spreadsheets == {
        "own": _picked_file("own-cred"),
        "foreign": None,
        "empty": None,
        "missing": None,
        "malformed": None,
        "sub": None,
    }
    assert graph.nodes[5].input_default == {"data": data}


def test_picked_files_of_a_removed_block_are_still_found():
    """
    A node whose block was removed has no schema to say which inputs are
    pickers, so any value embedding a `_credentials_id` counts as a picked
    file: exports strip it and a save keeps it only for its owner.
    """
    # Built as a stored graph is loaded: a save refuses a block that is gone.
    graph = GraphModel(
        id="test-graph",
        name="Test",
        description="Test",
        user_id="test-user",
        created_at=datetime.now(timezone.utc),
        nodes=[
            NodeModel(
                id="gone",
                block_id="00000000-0000-0000-0000-0000000dead00",
                input_default={"file": _picked_file("cred-1"), "note": "plain"},
                graph_id="test-graph",
                graph_version=1,
            )
        ],
    )

    stripped = graph.nodes[0].stripped_for_export()
    cleared = graph.clear_auto_credentials(keep_ids={"own-cred"})

    assert stripped.input_default == {"file": None, "note": "plain"}
    assert [(n.id, field_name) for n, field_name, _ in cleared] == [("gone", "file")]
    assert graph.nodes[0].input_default == {"file": None, "note": "plain"}


@pytest.mark.parametrize("in_sub_graph", [False, True])
def test_a_save_naming_a_missing_block_is_refused_before_its_nodes_are_read(
    in_sub_graph: bool, caplog: pytest.LogCaptureFixture
):
    missing = Node(id="missing", block_id="00000000-0000-0000-0000-0000000dead00")

    with pytest.raises(ValueError, match="Invalid block .* for node #missing"):
        if in_sub_graph:
            _graph_of(sub_graph_nodes=[missing])
        else:
            _graph_of(missing)

    assert "does not exist for Node" not in caplog.text


def test_nodes_read_one_shared_block_and_run_their_own():
    first, second = (
        Node(id=node_id, block_id=StoreValueBlock().id) for node_id in ("a", "b")
    )

    assert first.block is second.block
    assert first.new_block() is not first.block
    assert first.new_block() is not first.new_block()


def _sub_agent_node(user_id: str) -> Node:
    return Node(
        id="sub-agent",
        block_id=AgentExecutorBlock().id,
        input_default={
            "user_id": user_id,
            "graph_id": "child-graph",
            "graph_version": 1,
            "inputs": {},
            "input_schema": {},
            "output_schema": {},
        },
    )


def test_stripped_for_export_blanks_a_sub_agent_nodes_user_id():
    """A sub-agent node holds the id of the account that saved the graph. An
    export blanks it, and the copy still works: saving it stamps the id of
    whoever saves it."""
    graph = _graph_of(_sub_agent_node("owner-user"))

    exported = graph.nodes[0].stripped_for_export()

    assert exported.input_default["user_id"] == ""
    assert exported.input_default["graph_id"] == "child-graph"
    assert graph.nodes[0].input_default["user_id"] == "owner-user"

    copy = _graph_of(
        Node(
            id="sub-agent",
            block_id=exported.block_id,
            input_default=exported.input_default,
        )
    )
    copy.reassign_ids(user_id="importer", reassign_graph_id=True)
    assert copy.nodes[0].input_default["user_id"] == "importer"


def test_shared_copy_strips_every_node_and_names_no_owner():
    """What someone who doesn't own a graph is shown: every node, sub-graphs'
    included, stripped as an export strips it, and no owner. The graph it was
    copied from is untouched, and the run form built from it is the same."""
    trigger = Node(
        id="trigger",
        block_id=GenericWebhookTriggerBlock().id,
        input_default={"secret_token": "owner-token", "constants": {"k": "v"}},
    )
    code = Node(
        id="code",
        block_id=ExecuteCodeBlock().id,
        input_default={
            "credentials": {"id": "owner-e2b", "provider": "e2b", "type": "api_key"},
            "code": "print('hi')",
        },
    )
    sql = Node(
        id="sql",
        block_id=SQLQueryBlock().id,
        input_default={"host": "db.internal", "database": "app", "query": "select 1"},
    )
    graph = _graph_of(
        trigger, code, _sub_agent_node("test-user"), sub_graph_nodes=[sql]
    )
    graph.organization_id, graph.team_id = "owner-org", "owner-team"
    graph.nodes[0].webhook_id = "owner-webhook"

    shared = graph.shared_copy()

    assert (shared.user_id, shared.organization_id, shared.team_id) == ("", None, None)
    assert [node.webhook_id for node in shared.nodes] == [None, None, None]
    assert shared.nodes[0].input_default == {"constants": {"k": "v"}}
    assert shared.nodes[1].input_default == {"code": "print('hi')"}
    assert shared.nodes[2].input_default["user_id"] == ""
    assert shared.sub_graphs[0].nodes[0].input_default == {
        "database": "app",
        "query": "select 1",
    }

    assert graph.user_id == "test-user"
    assert graph.nodes[0].webhook_id == "owner-webhook"
    assert graph.nodes[0].input_default["secret_token"] == "owner-token"
    assert graph.sub_graphs[0].nodes[0].input_default["host"] == "db.internal"

    assert shared.input_schema == graph.input_schema
    assert shared.credentials_input_schema == graph.credentials_input_schema
    assert shared.trigger_setup_info == graph.trigger_setup_info


def test_only_known_block_fields_are_marked_secret():
    """Guard on what `stripped_for_export` strips. It finds secret inputs by
    the `secret` flag in the block's current schema, so a value saved under a
    field (or block) that has since been renamed or removed is no longer
    recognised, and exports and shared copies would carry it. Before removing
    or renaming one of these, scrub the stored values with a data migration;
    a newly added one only needs adding here.

    Every block class counts, including those this environment leaves out of
    `load_all_blocks()` because their provider isn't configured."""
    load_all_blocks()  # imports every block module
    block_classes = {
        block_cls
        for block_cls in _all_subclasses(Block)
        if block_cls.__module__.startswith("backend.blocks.")
        and not block_cls.__name__.endswith("Base")
    }

    secret_fields = set()
    construction_failures: list[str] = []
    for block_cls in block_classes:
        try:
            block = block_cls()
        except Exception as e:
            # Never skip silently: an excluded block is one this guard did not
            # actually check.
            construction_failures.append(f"{block_cls.__name__}: {e!r}")
            continue
        properties = block.input_schema.jsonschema().get("properties", {})
        for name, field_schema in properties.items():
            if isinstance(field_schema, dict) and field_schema.get("secret") is True:
                secret_fields.add((block.name, name))

    assert not construction_failures, (
        "blocks failed to construct, so they were not covered by this guard: "
        + "; ".join(construction_failures)
    )
    assert secret_fields == {
        ("AllQuietIncidentTriggerBlock", "signing_secret"),
        ("AutoPilotBlock", "codex_credentials"),
        ("ExaSearchMonitorTriggerBlock", "webhook_secret"),
        ("GenericWebhookTriggerBlock", "secret_token"),
        ("PublishToMediumBlock", "author_id"),
        ("SQLQueryBlock", "host"),
    }


def _sheets_graph_row(owner_id: str) -> AgentGraph:
    return AgentGraph(
        id="g-1",
        version=1,
        name="Sheets",
        description="",
        userId=owner_id,
        ownerType="USER",
        isActive=True,
        createdAt=datetime.now(timezone.utc),
        visibility=ResourceVisibility.PRIVATE,
        organizationId="org-1",
        Nodes=[
            AgentNode(
                id="node-1",
                agentBlockId=GoogleSheetsReadBlock().id,
                agentGraphId="g-1",
                agentGraphVersion=1,
                constantInput=json.dumps(
                    {"spreadsheet": _picked_file("owner-cred"), "range": "A1"}
                ),
                metadata="{}",
            )
        ],
    )


def test_an_agent_file_input_default_counts_as_a_picked_file():
    """
    The default file of an agent's Google Drive file input embeds the
    credentials it was picked with, like a picker field. Its block declares
    the picker only per node, so the input is recognised by its type: exports
    strip it and a save keeps it only for its owner.
    """
    graph = _graph_of()
    # Added after make_graph_model, which computes the input schema; that
    # can't yet handle a Drive input with a default file.
    graph.nodes.append(
        NodeModel(
            id="file-input",
            graph_id=graph.id,
            graph_version=graph.version,
            block_id=AgentGoogleDriveFileInputBlock().id,
            input_default={"name": "file", "value": _picked_file("owner-cred")},
        )
    )
    [node] = graph.nodes

    assert node.stripped_for_export().input_default["value"] is None
    graph.clear_auto_credentials(keep_ids={"owner-cred"})
    assert node.input_default["value"] == _picked_file("owner-cred")
    graph.clear_auto_credentials()
    assert node.input_default["value"] is None


@pytest.mark.asyncio
async def test_get_graph_all_versions_clears_picked_files_for_anyone_but_the_owner(
    mocker,
):
    """[SECRT-1772] A teammate reading a graph's version history through org
    visibility gets the owner's picked files cleared, as `get_graph` does."""
    graph_client = AsyncMock()
    graph_client.find_many.side_effect = lambda **_: [_sheets_graph_row("owner")]
    mocker.patch.object(prisma.models.AgentGraph, "prisma", return_value=graph_client)
    mocker.patch(
        "backend.data.graph.get_user_team_ids", AsyncMock(return_value=["team-a"])
    )

    [teammate_view] = await get_graph_all_versions(
        "g-1", "teammate", organization_id="org-1"
    )
    [owner_view] = await get_graph_all_versions("g-1", "owner", organization_id="org-1")

    assert teammate_view.nodes[0].input_default["spreadsheet"] is None
    assert owner_view.nodes[0].input_default["spreadsheet"] == _picked_file(
        "owner-cred"
    )


@pytest.mark.asyncio
async def test_get_store_listed_graphs_never_carries_picked_files(mocker):
    """A public read: the publisher's picked files aren't part of it."""
    listing = MagicMock(agentGraphId="g-1", AgentGraph=_sheets_graph_row("owner"))
    listing_client = AsyncMock()
    listing_client.find_many.return_value = [listing]
    mocker.patch.object(
        prisma.models.StoreListingVersion, "prisma", return_value=listing_client
    )

    graphs = await get_store_listed_graphs(["g-1"])

    assert graphs["g-1"].nodes[0].input_default["spreadsheet"] is None


@pytest.mark.asyncio
async def test_get_graph_clears_picked_files_for_anyone_but_the_owner(mocker):
    """
    [SECRT-1772] Only the owner sees the files they picked and the credentials
    embedded in them. A teammate opening the graph through org visibility gets
    them cleared, like a marketplace reader does.
    """
    graph_client = AsyncMock()
    graph_client.find_first.side_effect = lambda **_: _sheets_graph_row("owner")
    mocker.patch.object(prisma.models.AgentGraph, "prisma", return_value=graph_client)
    mocker.patch(
        "backend.data.graph.get_user_team_ids", AsyncMock(return_value=["team-a"])
    )

    teammate_view = await get_graph(
        "g-1", None, user_id="teammate", organization_id="org-1"
    )
    owner_view = await get_graph("g-1", None, user_id="owner", organization_id="org-1")

    assert teammate_view is not None and owner_view is not None
    assert teammate_view.nodes[0].input_default == {"spreadsheet": None, "range": "A1"}
    assert owner_view.nodes[0].input_default["spreadsheet"] == _picked_file(
        "owner-cred"
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_fork_graph_clears_picked_files(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    """
    [SECRT-1772] A fork never keeps the files picked in the original: it reads
    the original through `for_export`, whose stripping nulls them.
    """
    # Google blocks disable themselves without an OAuth client, as in CI.
    monkeypatch.setattr("backend.blocks.google.sheets.GOOGLE_SHEETS_DISABLED", False)
    graph = Graph(
        id="test_fork_picked_file",
        name="Fork picked file",
        description="",
        nodes=[_sheets_node("sheets_node", _picked_file("owner-cred"))],
    )
    with patch(
        "backend.integrations.webhooks.graph_lifecycle_hooks.credentials_manager.store.get_all_creds",
        new=AsyncMock(return_value=[MagicMock(id="owner-cred")]),
    ):
        created = await server.agent_server.test_create_graph(
            CreateGraph(graph=graph), DEFAULT_USER_ID
        )

    forked = await fork_graph(created.id, created.version, DEFAULT_USER_ID)
    try:
        original = await get_graph(created.id, created.version, DEFAULT_USER_ID)
        assert original is not None
        assert original.nodes[0].input_default["spreadsheet"] == _picked_file(
            "owner-cred"
        )
        assert forked.nodes[0].input_default["spreadsheet"] is None
    finally:
        await delete_graph(forked.id, user_id=DEFAULT_USER_ID)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_duplicate_saved_again_in_the_builder_is_still_a_copy(
    server: SpinTestServer,
):
    original = await server.agent_server.test_create_graph(
        CreateGraph(graph=_value_to_output_graph({"name": "greeting"})),
        DEFAULT_USER_ID,
    )
    entry = await library_db.get_library_agent_by_graph_id(DEFAULT_USER_ID, original.id)
    assert entry is not None
    # Duplicated in the org and team the workflow is saved in.
    duplicate = await library_db.fork_library_agent(
        entry.id,
        DEFAULT_USER_ID,
        organization_id=entry.organization_id,
        team_id=entry.team_id,
    )
    copy = await get_graph(duplicate.graph_id, None, DEFAULT_USER_ID)
    assert copy is not None
    value_node, output_node = sorted(
        copy.nodes, key=lambda node: node.block_id != StoreValueBlock().id
    )
    # The builder sends the graph back without ``forked_from_id``.
    edited = _value_to_output_graph({"name": "hello"}, value_node.id, output_node.id)
    edited.id = copy.id
    await graphs_routes.update_graph(
        copy.id,
        edited,
        DEFAULT_USER_ID,
        await _owner_context(DEFAULT_USER_ID),
        target_team_id=None,
    )
    latest = await get_graph(copy.id, None, DEFAULT_USER_ID)
    assert latest is not None and latest.version > copy.version
    assert latest.forked_from_id is None

    assert await get_copied_graph_ids([original.id, copy.id]) == [copy.id]


@pytest.mark.parametrize("copy_with", [fork_graph, copy_graph], ids=["dup", "copy"])
@pytest.mark.asyncio(loop_scope="session")
async def test_a_sub_workflow_copied_with_its_workflow_is_a_copy(
    server: SpinTestServer, copy_with: Callable[..., Awaitable[GraphModel]]
):
    owner = await create_test_user()
    workflow = await _workflow_with_a_sub_workflow(owner.id)

    copy = await copy_with(workflow.id, workflow.version, owner.id)

    [sub_copy] = copy.sub_graphs
    copies = await get_copied_graph_ids([copy.id, sub_copy.id])
    assert set(copies) == {copy.id, sub_copy.id}


@pytest.mark.asyncio(loop_scope="session")
async def test_a_sub_workflow_saved_with_another_users_workflow_is_a_copy(
    server: SpinTestServer,
):
    owner = await create_test_user()
    other = await create_test_user(alt_user=True)
    workflow = await _workflow_with_a_sub_workflow(owner.id)
    await _in_library_from_the_marketplace(workflow, other.id)
    stored = await get_graph(
        workflow.id, workflow.version, owner.id, include_subgraphs=True
    )
    assert stored is not None and len(stored.sub_graphs) == 1
    unrelated = await db_create_graph(_graph("Not a sub-workflow"), owner.id)
    sent = Graph.model_validate(stored.model_dump())
    sent.sub_graphs += [
        BaseGraph(
            id=unrelated.id,
            version=unrelated.version,
            name="Sent along",
            description="",
        ),
        BaseGraph(name="Never stored", description=""),
    ]

    copy, _ = await library_db.fork_graph_in_library(
        sent, other.id, forked_from_version=workflow.version
    )

    [sub_copy_id] = [
        node.input_default["graph_id"]
        for node in copy.nodes
        if node.block_id == AgentExecutorBlock().id
    ]
    copies = await get_copied_graph_ids([copy.id, sub_copy_id])
    assert set(copies) == {copy.id, sub_copy_id}
    assert not await AgentGraph.prisma().find_many(where={"forkedFromId": unrelated.id})


async def _workflow_with_a_sub_workflow(user_id: str) -> GraphModel:
    child = await db_create_graph(
        _value_to_output_graph({"name": "greeting"}, str(uuid4()), str(uuid4())),
        user_id,
    )
    return await db_create_graph(
        Graph(
            name=f"Calls a sub-workflow {uuid4()}",
            description="",
            nodes=[
                Node(
                    block_id=AgentExecutorBlock().id,
                    input_default={
                        "user_id": user_id,
                        "graph_id": child.id,
                        "graph_version": child.version,
                        "inputs": {},
                        "input_schema": child.input_schema,
                        "output_schema": child.output_schema,
                    },
                )
            ],
        ),
        user_id,
    )


async def _in_library_from_the_marketplace(graph: GraphModel, user_id: str) -> None:
    """*graph* listed from the workspace it was saved in, and added to
    *user_id*'s library as an entry with no org, which a read naming none
    finds."""
    listing = await StoreListing.prisma().create(
        data={
            "slug": f"sub-workflow-{uuid4()}",
            "agentGraphId": graph.id,
            "owningUserId": graph.user_id,
            "owningOrgId": graph.organization_id,
            "hasApprovedVersion": True,
        }
    )
    await StoreListingVersion.prisma().create(
        data={
            "storeListingId": listing.id,
            "version": 1,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": graph.organization_id,
            "teamId": graph.team_id,
            "name": graph.name,
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
        }
    )
    # In the user's own library: their personal organization's default team.
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    await LibraryAgent.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
        }
    )


def _value_to_output_graph(
    output_input: dict[str, Any], value_id: str = "value", output_id: str = "output"
) -> Graph:
    return Graph(
        name=f"Value to output {uuid4()}",
        description="",
        nodes=[
            Node(
                id=value_id,
                block_id=StoreValueBlock().id,
                input_default={"input": "hi"},
            ),
            Node(
                id=output_id, block_id=AgentOutputBlock().id, input_default=output_input
            ),
        ],
        links=[
            Link(
                source_id=value_id,
                sink_id=output_id,
                source_name="output",
                sink_name="value",
            )
        ],
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_saving_an_unnamed_output_names_the_field_and_saves_nothing(
    server: SpinTestServer,
):
    """
    Saving an Agent Output whose required Name is empty answered with a raw
    "'Input' object has no attribute 'name'". The caller now hears which field
    is missing on which of the nodes it sent, and nothing is written.
    """
    graph = _value_to_output_graph({})

    with pytest.raises(fastapi.exceptions.HTTPException) as refused:
        await server.agent_server.test_create_graph(
            CreateGraph(graph=graph), DEFAULT_USER_ID
        )

    assert refused.value.status_code == 400
    assert refused.value.detail == {
        "type": "validation_error",
        "message": "Agent Output › Name: This field is required",
        "node_errors": {"output": {"name": "This field is required"}},
    }
    assert await AgentGraph.prisma().find_first(where={"name": graph.name}) is None

    graph.nodes[1].input_default["name"] = "greeting"
    saved = await server.agent_server.test_create_graph(
        CreateGraph(graph=graph), DEFAULT_USER_ID
    )
    assert list(saved.output_schema["properties"]) == ["greeting"]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_edit_that_unnames_an_output_keeps_the_saved_version(
    server: SpinTestServer,
):
    created = await server.agent_server.test_create_graph(
        CreateGraph(graph=_value_to_output_graph({"name": "greeting"})),
        DEFAULT_USER_ID,
    )
    value_node, output_node = sorted(
        created.nodes, key=lambda node: node.block_id != StoreValueBlock().id
    )
    # The builder sends back the node ids it loaded.
    edited = _value_to_output_graph({}, value_node.id, output_node.id)
    edited.id = created.id

    with pytest.raises(fastapi.exceptions.HTTPException) as refused:
        await graphs_routes.update_graph(
            created.id,
            edited,
            DEFAULT_USER_ID,
            await _owner_context(DEFAULT_USER_ID),
            target_team_id=None,
        )

    assert refused.value.status_code == 400
    assert refused.value.detail["node_errors"] == {
        output_node.id: {"name": "This field is required"}
    }
    versions = await get_graph_all_versions(created.id, user_id=DEFAULT_USER_ID)
    assert [version.version for version in versions] == [created.version]


@pytest.mark.asyncio(loop_scope="session")
async def test_every_version_sharing_a_failing_sub_graph_names_the_same_cause(
    server: SpinTestServer,
):
    # The versions share one sub-graph model, so only the first walks it. The
    # rest read what that walk left behind, and must be told what it was: a
    # refusal naming nothing is not actionable for whoever has to fix it.
    sub_graph = await db_create_graph(
        Graph(
            name="Sub",
            description="",
            nodes=[
                Node(
                    block_id=AITextGeneratorBlock().id,
                    input_default={"prompt": "Hi", "model": "no-such-model"},
                )
            ],
        ),
        DEFAULT_USER_ID,
    )
    parent_id = str(uuid4())
    for _ in range(3):
        await db_create_graph(
            Graph(
                id=parent_id,
                name="Parent",
                description="",
                nodes=[
                    Node(
                        block_id=AgentExecutorBlock().id,
                        input_default={
                            "user_id": DEFAULT_USER_ID,
                            "graph_id": sub_graph.id,
                            "graph_version": sub_graph.version,
                            "inputs": {},
                            "input_schema": {},
                            "output_schema": {},
                        },
                    )
                ],
            ),
            DEFAULT_USER_ID,
        )

    versions = await get_graph_all_versions(
        parent_id, user_id=DEFAULT_USER_ID, include_subgraphs=True
    )

    assert len(versions) == 3
    depths = []
    for version in versions:
        with pytest.raises(ValueError, match="no-such-model") as raised:
            version.credentials_input_schema
        depths.append(len(traceback.extract_tb(raised.value.__traceback__)))

    # The first version walks the sub-graph; the rest are told what it raised.
    # Those retellings cost the same each time: raising one remembered instance
    # again appends a frame to its traceback, so sharing it across a long
    # version list would grow the traceback with the list.
    assert depths[2] == depths[1]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_version_list_converts_and_strips_a_sub_graph_its_versions_share_once(
    server: SpinTestServer, mocker
):
    sub_graph = await db_create_graph(
        Graph(name="Sub", description="", nodes=[Node(block_id=StoreValueBlock().id)]),
        DEFAULT_USER_ID,
    )
    parent_id = str(uuid4())
    for _ in range(3):
        await db_create_graph(
            Graph(
                id=parent_id,
                name="Parent",
                description="",
                nodes=[
                    Node(
                        block_id=AgentExecutorBlock().id,
                        input_default={
                            "user_id": DEFAULT_USER_ID,
                            "graph_id": sub_graph.id,
                            "graph_version": sub_graph.version,
                            "inputs": {},
                            "input_schema": {},
                            "output_schema": {},
                        },
                    )
                ],
            ),
            DEFAULT_USER_ID,
        )
    node_from_db = mocker.spy(NodeModel, "from_db")

    versions = await get_graph_all_versions(
        parent_id, user_id=DEFAULT_USER_ID, include_subgraphs=True
    )

    assert len(versions) == 3
    assert node_from_db.call_count == 3 + 1
    assert len({id(version.sub_graphs[0]) for version in versions}) == 1
    schemas = [version.credentials_input_schema for version in versions]
    stripped_sub_graphs: dict[int, BaseGraph] = {}
    copies = [version.shared_copy(stripped_sub_graphs) for version in versions]
    assert len({id(copy.sub_graphs[0]) for copy in copies}) == 1
    # What the owner's view derived from the unstripped nodes stays with it.
    memo = copies[0].sub_graphs[0]._shared_memo
    assert memo is not None and memo.credentials_inputs is None
    assert [copy.credentials_input_schema for copy in copies] == schemas


@pytest.mark.asyncio(loop_scope="session")
async def test_get_graph_at_version_reads_the_version_asked_for(
    server: SpinTestServer,
):
    created = await server.agent_server.test_create_graph(
        CreateGraph(graph=_value_to_output_graph({"name": "first"})),
        DEFAULT_USER_ID,
    )
    value_node, output_node = sorted(
        created.nodes, key=lambda node: node.block_id != StoreValueBlock().id
    )
    edited = _value_to_output_graph({"name": "second"}, value_node.id, output_node.id)
    edited.id = created.id
    await graphs_routes.update_graph(
        created.id,
        edited,
        DEFAULT_USER_ID,
        await _owner_context(DEFAULT_USER_ID),
        target_team_id=None,
    )
    versions = sorted(
        v.version
        for v in await get_graph_all_versions(created.id, user_id=DEFAULT_USER_ID)
    )
    assert len(versions) == 2

    read = [await get_graph_at_version(created.id, v, client=None) for v in versions]

    assert [(g.version, list(g.output_schema["properties"])) for g in read if g] == [
        (versions[0], ["first"]),
        (versions[1], ["second"]),
    ]


async def _owner_context(user_id: str) -> RequestContext:
    """The owner's personal organization, at its home, where the test server
    creates their graphs."""
    org_id, _ = await get_user_default_team(user_id)
    assert org_id
    return RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


# ============================================================================
# Tests for discriminate() field propagation
def test_discriminate_preserves_is_auto_credential_flag():
    """
    CredentialsFieldInfo.discriminate() must propagate is_auto_credential and
    input_field_name to the discriminated result. Regression test for
    discriminate() dropping these fields (same class of bug as combine()).
    """
    from backend.data.model import CredentialsFieldInfo

    auto_field = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["google", "openai"],
            "credentials_types": ["oauth2"],
            "credentials_scopes": ["drive.readonly"],
            "is_auto_credential": True,
            "input_field_name": "spreadsheet",
            "discriminator": "model",
            "discriminator_mapping": {"gpt-4": "openai", "gemini": "google"},
        },
        by_alias=True,
    )

    discriminated = auto_field.discriminate("gemini")

    assert discriminated.is_auto_credential is True
    assert discriminated.input_field_name == "spreadsheet"
    assert discriminated.provider == frozenset(["google"])


def test_discriminate_preserves_regular_credential_defaults():
    """Regular credentials should have is_auto_credential=False after discriminate()."""
    from backend.data.model import CredentialsFieldInfo

    regular_field = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["google", "openai"],
            "credentials_types": ["api_key"],
            "is_auto_credential": False,
            "discriminator": "model",
            "discriminator_mapping": {"gpt-4": "openai", "gemini": "google"},
        },
        by_alias=True,
    )

    discriminated = regular_field.discriminate("gpt-4")

    assert discriminated.is_auto_credential is False
    assert discriminated.input_field_name is None
    assert discriminated.provider == frozenset(["openai"])


# ============================================================================
# Tests for credentials_input_schema excluding auto_credentials
def test_credentials_input_schema_excludes_auto_creds():
    """
    GraphModel.credentials_input_schema should exclude auto_credentials
    (is_auto_credential=True) from the schema. Auto_credentials are
    transparently resolved at execution time via file picker data.
    """
    from datetime import datetime, timezone
    from unittest.mock import PropertyMock, patch

    from backend.data.graph import GraphModel, NodeModel
    from backend.data.model import CredentialsFieldInfo

    regular_field_info = CredentialsFieldInfo.model_validate(
        {
            "credentials_provider": ["github"],
            "credentials_types": ["api_key"],
            "is_auto_credential": False,
        },
        by_alias=True,
    )

    graph = GraphModel(
        id="test-graph",
        version=1,
        name="Test",
        description="Test",
        user_id="test-user",
        created_at=datetime.now(timezone.utc),
        nodes=[
            NodeModel(
                id="node-1",
                block_id=StoreValueBlock().id,
                input_default={},
                graph_id="test-graph",
                graph_version=1,
            ),
        ],
        links=[],
    )

    # Mock regular_credentials_inputs to return only the non-auto field (3-tuple)
    regular_only = {
        "github_credentials": (
            regular_field_info,
            {("node-1", "credentials")},
            True,
        ),
    }

    with patch.object(
        type(graph),
        "regular_credentials_inputs",
        new_callable=PropertyMock,
        return_value=regular_only,
    ):
        schema = graph.credentials_input_schema
        field_names = set(schema.get("properties", {}).keys())
        # Should include regular credential but NOT auto_credential
        assert "github_credentials" in field_names
        assert "google_credentials" not in field_names


class _CountedProviders(frozenset):
    """A provider set that counts how often it is compared with another."""

    comparisons = 0

    def __eq__(self, other: object) -> bool:
        _CountedProviders.comparisons += 1
        return frozenset.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        _CountedProviders.comparisons += 1
        return frozenset.__ne__(self, other)

    __hash__ = frozenset.__hash__


def test_credentials_input_schema_groups_each_input_by_provider_once():
    """Each credentials input is grouped by its provider once."""
    count = 300
    inputs = {
        f"provider_{i}_credentials": (
            CredentialsFieldInfo.model_validate(
                {
                    "credentials_provider": [f"provider_{i}"],
                    "credentials_types": ["api_key"],
                },
                by_alias=True,
            ).model_copy(update={"provider": _CountedProviders({f"provider_{i}"})}),
            {(f"node-{i}", "credentials")},
            True,
        )
        for i in range(count)
    }
    graph = GraphModel(
        id="test-graph",
        version=1,
        name="Test",
        description="Test",
        user_id="test-user",
        created_at=datetime.now(timezone.utc),
        nodes=[],
        links=[],
    )
    _CountedProviders.comparisons = 0

    with patch.object(
        type(graph),
        "regular_credentials_inputs",
        new_callable=PropertyMock,
        return_value=inputs,
    ):
        schema = graph.credentials_input_schema

    assert len(schema["properties"]) == count
    assert _CountedProviders.comparisons <= count


# ============================================================================
# Tests for MCP Credential Deduplication
# ============================================================================


def test_mcp_credential_combine_different_servers():
    """Two MCP credential fields with different server URLs should produce
    separate entries when combined (not merged into one)."""
    from backend.data.model import CredentialsFieldInfo, CredentialsType
    from backend.integrations.providers import ProviderName

    oauth2_types: frozenset[CredentialsType] = frozenset(["oauth2"])

    field_sentry = CredentialsFieldInfo(
        credentials_provider=frozenset([ProviderName.MCP]),
        credentials_types=oauth2_types,
        credentials_scopes=None,
        discriminator="server_url",
        discriminator_values={"https://mcp.sentry.dev/mcp"},
    )
    field_linear = CredentialsFieldInfo(
        credentials_provider=frozenset([ProviderName.MCP]),
        credentials_types=oauth2_types,
        credentials_scopes=None,
        discriminator="server_url",
        discriminator_values={"https://mcp.linear.app/mcp"},
    )

    combined = CredentialsFieldInfo.combine(
        (field_sentry, ("node-sentry", "credentials")),
        (field_linear, ("node-linear", "credentials")),
    )

    # Should produce 2 separate credential entries
    assert len(combined) == 2, (
        f"Expected 2 credential entries for 2 MCP blocks with different servers, "
        f"got {len(combined)}: {list(combined.keys())}"
    )

    # Each entry should contain the server hostname in its key
    keys = list(combined.keys())
    assert any(
        "mcp.sentry.dev" in k for k in keys
    ), f"Expected 'mcp.sentry.dev' in one key, got {keys}"
    assert any(
        "mcp.linear.app" in k for k in keys
    ), f"Expected 'mcp.linear.app' in one key, got {keys}"


def test_mcp_credential_combine_same_server():
    """Two MCP credential fields with the same server URL should be combined
    into one credential entry."""
    from backend.data.model import CredentialsFieldInfo, CredentialsType
    from backend.integrations.providers import ProviderName

    oauth2_types: frozenset[CredentialsType] = frozenset(["oauth2"])

    field_a = CredentialsFieldInfo(
        credentials_provider=frozenset([ProviderName.MCP]),
        credentials_types=oauth2_types,
        credentials_scopes=None,
        discriminator="server_url",
        discriminator_values={"https://mcp.sentry.dev/mcp"},
    )
    field_b = CredentialsFieldInfo(
        credentials_provider=frozenset([ProviderName.MCP]),
        credentials_types=oauth2_types,
        credentials_scopes=None,
        discriminator="server_url",
        discriminator_values={"https://mcp.sentry.dev/mcp"},
    )

    combined = CredentialsFieldInfo.combine(
        (field_a, ("node-a", "credentials")),
        (field_b, ("node-b", "credentials")),
    )

    # Should produce 1 credential entry (same server URL)
    assert len(combined) == 1, (
        f"Expected 1 credential entry for 2 MCP blocks with same server, "
        f"got {len(combined)}: {list(combined.keys())}"
    )


def test_mcp_credential_combine_collects_server_urls_without_pairwise_comparison():
    """Combining many blocks on one MCP host must not compare each server URL
    with every URL collected before it."""
    from backend.data.model import CredentialsFieldInfo, CredentialsType
    from backend.integrations.providers import ProviderName

    comparisons = 0

    class CountingURL(str):
        def __eq__(self, other: object) -> bool:
            nonlocal comparisons
            comparisons += 1
            return str.__eq__(self, other)

        __hash__ = str.__hash__

    oauth2_types: frozenset[CredentialsType] = frozenset(["oauth2"])
    url_count = 2_000
    fields = [
        (
            CredentialsFieldInfo(
                credentials_provider=frozenset([ProviderName.MCP]),
                credentials_types=oauth2_types,
                credentials_scopes=None,
                discriminator="server_url",
                discriminator_values={CountingURL(f"https://mcp.example.com/{i}")},
            ),
            (f"node-{i}", "credentials"),
        )
        for i in range(url_count)
    ]

    combined = CredentialsFieldInfo.combine(*fields)

    ((info, keys),) = combined.values()
    assert len(info.discriminator_values) == url_count
    assert len(keys) == url_count
    assert comparisons < url_count


def test_mcp_credential_combine_no_discriminator_values():
    """MCP credential fields without discriminator_values should be merged
    into a single entry (backwards compat for blocks without server_url set)."""
    from backend.data.model import CredentialsFieldInfo, CredentialsType
    from backend.integrations.providers import ProviderName

    oauth2_types: frozenset[CredentialsType] = frozenset(["oauth2"])

    field_a = CredentialsFieldInfo(
        credentials_provider=frozenset([ProviderName.MCP]),
        credentials_types=oauth2_types,
        credentials_scopes=None,
        discriminator="server_url",
    )
    field_b = CredentialsFieldInfo(
        credentials_provider=frozenset([ProviderName.MCP]),
        credentials_types=oauth2_types,
        credentials_scopes=None,
        discriminator="server_url",
    )

    combined = CredentialsFieldInfo.combine(
        (field_a, ("node-a", "credentials")),
        (field_b, ("node-b", "credentials")),
    )

    # Should produce 1 entry (no URL differentiation)
    assert len(combined) == 1, (
        f"Expected 1 credential entry for MCP blocks without discriminator_values, "
        f"got {len(combined)}: {list(combined.keys())}"
    )


# --------------- get_graph access-control truth table --------------- #
#
# Access: owner, OR (in library AND submitted). "Submitted" is any status but
# DRAFT. Archiving hides an agent, it does not revoke it, so only isDeleted
# ends membership. get_graph_as_admin() and skip_access_check=True bypass it.
#
# | User     | Owns? | Submitted   | Library          | Version | Result  | Test
# |----------|-------|-------------|------------------|---------|---------|-----
# | regular  | yes   | any         | any              | v1      | ACCESS  | test_get_graph_access_matrix / test_get_graph_library_not_queried_when_owned
# | regular  | no    | yes         | active, same ver | v1      | ACCESS  | test_get_graph_access_matrix
# | regular  | no    | yes         | not present      | v1      | DENIED  | test_get_graph_access_matrix / test_get_graph_submitted_but_not_in_library_denied
# | regular  | no    | no          | active, same ver | v1      | DENIED  | test_get_graph_access_matrix / test_get_graph_in_library_but_never_submitted_denied
# | regular  | no    | no          | not present      | v1      | DENIED  | test_get_graph_access_matrix
# | regular  | no    | yes         | active, diff ver | v2      | DENIED  | test_get_graph_library_wrong_version_denied
# | regular  | no    | yes         | deleted          | v1      | DENIED  | test_get_graph_deleted_library_agent_denied
# | regular  | no    | yes         | archived         | v1      | ACCESS  | test_get_graph_archived_library_agent_allowed
# | regular  | no    | yes         | null AgentGraph  | v1      | DENIED  | test_get_graph_library_with_null_agent_graph_denied
# | anon     | no    | yes         | -                | v1      | DENIED  | test_get_graph_anonymous_denied_for_submitted_graph
# | admin*   | no    | PENDING     | -                | v2      | ACCESS  | test_admin_can_access_pending_v2_via_get_graph_as_admin
#
# | regular  | no    | v1 only     | active, v1 + v2  | none    | v1      | test_get_graph_version_none_ignores_unsubmitted_newer_version
# | regular  | no    | v1 + v2     | active, v1 + v2  | none    | v2      | test_get_graph_version_none_picks_latest_submitted_version
#
# Efficiency (no unnecessary queries):
# | regular  | yes   | -           | -                | v1      | no lib  | test_get_graph_library_not_queried_when_owned
# | anon     | -     | -           | -                | v1      | no query| test_get_graph_anonymous_denied_for_submitted_graph
#
# * = via get_graph_as_admin (admin-only routes)


def _make_mock_db_graph(user_id: str = "owner-user-id", version: int = 1) -> MagicMock:
    graph = MagicMock()
    graph.userId = user_id
    graph.id = "graph-id"
    graph.version = version
    graph.Nodes = []
    return graph


_PERSONAL_ORG = "org-personal"


@pytest.fixture(autouse=True)
def _personal_org_without_a_database(request, mocker):
    """A test that doesn't ask for the database keeps its user's library in
    one personal organization; a test that asks for it looks the user's own
    up. Its own parameters decide, not its fixtures: CI's split adds the
    server to every test of a group (`backend_test_split.request_the_server`)."""
    if "server" not in inspect.signature(request.function).parameters:
        mocker.patch(
            "backend.data.graph.personal_org_ids",
            new=AsyncMock(return_value=[_PERSONAL_ORG]),
        )


class _LibraryRow:
    """A LibraryAgent row as far as the access check is concerned."""

    def __init__(
        self,
        *,
        user_id: str,
        graph_id: str,
        version: int,
        submitted: bool,
        is_deleted: bool = False,
        is_archived: bool = False,
        agent_graph: MagicMock | None = None,
        organization_id: str = _PERSONAL_ORG,
    ) -> None:
        self.userId = user_id
        self.agentGraphId = graph_id
        self.agentGraphVersion = version
        self.submitted = submitted
        self.isDeleted = is_deleted
        self.isArchived = is_archived
        self.AgentGraph = agent_graph
        self.organizationId = organization_id


def _library_row_matches(row: _LibraryRow, where: dict[str, Any]) -> bool:
    """Evaluate `graph_in_library_filter()`'s where-clause against a row.

    Raises on any operator it doesn't implement, so a rewritten predicate
    can't silently keep passing here without this matcher being updated too.
    """
    for key, expected in where.items():
        if key == "AgentGraph":
            some = expected["is"]["StoreListingVersions"]["some"]
            statuses = set(some["submissionStatus"]["in"])
            assert statuses == {
                SubmissionStatus.PENDING,
                SubmissionStatus.APPROVED,
                SubmissionStatus.REJECTED,
            }, f"unexpected submitted-status set: {statuses}"
            if not row.submitted:
                return False
        elif expected is None or isinstance(expected, (str, int, bool)):
            if getattr(row, key) != expected:
                return False
        elif key == "OR" and [set(way) for way in expected] == [
            {"userId"},
            {"userId", "ownerType", "Team"},
        ]:
            # Every row here names a person, so none is a team's entry
            # (`team_expert_runs_test.py` asks the database about those).
            if row.userId != expected[0]["userId"]:
                return False
        elif key == "organizationId" and set(expected) == {"in"}:
            # With no org context, the person's personal org's rows count.
            if getattr(row, key) not in expected["in"]:
                return False
        else:
            raise AssertionError(
                f"matcher does not support where clause {key}={expected!r}"
            )
    return True


def _fake_graph_db(
    *,
    owner_id: str,
    library_rows: list[_LibraryRow],
) -> tuple[MagicMock, MagicMock]:
    """Build AgentGraph/LibraryAgent prisma doubles that honour their where-clause.

    The graph always exists and is owned by `owner_id`, so denial can only
    come from the where-clause — never from a missing row.
    """
    db_graph = _make_mock_db_graph(owner_id)

    async def find_first_graph(**kwargs: Any) -> MagicMock | None:
        where = kwargs["where"]
        if where.get("id") != db_graph.id:
            return None
        if "version" in where and where["version"] != db_graph.version:
            return None
        if "userId" in where and where["userId"] != owner_id:
            return None
        return db_graph

    async def find_first_library(**kwargs: Any) -> _LibraryRow | None:
        matches = [
            row for row in library_rows if _library_row_matches(row, kwargs["where"])
        ]
        order = kwargs["order"]["agentGraphVersion"]
        assert order in ("asc", "desc"), f"unsupported order {order!r}"
        matches.sort(key=lambda row: row.agentGraphVersion, reverse=order == "desc")
        return matches[0] if matches else None

    ag_prisma = MagicMock()
    ag_prisma.return_value.find_first = AsyncMock(side_effect=find_first_graph)
    lib_prisma = MagicMock()
    lib_prisma.return_value.find_first = AsyncMock(side_effect=find_first_library)
    return ag_prisma, lib_prisma


# Every combination of (owner / not) x (in library / not) x (submitted / not).
@pytest.mark.parametrize(
    ("is_owner", "in_library", "submitted", "expect_access"),
    [
        (True, True, True, True),
        (True, True, False, True),
        (True, False, True, True),
        (True, False, False, True),
        (False, True, True, True),
        (False, True, False, False),
        (False, False, True, False),
        (False, False, False, False),
    ],
)
@pytest.mark.asyncio
async def test_get_graph_access_matrix(
    is_owner: bool, in_library: bool, submitted: bool, expect_access: bool
) -> None:
    owner_id = "owner-user-id"
    requester_id = owner_id if is_owner else "different-user-id"
    graph_id = "graph-id"
    mock_graph_model = MagicMock(name="GraphModel")

    library_rows = (
        [
            _LibraryRow(
                user_id=requester_id,
                graph_id=graph_id,
                version=1,
                submitted=submitted,
                agent_graph=_make_mock_db_graph(owner_id),
            )
        ]
        if in_library
        else []
    )
    ag_prisma, lib_prisma = _fake_graph_db(owner_id=owner_id, library_rows=library_rows)

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
        patch(
            "backend.data.graph.GraphModel.from_db",
            return_value=mock_graph_model,
        ),
    ):
        result = await get_graph(graph_id=graph_id, version=1, user_id=requester_id)

    assert (result is not None) is expect_access, (
        f"owner={is_owner} in_library={in_library} submitted={submitted} "
        f"should {'grant' if expect_access else 'deny'} access"
    )


@pytest.mark.asyncio
async def test_get_graph_in_library_but_never_submitted_denied() -> None:
    """The graph version sits in the user's library but was never submitted to
    the marketplace. Library membership alone must not grant access."""
    requester_id = "library-user-id"
    graph_id = "graph-id"

    ag_prisma, lib_prisma = _fake_graph_db(
        owner_id="original-creator-id",
        library_rows=[
            _LibraryRow(
                user_id=requester_id,
                graph_id=graph_id,
                version=1,
                submitted=False,
                agent_graph=_make_mock_db_graph("original-creator-id"),
            )
        ],
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
    ):
        result = await get_graph(graph_id=graph_id, version=1, user_id=requester_id)

    assert result is None, "Library membership without a submission must be denied"

    lib_where = lib_prisma.return_value.find_first.await_args.kwargs["where"]
    assert lib_where["OR"][0] == {"userId": requester_id}
    assert lib_where["agentGraphId"] == graph_id
    assert lib_where["agentGraphVersion"] == 1
    assert lib_where["isDeleted"] is False
    assert "isArchived" not in lib_where, "archiving hides, it does not revoke"
    # The submission requirement must be part of the same query, so the two
    # halves can never resolve to different graph versions.
    submitted_statuses = set(
        lib_where["AgentGraph"]["is"]["StoreListingVersions"]["some"][
            "submissionStatus"
        ]["in"]
    )
    assert SubmissionStatus.DRAFT not in submitted_statuses


@pytest.mark.asyncio
async def test_get_graph_submitted_but_not_in_library_denied() -> None:
    """The graph version was submitted to (and approved on) the marketplace,
    but the user never added it to their library. Denied."""
    requester_id = "different-user-id"
    graph_id = "graph-id"

    ag_prisma, lib_prisma = _fake_graph_db(
        owner_id="original-creator-id",
        library_rows=[
            # Submitted, in *someone else's* library — not the requester's.
            _LibraryRow(
                user_id="some-other-user-id",
                graph_id=graph_id,
                version=1,
                submitted=True,
                agent_graph=_make_mock_db_graph("original-creator-id"),
            )
        ],
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
    ):
        result = await get_graph(graph_id=graph_id, version=1, user_id=requester_id)

    assert result is None, "A marketplace listing alone must not grant graph access"


@pytest.mark.asyncio
async def test_get_graph_library_member_can_access_submitted_agent() -> None:
    """A user who downloaded a marketplace agent keeps access to that version
    even after the listing is taken down — the submission still happened."""
    requester_id = "library-user-id"
    graph_id = "graph-id"
    mock_graph = _make_mock_db_graph("original-creator-id")
    mock_graph_model = MagicMock(name="GraphModel")

    mock_library_agent = MagicMock()
    mock_library_agent.AgentGraph = mock_graph

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.GraphModel.from_db",
            return_value=mock_graph_model,
        ),
    ):
        # Not owned
        mock_ag_prisma.return_value.find_first = AsyncMock(return_value=None)
        # In the user's library, and the version was submitted
        mock_lib_prisma.return_value.find_first = AsyncMock(
            return_value=mock_library_agent
        )

        result = await get_graph(
            graph_id=graph_id,
            version=1,
            user_id=requester_id,
        )

    assert result is mock_graph_model, "Library member should access submitted agent"

    # Verify library query filters on non-deleted (archived stays readable)
    lib_call = mock_lib_prisma.return_value.find_first
    lib_call.assert_awaited_once()
    assert lib_call.await_args is not None
    lib_where = lib_call.await_args.kwargs["where"]
    assert lib_where["OR"][0] == {"userId": requester_id}
    assert lib_where["agentGraphId"] == graph_id
    assert lib_where["isDeleted"] is False
    assert "isArchived" not in lib_where


@pytest.mark.asyncio
async def test_get_graph_deleted_library_agent_denied() -> None:
    """If the user soft-deleted the agent from their library, they should
    NOT get access, even though the version was submitted."""
    requester_id = "library-user-id"
    graph_id = "graph-id"

    ag_prisma, lib_prisma = _fake_graph_db(
        owner_id="original-creator-id",
        library_rows=[
            _LibraryRow(
                user_id=requester_id,
                graph_id=graph_id,
                version=1,
                submitted=True,
                is_deleted=True,
                agent_graph=_make_mock_db_graph("original-creator-id"),
            )
        ],
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
    ):
        result = await get_graph(graph_id=graph_id, version=1, user_id=requester_id)

    assert result is None, "Deleted library agent should not grant graph access"


@pytest.mark.asyncio
async def test_get_graph_archived_library_agent_allowed() -> None:
    """Archiving is a display state, not a revocation: tidying an agent out of
    the library view must not cost the user run history, forking, scheduling
    or webhook presets. `isDeleted` is what ends membership."""
    requester_id = "library-user-id"
    graph_id = "graph-id"
    mock_graph_model = MagicMock(name="GraphModel")

    ag_prisma, lib_prisma = _fake_graph_db(
        owner_id="original-creator-id",
        library_rows=[
            _LibraryRow(
                user_id=requester_id,
                graph_id=graph_id,
                version=1,
                submitted=True,
                is_archived=True,
                agent_graph=_make_mock_db_graph("original-creator-id"),
            )
        ],
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
        patch(
            "backend.data.graph.GraphModel.from_db",
            return_value=mock_graph_model,
        ),
    ):
        result = await get_graph(graph_id=graph_id, version=1, user_id=requester_id)

    assert result is mock_graph_model, "Archiving must not revoke graph access"


@pytest.mark.asyncio
async def test_get_graph_anonymous_denied_for_submitted_graph() -> None:
    """Anonymous callers (user_id=None) have no library, so they can never
    satisfy the access rule — not even for a graph that is on the marketplace
    and in someone's library. The public download path goes through
    `store.db.get_agent()` instead.

    Neither table is touched: with no user and no team there is nothing to
    match on, so both lookups are skipped rather than run and discarded.
    """
    graph_id = "graph-id"

    ag_prisma, lib_prisma = _fake_graph_db(
        owner_id="original-creator-id",
        library_rows=[
            _LibraryRow(
                user_id="some-other-user-id",
                graph_id=graph_id,
                version=1,
                submitted=True,
                agent_graph=_make_mock_db_graph("original-creator-id"),
            )
        ],
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
    ):
        result = await get_graph(graph_id=graph_id, version=1, user_id=None)

    assert result is None, "Anonymous callers must not reach a graph via get_graph"
    ag_prisma.return_value.find_first.assert_not_called()
    lib_prisma.return_value.find_first.assert_not_called()


@pytest.mark.asyncio
async def test_get_graph_skip_access_check_bypasses_library_lookup() -> None:
    """`skip_access_check=True` fetches the row directly. Callers that use it
    (the executor, the marketplace install/download paths) have authorized the
    read themselves, so the library rule must not be applied on top."""
    graph_id = "graph-id"
    mock_graph = _make_mock_db_graph("original-creator-id")
    mock_graph_model = MagicMock(name="GraphModel")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.GraphModel.from_db",
            return_value=mock_graph_model,
        ),
    ):
        mock_ag_prisma.return_value.find_first = AsyncMock(return_value=mock_graph)

        result = await get_graph(
            graph_id=graph_id,
            version=1,
            user_id="unrelated-user-id",
            skip_access_check=True,
        )

    assert result is mock_graph_model
    ag_where = mock_ag_prisma.return_value.find_first.await_args.kwargs["where"]
    assert "userId" not in ag_where, "skip_access_check must not scope by owner"
    mock_lib_prisma.return_value.find_first.assert_not_called()


@pytest.mark.asyncio
async def test_get_graph_skip_access_check_denies_missing_graph_despite_library() -> (
    None
):
    """The flag must gate the library branch itself, not just the owner scope:
    a caller that authorized its own read gets the row or nothing, never a
    second chance through someone's library."""
    requester_id = "library-user-id"
    missing_graph_id = "other-graph-id"

    ag_prisma, lib_prisma = _fake_graph_db(
        owner_id="original-creator-id",
        library_rows=[
            _LibraryRow(
                user_id=requester_id,
                graph_id=missing_graph_id,
                version=1,
                submitted=True,
                agent_graph=_make_mock_db_graph("original-creator-id"),
            )
        ],
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
    ):
        result = await get_graph(
            graph_id=missing_graph_id,
            version=1,
            user_id=requester_id,
            skip_access_check=True,
        )

    assert result is None, "skip_access_check must not fall back to the library"
    lib_prisma.return_value.find_first.assert_not_called()


@pytest.mark.asyncio
async def test_get_graph_version_none_ignores_unsubmitted_newer_version() -> None:
    """Why the two halves are one joined query: with no version pinned, a newer
    never-submitted library row must not shadow the submitted one — separate
    queries would resolve the membership and the submission to different
    versions and grant access to v2."""
    requester_id = "library-user-id"
    graph_id = "graph-id"
    submitted_v1 = _make_mock_db_graph("original-creator-id", version=1)

    ag_prisma, lib_prisma = _fake_graph_db(
        owner_id="original-creator-id",
        library_rows=[
            _LibraryRow(
                user_id=requester_id,
                graph_id=graph_id,
                version=2,
                submitted=False,
                agent_graph=_make_mock_db_graph("original-creator-id", version=2),
            ),
            _LibraryRow(
                user_id=requester_id,
                graph_id=graph_id,
                version=1,
                submitted=True,
                agent_graph=submitted_v1,
            ),
        ],
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
        patch("backend.data.graph.GraphModel.from_db") as mock_from_db,
    ):
        result = await get_graph(graph_id=graph_id, version=None, user_id=requester_id)

    assert result is mock_from_db.return_value
    assert (
        mock_from_db.call_args.args[0] is submitted_v1
    ), "version=None must resolve to the submitted version, not the newest row"
    lib_where = lib_prisma.return_value.find_first.await_args.kwargs["where"]
    assert "agentGraphVersion" not in lib_where


@pytest.mark.asyncio
async def test_get_graph_version_none_picks_latest_submitted_version() -> None:
    """With several submitted versions in the library and no version pinned,
    the newest wins. Unlike the owner path, this one ignores `isActive`: the
    owner's active version says nothing about what this reader may open."""
    requester_id = "library-user-id"
    graph_id = "graph-id"
    submitted_v2 = _make_mock_db_graph("original-creator-id", version=2)

    ag_prisma, lib_prisma = _fake_graph_db(
        owner_id="original-creator-id",
        library_rows=[
            _LibraryRow(
                user_id=requester_id,
                graph_id=graph_id,
                version=1,
                submitted=True,
                agent_graph=_make_mock_db_graph("original-creator-id", version=1),
            ),
            _LibraryRow(
                user_id=requester_id,
                graph_id=graph_id,
                version=2,
                submitted=True,
                agent_graph=submitted_v2,
            ),
        ],
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
        patch("backend.data.graph.GraphModel.from_db") as mock_from_db,
    ):
        result = await get_graph(graph_id=graph_id, version=None, user_id=requester_id)

    assert result is mock_from_db.return_value
    assert mock_from_db.call_args.args[0] is submitted_v2


def test_submitted_to_marketplace_is_every_status_but_draft() -> None:
    """A new `SubmissionStatus` member has to be triaged by hand: silently
    inheriting "submitted" would grant its holders read access to the graph."""
    assert set(SUBMITTED_TO_MARKETPLACE) == set(SubmissionStatus) - {
        SubmissionStatus.DRAFT
    }


@pytest.mark.asyncio
async def test_get_graph_library_not_queried_when_owned() -> None:
    """If the user owns the graph, the library lookup should NOT be
    triggered — ownership is sufficient."""
    owner_id = "owner-user-id"
    graph_id = "graph-id"
    mock_graph = _make_mock_db_graph(owner_id)
    mock_graph_model = MagicMock(name="GraphModel")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.GraphModel.from_db",
            return_value=mock_graph_model,
        ),
    ):
        # User owns the graph — first lookup succeeds
        mock_ag_prisma.return_value.find_first = AsyncMock(return_value=mock_graph)

        result = await get_graph(
            graph_id=graph_id,
            version=1,
            user_id=owner_id,
        )

    assert result is mock_graph_model
    mock_lib_prisma.return_value.find_first.assert_not_called()


@pytest.mark.asyncio
async def test_get_graph_library_with_null_agent_graph_denied() -> None:
    """If LibraryAgent exists but its AgentGraph relation is None
    (data integrity issue), access must be denied, not crash."""
    requester_id = "library-user-id"
    graph_id = "graph-id"

    mock_library_agent = MagicMock()
    mock_library_agent.AgentGraph = None  # broken relation

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
    ):
        mock_ag_prisma.return_value.find_first = AsyncMock(return_value=None)
        mock_lib_prisma.return_value.find_first = AsyncMock(
            return_value=mock_library_agent
        )

        result = await get_graph(
            graph_id=graph_id,
            version=1,
            user_id=requester_id,
        )

    assert (
        result is None
    ), "Library agent with missing graph relation should not grant access"


@pytest.mark.asyncio
async def test_get_graph_library_wrong_version_denied() -> None:
    """Having version 1 in your library must NOT grant access to version 2,
    even when both versions were submitted to the marketplace."""
    requester_id = "library-user-id"
    graph_id = "graph-id"

    ag_prisma, lib_prisma = _fake_graph_db(
        owner_id="original-creator-id",
        library_rows=[
            _LibraryRow(
                user_id=requester_id,
                graph_id=graph_id,
                version=1,
                submitted=True,
                agent_graph=_make_mock_db_graph("original-creator-id"),
            )
        ],
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
    ):
        result = await get_graph(graph_id=graph_id, version=2, user_id=requester_id)

    assert (
        result is None
    ), "Library agent for version 1 must not grant access to version 2"
    lib_where = lib_prisma.return_value.find_first.await_args.kwargs["where"]
    assert lib_where["agentGraphVersion"] == 2


@pytest.mark.asyncio
async def test_library_v1_does_not_grant_access_to_pending_v2() -> None:
    """A regular user has v1 in their library. v2 is pending (not approved).
    They must NOT get access to v2 — library membership is version-specific."""
    requester_id = "regular-user-id"
    graph_id = "graph-id"

    ag_prisma, lib_prisma = _fake_graph_db(
        owner_id="original-creator-id",
        library_rows=[
            _LibraryRow(
                user_id=requester_id,
                graph_id=graph_id,
                version=1,
                submitted=True,
                agent_graph=_make_mock_db_graph("original-creator-id"),
            )
        ],
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma", ag_prisma),
        patch("backend.data.graph.LibraryAgent.prisma", lib_prisma),
    ):
        result = await get_graph(graph_id=graph_id, version=2, user_id=requester_id)

    assert result is None, "Regular user with v1 in library must not access pending v2"


@pytest.mark.asyncio
async def test_admin_can_access_pending_v2_via_get_graph_as_admin() -> None:
    """An admin can access v2 (pending) via get_graph_as_admin even though
    only v1 is approved. get_graph_as_admin bypasses all access checks."""
    from backend.data.graph import get_graph_as_admin

    admin_id = "admin-user-id"
    mock_graph = _make_mock_db_graph("creator-user-id")
    mock_graph.version = 2
    mock_graph_model = MagicMock(name="GraphModel")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_prisma,
        patch(
            "backend.data.graph.GraphModel.from_db",
            return_value=mock_graph_model,
        ),
    ):
        mock_prisma.return_value.find_first = AsyncMock(return_value=mock_graph)

        result = await get_graph_as_admin(
            graph_id="graph-id",
            version=2,
            user_id=admin_id,
            for_export=False,
        )

    assert (
        result is mock_graph_model
    ), "Admin must access pending v2 via get_graph_as_admin"


# --------------- execution permission truth table --------------- #
#
# validate_graph_execution_permissions() has two gates:
# 1. Accessible graph: owner OR the exact version is READABLE from the library
#    (in library AND submitted -- the same graph_in_library_filter() the read
#    path uses) OR marketplace-published
# 2. Runnable graph: that readable entry OR owner fallback to any live library
#    entry for the graph OR sub-graph exception
#
# Both library lookups are issued in one asyncio.gather, so LibraryAgent
# find_first is awaited twice on every call: [0] is the strict read predicate,
# [1] the loose owner fallback. The fallback is only consulted for owners --
# reading it for a non-owner would grant cross-version execution.
#
# INVARIANT: gate 1 must never be looser than get_graph()'s read rule. The one
# exception is SECRT-1125 -- a marketplace-published graph runs as a sub-agent
# without read, so the caller can't reconstruct a non-public graph from it.
#
# Desired owner behavior differs from non-owners:
# owners should be allowed to run a new version when some non-archived/non-deleted
# version of that graph is still in their library. Non-owners stay
# version-specific.
#
# A sub-graph (is_sub_graph below: a parent run is given) named by a graph
# someone else owns passes a third gate, for which see
# test_sub_graph_named_by_another_users_graph below. An executor from before
# parent runs sends `is_sub_graph` alone; see
# test_validate_graph_execution_permissions_sub_graph_flag_without_parent_run.
#
# | User     | Owns? | Marketplace | Library state                | is_sub_graph | Result   | Test
# |----------|-------|-------------|------------------------------|--------------|----------|-----
# | regular  | no    | submitted   | exact version present        | false        | ALLOW    | test_validate_graph_execution_permissions_library_member_same_version_allowed
# | regular  | no    | no          | exact version, NEVER submitted| false        | DENY acc | test_validate_graph_execution_permissions_library_member_never_submitted_denied
# | owner    | yes   | no          | exact version present        | false        | ALLOW    | test_validate_graph_execution_permissions_owner_same_version_in_library_allowed
# | owner    | yes   | no          | previous version present     | false        | ALLOW    | test_validate_graph_execution_permissions_owner_previous_library_version_allowed
# | owner    | yes   | no          | none present                 | false        | DENY lib | test_validate_graph_execution_permissions_owner_without_library_denied
# | owner    | yes   | no          | only archived older          | false        | ALLOW    | test_validate_graph_execution_permissions_owner_previous_archived_library_version_allowed
# | regular  | no    | yes         | none present                 | false        | DENY lib | test_validate_graph_execution_permissions_marketplace_graph_not_in_library_denied
# | admin    | no    | no          | none present                 | false        | DENY acc | test_validate_graph_execution_permissions_admin_without_library_or_marketplace_denied
# | regular  | no    | yes         | none present                 | true         | ALLOW    | test_validate_graph_execution_permissions_marketplace_sub_graph_without_library_allowed
# | regular  | no    | no          | none present                 | true         | DENY acc | test_validate_graph_execution_permissions_unpublished_sub_graph_without_library_denied
# | regular  | no    | no          | wrong version only           | false        | DENY acc | test_validate_graph_execution_permissions_library_wrong_version_denied
# An own sub-graph is also scoped to its parent run's organization: ownership and
# the owner's own library entry grant only there, a marketplace listing regardless.


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_library_member_same_version_allowed() -> (
    None
):
    requester_id = "library-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId="creator-user-id")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=False,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=MagicMock())

        await validate_graph_execution_permissions(
            user_id=requester_id,
            graph_id=graph_id,
            graph_version=graph_version,
        )

    mock_is_published.assert_not_awaited()
    lib_where = mock_lib_prisma.return_value.find_first.await_args_list[0].kwargs[
        "where"
    ]
    assert lib_where["agentGraphVersion"] == graph_version
    # The alignment itself: execute queries the read gate's own predicate, so
    # it cannot be looser than read. Everything the read tests prove about
    # graph_in_library_filter() therefore holds here too.
    assert lib_where == graph_in_library_filter(requester_id, graph_id, graph_version)


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_library_member_never_submitted_denied() -> (
    None
):
    """Library membership alone does not grant execution: the version must also
    have been submitted. Execution is never more permissive than read, so a
    version the user cannot open is a version they cannot run."""
    requester_id = "library-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId="creator-user-id")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=False,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        # graph_in_library_filter() requires a submission, so an unsubmitted
        # row is simply not found.
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)

        with pytest.raises(GraphNotAccessibleError):
            await validate_graph_execution_permissions(
                user_id=requester_id,
                graph_id=graph_id,
                graph_version=graph_version,
            )

    mock_is_published.assert_awaited_once_with(graph_id, graph_version)


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_owner_same_version_in_library_allowed() -> (
    None
):
    requester_id = "owner-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId=requester_id)

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=False,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=MagicMock())

        await validate_graph_execution_permissions(
            user_id=requester_id,
            graph_id=graph_id,
            graph_version=graph_version,
        )

    mock_is_published.assert_not_awaited()
    lib_where = mock_lib_prisma.return_value.find_first.await_args_list[0].kwargs[
        "where"
    ]
    assert lib_where["agentGraphVersion"] == graph_version


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_owner_previous_library_version_allowed() -> (
    None
):
    requester_id = "owner-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId=requester_id)

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=False,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(
            side_effect=[None, MagicMock(name="PriorVersionLibraryAgent")]
        )

        await validate_graph_execution_permissions(
            user_id=requester_id,
            graph_id=graph_id,
            graph_version=graph_version,
        )

    mock_is_published.assert_not_awaited()
    assert mock_lib_prisma.return_value.find_first.await_count == 2
    first_where = mock_lib_prisma.return_value.find_first.await_args_list[0].kwargs[
        "where"
    ]
    second_where = mock_lib_prisma.return_value.find_first.await_args_list[1].kwargs[
        "where"
    ]
    assert first_where["agentGraphVersion"] == graph_version
    assert "agentGraphVersion" not in second_where


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_owner_without_library_denied() -> (
    None
):
    requester_id = "owner-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId=requester_id)

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=False,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)

        with pytest.raises(GraphNotInLibraryError):
            await validate_graph_execution_permissions(
                user_id=requester_id,
                graph_id=graph_id,
                graph_version=graph_version,
            )

    mock_is_published.assert_not_awaited()
    assert mock_lib_prisma.return_value.find_first.await_count == 2
    first_where = mock_lib_prisma.return_value.find_first.await_args_list[0].kwargs[
        "where"
    ]
    second_where = mock_lib_prisma.return_value.find_first.await_args_list[1].kwargs[
        "where"
    ]
    assert first_where["agentGraphVersion"] == graph_version
    assert second_where == {
        "agentGraphId": graph_id,
        "isDeleted": False,
        # No org context: only the owner's untagged library rows.
        "organizationId": None,
        "AND": [
            {"OR": [{"userId": requester_id}, {"userId": None}]},
            {"OR": [{"teamId": None}, {"teamId": {"in": []}}]},
        ],
    }, "archiving hides an agent, it must not revoke the owner's run rights"


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_owner_previous_archived_library_version_allowed() -> (
    None
):
    """An owner whose only remaining library entry is archived can still run a
    new version: the fallback query must not filter on isArchived."""
    requester_id = "owner-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId=requester_id)

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=False,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(
            side_effect=[None, MagicMock(name="ArchivedLibraryAgent")]
        )

        await validate_graph_execution_permissions(
            user_id=requester_id,
            graph_id=graph_id,
            graph_version=graph_version,
        )

    mock_is_published.assert_not_awaited()
    assert mock_lib_prisma.return_value.find_first.await_count == 2
    first_where = mock_lib_prisma.return_value.find_first.await_args_list[0].kwargs[
        "where"
    ]
    second_where = mock_lib_prisma.return_value.find_first.await_args_list[1].kwargs[
        "where"
    ]
    assert first_where["agentGraphVersion"] == graph_version
    assert second_where == {
        "agentGraphId": graph_id,
        "isDeleted": False,
        # No org context: only the owner's untagged library rows.
        "organizationId": None,
        "AND": [
            {"OR": [{"userId": requester_id}, {"userId": None}]},
            {"OR": [{"teamId": None}, {"teamId": {"in": []}}]},
        ],
    }, "archiving hides an agent, it must not revoke the owner's run rights"


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_non_owner_other_version_denied() -> (
    None
):
    """The owner fallback is fetched for everyone but must be read only for
    owners. A non-owner holding a live entry for a *different* version of a
    marketplace graph stays version-specific and is denied."""
    requester_id = "library-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId="creator-user-id")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=True,
        ),
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        # Strict predicate misses this version; the loose fallback finds the
        # user's entry for another version of the same graph.
        mock_lib_prisma.return_value.find_first = AsyncMock(
            side_effect=[None, MagicMock(name="OtherVersionLibraryAgent")]
        )

        with pytest.raises(GraphNotInLibraryError):
            await validate_graph_execution_permissions(
                user_id=requester_id,
                graph_id=graph_id,
                graph_version=graph_version,
            )


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_marketplace_graph_not_in_library_denied() -> (
    None
):
    requester_id = "marketplace-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId="creator-user-id")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=True,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)

        with pytest.raises(GraphNotInLibraryError):
            await validate_graph_execution_permissions(
                user_id=requester_id,
                graph_id=graph_id,
                graph_version=graph_version,
            )

    mock_is_published.assert_awaited_once_with(graph_id, graph_version)


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_admin_without_library_or_marketplace_denied() -> (
    None
):
    requester_id = "admin-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId="creator-user-id")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=False,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)

        with pytest.raises(GraphNotAccessibleError):
            await validate_graph_execution_permissions(
                user_id=requester_id,
                graph_id=graph_id,
                graph_version=graph_version,
            )

    mock_is_published.assert_awaited_once_with(graph_id, graph_version)


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_unpublished_sub_graph_without_library_denied() -> (
    None
):
    requester_id = "marketplace-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId="creator-user-id")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        _parent_run_of_graph_owned_by(requester_id),
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=False,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)

        with pytest.raises(GraphNotAccessibleError):
            await validate_graph_execution_permissions(
                user_id=requester_id,
                graph_id=graph_id,
                graph_version=graph_version,
                parent_graph_exec_id="parent-exec-id",
            )

    mock_is_published.assert_awaited_once_with(graph_id, graph_version)


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_marketplace_sub_graph_without_library_allowed() -> (
    None
):
    requester_id = "marketplace-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId="creator-user-id")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        _parent_run_of_graph_owned_by(requester_id),
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=True,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)

        await validate_graph_execution_permissions(
            user_id=requester_id,
            graph_id=graph_id,
            graph_version=graph_version,
            parent_graph_exec_id="parent-exec-id",
        )

    mock_is_published.assert_awaited_once_with(graph_id, graph_version)


@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_library_wrong_version_denied() -> (
    None
):
    requester_id = "library-user-id"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(userId="creator-user-id")

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=False,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)

        with pytest.raises(GraphNotAccessibleError):
            await validate_graph_execution_permissions(
                user_id=requester_id,
                graph_id=graph_id,
                graph_version=graph_version,
            )

    mock_is_published.assert_awaited_once_with(graph_id, graph_version)
    lib_where = mock_lib_prisma.return_value.find_first.await_args_list[0].kwargs[
        "where"
    ]
    assert lib_where["agentGraphVersion"] == graph_version


# A sub-graph runs as the user running its parent graph, with their identity,
# credentials and credits, and its outputs go back to the parent. When someone
# else owns the parent, that owner chose the sub-graph, so it must be one they
# could use: their own, or a published version. Never one of the runner's own,
# published or not.
#
# | Parent owner | Sub-graph owner | Published | Readable from library | Result
# |--------------|-----------------|-----------|-----------------------|---------
# | creator      | runner          | no        | no                    | DENY
# | creator      | runner          | yes       | yes                   | DENY
# | creator      | creator         | yes       | no                    | ALLOW
# | creator      | creator         | no        | no                    | DENY acc
# | creator      | third party     | yes       | no                    | ALLOW
# | creator      | third party     | no        | yes                   | DENY
# | runner       | runner          | no        | no                    | ALLOW
# | runner       | third party     | yes       | no                    | ALLOW


@pytest.mark.parametrize(
    "parent_owner, sub_graph_owner, published, readable, refusal",
    [
        pytest.param(
            "creator", "runner", False, False, "one of yours", id="runners-own"
        ),
        pytest.param(
            "creator",
            "runner",
            True,
            True,
            "one of yours",
            id="runners-own-published",
        ),
        pytest.param("creator", "creator", True, False, None, id="creators-own"),
        pytest.param(
            "creator",
            "creator",
            False,
            False,
            "do not have access",
            id="creators-own-unapproved",
        ),
        pytest.param(
            "creator", "third-party", True, False, None, id="published-by-another"
        ),
        pytest.param(
            "creator",
            "third-party",
            False,
            True,
            "isn't published",
            id="unpublished-in-runners-library",
        ),
        pytest.param("runner", "runner", False, False, None, id="runners-own-parent"),
        pytest.param(
            "runner",
            "third-party",
            True,
            False,
            None,
            id="runners-own-parent-published-sub-graph",
        ),
    ],
)
@pytest.mark.asyncio
async def test_sub_graph_named_by_another_users_graph(
    parent_owner: str,
    sub_graph_owner: str,
    published: bool,
    readable: bool,
    refusal: str | None,
) -> None:
    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        _parent_run_of_graph_owned_by(parent_owner),
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=published,
        ),
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(
            return_value=MagicMock(userId=sub_graph_owner)
        )
        mock_lib_prisma.return_value.find_first = AsyncMock(
            side_effect=[MagicMock() if readable else None, MagicMock()]
        )

        if refusal is None:
            await _validate_sub_graph_run(user_id="runner")
        else:
            with pytest.raises(GraphNotAccessibleError, match=refusal):
                await _validate_sub_graph_run(user_id="runner")


@pytest.mark.parametrize(
    "published, in_library, refusal",
    [
        (True, False, None),
        (False, True, "another of your organizations"),
        (False, False, "another of your organizations"),
    ],
)
@pytest.mark.asyncio
async def test_own_sub_graph_from_another_organization(
    published: bool, in_library: bool, refusal: str | None
) -> None:
    """A marketplace listing runs the user's own out-of-org workflow; their own
    library entry does not, because the read path scopes it to the org too."""
    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        _parent_run_of_graph_owned_by("runner", org_id="run-org"),
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=published,
        ),
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(
            return_value=MagicMock(userId="runner", organizationId="other-org")
        )
        mock_lib_prisma.return_value.find_first = AsyncMock(
            side_effect=[MagicMock() if in_library else None, MagicMock()]
        )

        if refusal is None:
            await _validate_sub_graph_run(user_id="runner")
        else:
            with pytest.raises(GraphNotAccessibleError, match=refusal):
                await _validate_sub_graph_run(user_id="runner")


@pytest.mark.asyncio
async def test_sub_graph_needs_a_parent_run_of_the_users_own() -> None:
    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        _parent_run_of_graph_owned_by(None) as mock_exec_prisma,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(
            return_value=MagicMock(userId="runner")
        )
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=MagicMock())

        with pytest.raises(GraphNotAccessibleError, match="not found"):
            await _validate_sub_graph_run(user_id="runner")

    mock_exec_prisma.return_value.find_first.assert_awaited_once_with(
        where={"id": "parent-exec-id", "userId": "runner"},
        include={"AgentGraph": True},
    )


@pytest.mark.parametrize(
    "published, refusal", [(True, None), (False, "do not have access")]
)
@pytest.mark.asyncio
async def test_validate_graph_execution_permissions_sub_graph_flag_without_parent_run(
    published: bool, refusal: str | None
) -> None:
    """An executor from before `parent_graph_exec_id` sends `is_sub_graph`
    alone. The graph is still checked as a sub-graph, so it needn't be in the
    user's library, and with no parent run there is none to look up."""
    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch("backend.data.graph.AgentGraphExecution.prisma") as mock_exec_prisma,
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=published,
        ),
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(
            return_value=MagicMock(userId="creator")
        )
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)
        check = validate_graph_execution_permissions(
            user_id="runner", graph_id="graph-id", graph_version=2, is_sub_graph=True
        )
        if refusal is None:
            await check
        else:
            with pytest.raises(GraphNotAccessibleError, match=refusal):
                await check

    mock_exec_prisma.assert_not_called()


async def _validate_sub_graph_run(user_id: str) -> None:
    await validate_graph_execution_permissions(
        user_id=user_id,
        graph_id="graph-id",
        graph_version=2,
        parent_graph_exec_id="parent-exec-id",
    )


def _parent_run_of_graph_owned_by(owner_id: str | None, org_id: str | None = None):
    """Patch the parent-run lookup to find a run of a graph *owner_id* owns, in
    *org_id* or, by default, from before organizations; with None, no run of the
    user's."""
    parent_run = (
        MagicMock(AgentGraph=MagicMock(userId=owner_id), organizationId=org_id)
        if owner_id
        else None
    )
    client = MagicMock()
    client.find_first = AsyncMock(return_value=parent_run)
    return patch("backend.data.graph.AgentGraphExecution.prisma", return_value=client)


# --------------- sub-graphs a shared graph runs --------------- #


def _graph_row(
    graph_id: str, version: int, owner_id: str, refs: list[tuple[str, int]]
) -> MagicMock:
    return MagicMock(
        id=graph_id,
        version=version,
        userId=owner_id,
        Nodes=[
            MagicMock(
                agentBlockId=AgentExecutorBlock().id,
                constantInput={"graph_id": ref_id, "graph_version": ref_version},
            )
            for ref_id, ref_version in refs
        ],
    )


@pytest.mark.asyncio
async def test_foreign_sub_graph_refs_walks_the_owners_sub_graphs() -> None:
    """Every version of the owner's sub-graphs is walked, so two versions of
    one are both the owner's, and another user's unpublished version named
    deeper down is found."""
    root = _graph_row("root", 1, "owner", [("sub", 1), ("sub", 2)])
    levels = [
        [
            _graph_row("sub", 1, "owner", []),
            _graph_row("sub", 2, "owner", [("theirs", 3), ("root", 1)]),
        ],
        [],
    ]
    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.StoreListingVersion.prisma") as mock_slv_prisma,
    ):
        mock_ag_prisma.return_value.find_many = AsyncMock(side_effect=levels)
        mock_slv_prisma.return_value.find_many = AsyncMock(return_value=[])

        assert await foreign_sub_graph_refs(root) == [("theirs", 3)]

    first_level = mock_ag_prisma.return_value.find_many.await_args_list[0].kwargs
    assert sorted(
        (ref["id"], ref["version"], ref["userId"]) for ref in first_level["where"]["OR"]
    ) == [("sub", 1, "owner"), ("sub", 2, "owner")]
    published_where = mock_slv_prisma.return_value.find_many.await_args.kwargs["where"]
    assert published_where["OR"] == [{"agentGraphId": "theirs", "agentGraphVersion": 3}]
    assert published_where["submissionStatus"] == SubmissionStatus.APPROVED
    assert published_where["isDeleted"] is False


@pytest.mark.asyncio
async def test_foreign_sub_graph_refs_allows_published_versions() -> None:
    root = _graph_row("root", 1, "owner", [("theirs", 3)])
    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.StoreListingVersion.prisma") as mock_slv_prisma,
    ):
        mock_ag_prisma.return_value.find_many = AsyncMock(return_value=[])
        mock_slv_prisma.return_value.find_many = AsyncMock(
            return_value=[MagicMock(agentGraphId="theirs", agentGraphVersion=3)]
        )

        assert await foreign_sub_graph_refs(root) == []


@pytest.mark.asyncio
async def test_foreign_sub_graph_refs_skips_the_lookups_without_sub_graphs() -> None:
    root = _graph_row("root", 1, "owner", [])
    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.StoreListingVersion.prisma") as mock_slv_prisma,
    ):
        assert await foreign_sub_graph_refs(root) == []

    mock_ag_prisma.assert_not_called()
    mock_slv_prisma.assert_not_called()


# --------------- sub-graphs a copy keeps --------------- #


def _sub_graph_node(graph_id: Any) -> Node:
    return Node(
        block_id=AgentExecutorBlock().id,
        input_default={"graph_id": graph_id, "graph_version": 1},
    )


@pytest.mark.asyncio
async def test_a_copy_blanks_its_sub_graph_nodes_naming_the_copiers_graphs() -> None:
    """In the copy and in each sub-graph it carries, with one lookup."""
    copiers, carried_copiers, someone_elses = (
        _sub_graph_node("copiers"),
        _sub_graph_node("copiers-other"),
        _sub_graph_node("someone-elses"),
    )
    copy = Graph(
        name="Copy",
        description="",
        nodes=[copiers, someone_elses],
        sub_graphs=[BaseGraph(name="Carried", description="", nodes=[carried_copiers])],
    )
    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.AgentNode.prisma") as mock_node_prisma,
    ):
        mock_ag_prisma.return_value.find_many = AsyncMock(
            return_value=[MagicMock(id="copiers"), MagicMock(id="copiers-other")]
        )
        assert await clear_sub_graph_refs_owned_by(copy, "copier") == 2

    assert [
        node.input_default["graph_id"]
        for node in (copiers, carried_copiers, someone_elses)
    ] == ["", "", "someone-elses"]
    mock_ag_prisma.return_value.find_many.assert_awaited_once_with(
        where={
            "id": {"in": ["copiers", "copiers-other", "someone-elses"]},
            "userId": "copier",
        },
        distinct=["id"],
    )
    mock_node_prisma.assert_not_called()


@pytest.mark.asyncio
async def test_an_edited_copy_keeps_the_sub_graph_nodes_its_editor_added() -> None:
    """Of the copier's graphs, only those some version of the original names
    were chosen by its owner."""
    inherited, added = _sub_graph_node("copiers"), _sub_graph_node("copiers-other")
    copy = Graph(name="Copy", description="", nodes=[inherited, added])
    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.AgentNode.prisma") as mock_node_prisma,
    ):
        mock_ag_prisma.return_value.find_many = AsyncMock(
            return_value=[MagicMock(id="copiers"), MagicMock(id="copiers-other")]
        )
        mock_node_prisma.return_value.find_many = AsyncMock(
            return_value=[
                MagicMock(constantInput={"graph_id": "copiers", "graph_version": 1}),
                MagicMock(constantInput={"graph_id": "authors", "graph_version": 3}),
            ]
        )
        assert (
            await clear_sub_graph_refs_owned_by(copy, "copier", edited_from="original")
            == 1
        )

    assert (inherited.input_default["graph_id"], added.input_default["graph_id"]) == (
        "",
        "copiers-other",
    )
    mock_node_prisma.return_value.find_many.assert_awaited_once_with(
        where={"agentGraphId": "original", "agentBlockId": AgentExecutorBlock().id}
    )


@pytest.mark.asyncio
async def test_a_copy_looks_up_only_the_sub_graph_nodes_it_could_blank() -> None:
    """Nodes naming no graph need no lookup, and with none of the copier's
    graphs named there is no original to read."""
    unnamed = Graph(
        name="Copy",
        description="",
        nodes=[_sub_graph_node(""), _sub_graph_node(None)],
    )
    someone_elses = Graph(
        name="Copy", description="", nodes=[_sub_graph_node("someone-elses")]
    )
    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.AgentNode.prisma") as mock_node_prisma,
    ):
        assert await clear_sub_graph_refs_owned_by(unnamed, "copier", "original") == 0
        mock_ag_prisma.assert_not_called()

        mock_ag_prisma.return_value.find_many = AsyncMock(return_value=[])
        assert (
            await clear_sub_graph_refs_owned_by(someone_elses, "copier", "original")
            == 0
        )

    mock_node_prisma.assert_not_called()
    assert someone_elses.nodes[0].input_default["graph_id"] == "someone-elses"


# ============================================================================
# Tests for get_graph_settings version resolution (real DB)
# ============================================================================


@pytest.mark.parametrize(
    "running_version, expected_session_id, expected_safe_mode",
    [
        (1, "settings-v1", True),
        (2, "settings-v1", True),
        (3, "settings-v1", True),
    ],
    ids=[
        "live-version-keeps-its-own-settings",
        "archived-version-takes-the-live-ones",
        "version-without-an-entry-falls-back-to-the-live-one",
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_get_graph_settings_resolves_against_the_running_version(
    server: SpinTestServer,
    running_version: int,
    expected_session_id: str,
    expected_safe_mode: bool,
) -> None:
    """An archived entry counts only without a live one: its settings can't be seen
    or changed."""
    user_id = f"graph-settings-{uuid4()}"
    graph_id = str(uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"{user_id}@example.com", "name": "Settings Test"}
    )
    await join_test_org(user_id)
    try:
        for version in (1, 2, 3):
            await AgentGraph.prisma().create(
                data={
                    "organizationId": "org-test",
                    "id": graph_id,
                    "version": version,
                    "name": f"Settings Test v{version}",
                    "description": "test",
                    "userId": user_id,
                    "isActive": version == 3,
                }
            )
        for version, archived, safe_mode in ((1, False, True), (2, True, False)):
            await LibraryAgent.prisma().create(
                data={
                    "organizationId": "org-test",
                    "userId": user_id,
                    "agentGraphId": graph_id,
                    "agentGraphVersion": version,
                    "isArchived": archived,
                    "isCreatedByUser": True,
                    "settings": SafeJson(
                        {
                            "human_in_the_loop_safe_mode": safe_mode,
                            "builder_chat_session_id": f"settings-v{version}",
                        }
                    ),
                }
            )

        settings = await get_graph_settings(
            user_id=user_id,
            graph_id=graph_id,
            graph_version=running_version,
            organization_id="org-test",
        )

        assert settings.builder_chat_session_id == expected_session_id
        assert settings.human_in_the_loop_safe_mode is expected_safe_mode
    finally:
        await LibraryAgent.prisma().delete_many(where={"userId": user_id})
        await AgentGraph.prisma().delete_many(where={"id": graph_id})
        await User.prisma().delete_many(where={"id": user_id})


# ============================================================================
# Tests for _generate_schema with an unnamed input or output
# ============================================================================


def test_a_blank_output_name_wired_from_a_link_still_counts():
    """Only the node's own blank value is discounted; a name a link brings in
    is still provided."""
    graph = make_graph_model(_value_to_output_graph({"name": ""}), user_id="user-1")
    graph.links[0].sink_name = "name"

    assert graph.validate_graph_get_errors() == {}


def test_generate_schema_leaves_out_an_input_without_a_name():
    """An unnamed input isn't part of the graph's interface yet, so it isn't in
    the schema. The schema is computed whenever the graph is dumped, before
    validate_graph can tell the user which name is missing, so it must not
    fail: raising here is how "'Input' object has no attribute 'name'" reached
    the builder as the whole save error."""
    assert GraphModel._generate_schema((AgentInputBlock.Input, {})) == {
        "type": "object",
        "properties": {},
        "required": [],
    }


# ============================================================================
# Tests for the auto-credentials hardcoded-input anti-pattern validator
# (catches what Mehmet's agent-builder session produced: CoPilot hardcoded
# file IDs into GoogleSheetsReadBlock.constantInput.spreadsheet across 13
# save attempts instead of wiring an AgentGoogleDriveFileInputBlock).
# ============================================================================


def _sheets_graph(spreadsheet_value: Any) -> Graph:
    """Build a 1-node graph with a GoogleSheetsReadBlock whose `spreadsheet`
    input_default is whatever the test wants to pin. No incoming links."""
    from backend.blocks.google.sheets import GoogleSheetsReadBlock

    node = Node(
        id="00000000-0000-0000-0000-000000000001",
        block_id=GoogleSheetsReadBlock().id,
        input_default={
            "spreadsheet": spreadsheet_value,
            "range": "Sheet1!A1:B2",
        },
    )
    return Graph(
        id="test-graph",
        name="Test",
        description="Test",
        nodes=[node],
        links=[],
    )


def test_auto_credentials_bare_string_real_id_rejected():
    """Mehmet's v7-v10 shape: CoPilot stuffed the bare Drive ID into
    constantInput.spreadsheet. Pydantic already rejects this at schema
    validation, but the Node model stores whatever dict the caller gave —
    so the graph validator is the last line of defence when code paths
    bypass that (e.g. raw API callers). Must emit a clean error naming
    AgentGoogleDriveFileInputBlock."""
    graph = _sheets_graph("1KAv8hhChef7a5ycn6Al1M4DdkiG_PVcKQ_tYkRpGA-I")

    errors = GraphModel._validate_graph_get_errors(graph)

    assert graph.nodes[0].id in errors, errors
    msg = errors[graph.nodes[0].id]["spreadsheet"]
    assert "bare string" in msg
    assert "AgentGoogleDriveFileInputBlock" in msg
    assert "'result'" in msg


def test_auto_credentials_placeholder_string_rejected():
    """Mehmet's v4-v6 shape: a non-ID placeholder the LLM made up
    ("SHEETS_ID_BURAYA"). Same anti-pattern, same error — we don't try
    to distinguish "looks like a Drive ID" from "obvious placeholder";
    any bare string here is wrong."""
    graph = _sheets_graph("SHEETS_ID_BURAYA")

    errors = GraphModel._validate_graph_get_errors(graph)

    assert graph.nodes[0].id in errors
    msg = errors[graph.nodes[0].id]["spreadsheet"]
    assert "bare string" in msg
    assert "AgentGoogleDriveFileInputBlock" in msg


def test_auto_credentials_partial_object_missing_cred_id_rejected():
    """Mehmet's v11-v13 shape: CoPilot finally learned to wrap the ID in
    an object (`{"id": "..."}`), so pydantic's `GoogleDriveFile` schema
    accepts it — but there's still no `_credentials_id`, so
    `_acquire_auto_credentials` in the executor would raise
    "Authentication missing" at run time. Validator must catch this
    before save and tell the author to use the input block."""
    graph = _sheets_graph({"id": "1KAv8hhChef7a5ycn6Al1M4DdkiG_PVcKQ_tYkRpGA-I"})

    errors = GraphModel._validate_graph_get_errors(graph)

    assert graph.nodes[0].id in errors
    msg = errors[graph.nodes[0].id]["spreadsheet"]
    assert "_credentials_id" in msg
    assert "AgentGoogleDriveFileInputBlock" in msg


def test_auto_credentials_empty_credentials_id_rejected():
    """An empty-string `_credentials_id` has the same runtime effect as
    no `_credentials_id` at all — `_acquire_auto_credentials` treats
    falsy cred_id as missing. Validator must reject this too."""
    graph = _sheets_graph(
        {
            "id": "1KAv8hhChef7a5ycn6Al1M4DdkiG_PVcKQ_tYkRpGA-I",
            "_credentials_id": "",
        }
    )

    errors = GraphModel._validate_graph_get_errors(graph)

    assert graph.nodes[0].id in errors
    assert "_credentials_id" in errors[graph.nodes[0].id]["spreadsheet"]


def test_auto_credentials_fully_hydrated_object_accepted():
    """Author pre-selected a file via the builder's Drive picker: the
    object carries a real `_credentials_id` plus metadata. Validator
    must NOT flag this — it's the legitimate author-flow shape and
    forking clears `_credentials_id` separately via `stripped_for_export`."""
    graph = _sheets_graph(
        {
            "_credentials_id": "cred-abc-def",
            "id": "1KAv8hhChef7a5ycn6Al1M4DdkiG_PVcKQ_tYkRpGA-I",
            "name": "Q4 Budget",
            "mimeType": "application/vnd.google-apps.spreadsheet",
            "url": "https://docs.google.com/spreadsheets/d/1KAv8…",
        }
    )

    errors = GraphModel._validate_graph_get_errors(graph)

    assert (
        graph.nodes[0].id not in errors
        or "spreadsheet" not in errors[graph.nodes[0].id]
    ), errors


def test_auto_credentials_with_upstream_link_accepted():
    """The correct pattern: an AgentGoogleDriveFileInputBlock feeds its
    `result` output into `GoogleSheetsReadBlock.spreadsheet`. Even with
    no `input_default.spreadsheet`, validator must pass — because the
    link guarantees the value (with `_credentials_id`) arrives at run
    time."""
    from backend.blocks.google.sheets import GoogleSheetsReadBlock
    from backend.blocks.io import AgentGoogleDriveFileInputBlock

    drive_input_node = Node(
        id="00000000-0000-0000-0000-000000000001",
        block_id=AgentGoogleDriveFileInputBlock().id,
        input_default={
            "name": "spreadsheet_input",
            "title": "Select Spreadsheet",
            "allowed_views": ["SPREADSHEETS"],
        },
    )
    sheets_node = Node(
        id="00000000-0000-0000-0000-000000000002",
        block_id=GoogleSheetsReadBlock().id,
        input_default={"range": "Sheet1!A1:B2"},  # spreadsheet omitted on purpose
    )
    graph = Graph(
        id="test-graph",
        name="Test",
        description="Test",
        nodes=[drive_input_node, sheets_node],
        links=[
            Link(
                source_id=drive_input_node.id,
                source_name="result",
                sink_id=sheets_node.id,
                sink_name="spreadsheet",
            )
        ],
    )

    errors = GraphModel._validate_graph_get_errors(graph)

    assert (
        sheets_node.id not in errors or "spreadsheet" not in errors[sheets_node.id]
    ), errors


def test_auto_credentials_unset_does_not_emit_double_error():
    """If the field is missing AND not linked, the existing required-field
    check — not our new rule — owns the error. Drive fields default to
    None so they aren't required, meaning validator should simply emit
    nothing for `spreadsheet` here."""
    from backend.blocks.google.sheets import GoogleSheetsReadBlock

    node = Node(
        id="00000000-0000-0000-0000-000000000001",
        block_id=GoogleSheetsReadBlock().id,
        input_default={"range": "Sheet1!A1:B2"},
    )
    graph = Graph(
        id="test-graph",
        name="Test",
        description="Test",
        nodes=[node],
        links=[],
    )

    errors = GraphModel._validate_graph_get_errors(graph)

    assert node.id not in errors or "spreadsheet" not in errors[node.id], errors


def test_auto_credentials_bare_string_does_not_over_match_non_auto_fields():
    """Sanity: a non-auto-credential field on the same node with a bare
    string value must NOT be flagged by the auto-credentials rule. The
    `range` field is a plain string — validator should leave it alone."""
    graph = _sheets_graph(
        {
            "_credentials_id": "cred-abc",
            "id": "file-id",
            "mimeType": "application/vnd.google-apps.spreadsheet",
        }
    )

    errors = GraphModel._validate_graph_get_errors(graph)

    # spreadsheet is fine (fully hydrated), range is a plain string (fine)
    assert graph.nodes[0].id not in errors, errors


def test_auto_credentials_error_on_every_bad_node_independently():
    """Mehmet's real graph had THREE Drive-consuming blocks in one graph,
    each with the same anti-pattern (Sheets x2, Docs, SheetsUpdate in
    v13 — actually 3 Sheets-family nodes + Docs). The validator must
    flag each separately; it must not stop at the first bad one."""
    from backend.blocks.google.sheets import (
        GoogleSheetsReadBlock,
        GoogleSheetsUpdateCellBlock,
    )

    bad1 = Node(
        id="00000000-0000-0000-0000-000000000001",
        block_id=GoogleSheetsReadBlock().id,
        input_default={
            "spreadsheet": "bare-id-1",
            "range": "Sheet1!A1",
        },
    )
    bad2 = Node(
        id="00000000-0000-0000-0000-000000000002",
        block_id=GoogleSheetsUpdateCellBlock().id,
        input_default={
            "spreadsheet": {"id": "partial-object-only"},
            "cell": "A1",
            "value_input_option": "RAW",
        },
    )
    graph = Graph(
        id="test-graph",
        name="Test",
        description="Test",
        nodes=[bad1, bad2],
        links=[],
    )

    errors = GraphModel._validate_graph_get_errors(graph)

    assert bad1.id in errors, errors
    assert "bare string" in errors[bad1.id]["spreadsheet"]
    assert bad2.id in errors
    assert "_credentials_id" in errors[bad2.id]["spreadsheet"]


def test_auto_credentials_non_picker_format_gets_generic_remediation():
    """Defence against future regression: if a block ever exposes an
    auto-credentials field whose `format` isn't `google-drive-picker`,
    the validator must still flag the same bad shapes but the error
    text must NOT reference AgentGoogleDriveFileInputBlock (which is
    Drive-specific). Otherwise we'd ship misleading guidance the moment
    another provider gets its own picker. We simulate the future case
    by patching get_field_schema on a real block."""
    from backend.blocks.google.sheets import GoogleSheetsReadBlock

    graph = _sheets_graph({"id": "only-id-no-creds"})

    sheets_schema = GoogleSheetsReadBlock.Input
    real_get_field_schema = sheets_schema.get_field_schema

    def mock_get_field_schema(name: str):
        schema = real_get_field_schema(name)
        if name == "spreadsheet":
            schema = {**schema, "format": "future-provider-picker"}
        return schema

    with patch.object(
        sheets_schema, "get_field_schema", staticmethod(mock_get_field_schema)
    ):
        errors = GraphModel._validate_graph_get_errors(graph)

    assert graph.nodes[0].id in errors
    msg = errors[graph.nodes[0].id]["spreadsheet"]
    # Still catches the missing-creds anti-pattern
    assert "_credentials_id" in msg
    # But does NOT mention the Drive-specific block name
    assert "AgentGoogleDriveFileInputBlock" not in msg
    assert "Google Drive" not in msg


def test_auto_credentials_validator_ignores_regular_credentials_fields():
    """Regression guard: blocks with regular `credentials: CredentialsMetaInput`
    fields (GmailSendBlock, AITextGeneratorBlock, etc.) must NOT be
    flagged by this rule — it applies only to auto-credentials fields
    derived via `GoogleDriveFileField` (or any future picker-sourced
    auto-credentials field)."""
    from backend.blocks.google.gmail import GmailSendBlock

    gmail_block = GmailSendBlock()
    node = Node(
        id="00000000-0000-0000-0000-000000000001",
        block_id=gmail_block.id,
        input_default={
            "to": ["user@example.com"],
            "subject": "hi",
            "body": "hello",
        },
    )
    graph = Graph(
        id="test-graph",
        name="Test",
        description="Test",
        nodes=[node],
        links=[],
    )

    errors = GraphModel._validate_graph_get_errors(graph)

    # Gmail's `credentials` field is a regular CredentialsMetaInput, not
    # an auto-credentials picker field. No auto-credentials error should
    # be emitted. (Existing credential-availability validation happens
    # elsewhere in the execution path, not here.)
    node_err = errors.get(node.id, {})
    assert "AgentGoogleDriveFileInputBlock" not in " ".join(node_err.values()), (
        f"Unexpected Drive-picker remediation on a non-auto-credentials "
        f"block: {node_err}"
    )


@pytest.mark.parametrize(
    "bad_value",
    [
        pytest.param(42, id="int"),
        pytest.param(True, id="bool"),
        pytest.param(["1KAv8h", "fileid"], id="list"),
    ],
)
def test_auto_credentials_non_str_non_dict_value_rejected(bad_value):
    """Cursor Low (thread PRRT_kwDOJKSTjM58r5Vu): the validator's
    auto-credential anti-pattern branch only covered `isinstance(value,
    str)` and `isinstance(value, dict)`. Any other type (int, bool,
    list, ...) fell through silently — which later crashes inside
    ``_acquire_auto_credentials`` at execute time when it tries to
    ``.get("_credentials_id")`` on a non-dict.

    Pin the catch-all: any non-str/non-dict value must emit the same
    re-auth guidance pointing at ``AgentGoogleDriveFileInputBlock``."""
    graph = _sheets_graph(bad_value)

    errors = GraphModel._validate_graph_get_errors(graph)

    assert graph.nodes[0].id in errors, f"no error emitted for {bad_value!r}"
    msg = errors[graph.nodes[0].id]["spreadsheet"]
    # Must point the user at the correct fix (the Drive input block).
    assert "AgentGoogleDriveFileInputBlock" in msg


async def _run_boot_pass_with_sql_mocked() -> tuple[AsyncMock, AsyncMock]:
    """Run ``migrate_llm_models`` with both raw-SQL helpers mocked and nothing
    to move. Returns the (execute, query) mocks: the catch-alls go through the
    first, the targeted statements, which return their counts, the second."""
    with (
        patch(
            "backend.data.graph.execute_raw_with_schema",
            new_callable=AsyncMock,
            return_value=0,
        ) as mock_execute,
        patch(
            "backend.data.graph.query_raw_with_schema",
            new_callable=AsyncMock,
            return_value=[],
        ) as mock_query,
    ):
        await migrate_llm_models(next(iter(LLMModel)))
    return mock_execute, mock_query


async def _boot_pass_rewrites() -> set[tuple[bool, str, str]]:
    """(is a preset statement, replacement, stored value) for every rewrite
    the boot pass's targeted statements carry."""
    _, mock_query = await _run_boot_pass_with_sql_mocked()
    # A targeted statement's $2 is its {stored value: replacement} object.
    return {
        ('"agentPresetId"' in call.args[0], replacement, stored_value)
        for call in mock_query.await_args_list
        for stored_value, replacement in json.loads(call.args[2]).items()
    }


@pytest.mark.asyncio
async def test_migrate_llm_models_uses_schema_prefix_placeholder():
    """Regression: migrate_llm_models must use the {schema_prefix} placeholder
    so environments where the Prisma datasource lands in `public` (no
    ?schema=platform on DATABASE_URL) don't blow up with
    `relation "platform.AgentNode" does not exist`."""
    mock_execute, mock_query = await _run_boot_pass_with_sql_mocked()

    calls = mock_execute.await_args_list + mock_query.await_args_list
    assert calls
    for call in calls:
        query_template = call.args[0]
        assert "{schema_prefix}" in query_template, (
            "migrate_llm_models must pass the {schema_prefix} placeholder "
            "to the raw-SQL helpers; hardcoding 'platform.' breaks when "
            "DATABASE_URL has no ?schema= param."
        )
        assert 'platform."AgentNode"' not in query_template


@pytest.mark.asyncio
async def test_migrate_llm_models_runs_four_statements_however_many_slugs():
    """Every API pod runs the boot pass before it serves. Per LLMModel field
    name it runs a targeted statement and a catch-all on each of the two
    tables, so the count does not grow with the map or the blocks: one
    statement per legacy spelling, block and table made it 424 per boot."""
    more_slugs = {
        **LEGACY_MODEL_MAPPINGS,
        **{f"retired-model-{i}": LLMModel.GPT41 for i in range(40)},
    }
    field_names = set(find_llm_model_fields().values())

    for mappings in (LEGACY_MODEL_MAPPINGS, more_slugs):
        with patch("backend.data.graph.LEGACY_MODEL_MAPPINGS", mappings):
            mock_execute, mock_query = await _run_boot_pass_with_sql_mocked()

        statements = mock_execute.await_count + mock_query.await_count
        assert statements == 4 * len(field_names)
        # The map in use reached the statements.
        for call in mock_query.await_args_list:
            assert json.loads(call.args[2]).keys() >= mappings.keys()


@pytest.mark.asyncio
async def test_migrate_llm_models_moves_each_value_in_one_step():
    """One statement moves every legacy spelling, matching each row's value
    as it was before the statement. A replacement that is itself a legacy
    spelling would move a row one step per boot, so no replacement is one."""
    rewrites = await _boot_pass_rewrites()

    replacement_of = {stored: replacement for _, replacement, stored in rewrites}
    assert replacement_of
    chains = sorted(
        f"{stored!r} -> {replacement!r}, itself mapped to "
        f"{replacement_of[replacement]!r}"
        for stored, replacement in replacement_of.items()
        if replacement in replacement_of
    )
    assert not chains, (
        "LEGACY_MODEL_MAPPINGS sends these spellings to a replacement that is "
        "itself a key, so a boot moves them only one step: "
        + "; ".join(chains)
        + ". Repoint each such key to the final replacement in the same change."
    )


@pytest.mark.asyncio
async def test_migrate_llm_models_logs_what_each_statement_moved(caplog):
    """The boot log adds up what the statements report: a targeted statement
    its rows per (stored value, replacement), a catch-all one count."""

    async def targeted(query: str, *args: Any) -> list[dict[str, Any]]:
        rows = 1 if '"agentPresetId"' in query else 2
        return [{"stored": "o3-mini", "replacement": "gpt-6.1-terra", "rows": rows}]

    async def catch_all(query: str, *args: Any) -> int:
        return 3 if '"agentPresetId"' in query else 4

    fallback = LLMModel.GPT41
    with (
        patch(
            "backend.data.graph.query_raw_with_schema",
            new_callable=AsyncMock,
            side_effect=targeted,
        ),
        patch(
            "backend.data.graph.execute_raw_with_schema",
            new_callable=AsyncMock,
            side_effect=catch_all,
        ),
        caplog.at_level(logging.INFO, logger="backend.data.graph"),
    ):
        await migrate_llm_models(fallback)

    assert {
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("LLM model migration moved")
    } == {
        "LLM model migration moved 2 node(s) and 1 preset override(s) from "
        "'o3-mini' to 'gpt-6.1-terra'",
        "LLM model migration moved 4 node(s) and 3 preset override(s) from "
        f"a value outside LLMModel to '{fallback.value}'",
    }


@pytest.mark.asyncio
async def test_migrate_llm_models_keeps_the_first_keys_replacement_for_a_shared_spelling():
    """A spelling two keys share goes to the first key's replacement, as it did
    when each spelling had its own statement."""
    mappings = {
        "o3-mini": LLMModel.GPT6_1_TERRA,
        "openai/o3-mini": LLMModel.GPT6_1_SOL,
    }
    with patch("backend.data.graph.LEGACY_MODEL_MAPPINGS", mappings):
        _, mock_query = await _run_boot_pass_with_sql_mocked()

    sent = [json.loads(call.args[2]) for call in mock_query.await_args_list]
    assert sent
    assert {rewrites["openai/o3-mini"] for rewrites in sent} == {
        LLMModel.GPT6_1_TERRA.value
    }


@pytest.mark.asyncio
async def test_migrate_llm_models_matches_provider_prefixed_legacy_values():
    """Regression: migrate_llm_models must rewrite provider-prefixed stored
    values (e.g. ``anthropic/claude-sonnet-4-20250514``) to the family-aware
    replacement, not let them fall through to the global ``fallback`` model.

    ``LLMModel._missing_`` accepts prefixed inputs at write time, so historical
    rows may carry either the bare or prefixed form."""
    bare_legacy_value = "claude-sonnet-4-20250514"
    expected_replacement = LEGACY_MODEL_MAPPINGS[bare_legacy_value].value
    prefixed_legacy_value = f"anthropic/{bare_legacy_value}"

    rewrites = await _boot_pass_rewrites()

    assert (False, expected_replacement, bare_legacy_value) in rewrites, (
        f"bare legacy slug {bare_legacy_value!r} not rewritten to "
        f"{expected_replacement!r}"
    )
    assert (False, expected_replacement, prefixed_legacy_value) in rewrites, (
        f"provider-prefixed legacy slug {prefixed_legacy_value!r} not "
        f"rewritten to {expected_replacement!r} — prefixed forms must hit the "
        "family-aware pass, not the global fallback."
    )


@pytest.mark.parametrize(
    "stored_value, replacement",
    [
        ("claude-opus-4-1", LLMModel.CLAUDE_4_7_OPUS),
        ("anthropic/claude-opus-4-1", LLMModel.CLAUDE_4_7_OPUS),
        ("anthropic/claude-opus-4.1", LLMModel.CLAUDE_4_7_OPUS),
        ("claude-opus-4-0", LLMModel.CLAUDE_4_7_OPUS),
        ("anthropic/claude-opus-4", LLMModel.CLAUDE_4_7_OPUS),
        ("claude-sonnet-4-0", LLMModel.CLAUDE_4_6_SONNET),
        ("anthropic/claude-sonnet-4", LLMModel.CLAUDE_4_6_SONNET),
    ],
)
@pytest.mark.asyncio
async def test_migrate_llm_models_maps_retired_claude_aliases_to_their_family(
    stored_value: str, replacement: LLMModel
):
    """Anthropic retired these aliases with their snapshots. A stored one
    lands on its family's successor in nodes and presets, and the enum keeps
    refusing it, which is what keeps the copilot's registry gate from sending it."""
    with pytest.raises(ValueError):
        LLMModel(stored_value)

    rewrites = await _boot_pass_rewrites()

    assert (False, replacement.value, stored_value) in rewrites
    assert (True, replacement.value, stored_value) in rewrites


@pytest.mark.parametrize(
    "stored_value, replacement",
    [
        ("o3-mini", LLMModel.GPT6_1_TERRA),
        ("openai/o3-mini", LLMModel.GPT6_1_TERRA),
        ("o1", LLMModel.GPT5_6_SOL),
        ("openai/o1", LLMModel.GPT5_6_SOL),
        ("o1-mini", LLMModel.GPT6_1_TERRA),
        ("openai/o1-mini", LLMModel.GPT6_1_TERRA),
        ("o4-mini", LLMModel.GPT6_1_TERRA),
        ("openai/o4-mini", LLMModel.GPT6_1_TERRA),
        ("gpt-4.1-nano", LLMModel.GPT6_LUNA),
        ("openai/gpt-4.1-nano", LLMModel.GPT6_LUNA),
        ("gpt-5-chat-latest", LLMModel.GPT6_1_SOL),
        ("openai/gpt-5-chat-latest", LLMModel.GPT6_1_SOL),
        ("gpt-5.1-codex", LLMModel.GPT6_1_SOL),
        ("openai/gpt-5.1-codex", LLMModel.GPT6_1_SOL),
        ("gpt-5.3-chat-latest", LLMModel.GPT6_1_SOL),
        ("openai/gpt-5.3-chat-latest", LLMModel.GPT6_1_SOL),
    ],
)
@pytest.mark.asyncio
async def test_migrate_llm_models_moves_shut_down_openai_models_to_their_replacement(
    stored_value: str, replacement: LLMModel
):
    """OpenAI has shut these models down, so a node or preset still naming one
    fails on every run. The boot pass moves it, in either stored spelling, to
    the current model at its price (o1 to its listed gpt-5.6-sol)."""
    rewrites = await _boot_pass_rewrites()

    assert (False, replacement.value, stored_value) in rewrites
    assert (True, replacement.value, stored_value) in rewrites
    assert not {
        target
        for _, target, value in rewrites
        if value == stored_value and target != replacement.value
    }


@pytest.mark.asyncio
async def test_migrate_llm_models_covers_preset_overrides():
    """Regression: migrate_llm_models must also rewrite legacy values stored
    in ``AgentNodeExecutionInputOutput.data`` for preset overrides. The SQL
    migration handles that table, but the boot-time safety net used to skip
    it — leaving stale model values in presets when the SQL migration hadn't
    yet run."""
    mock_execute, mock_query = await _run_boot_pass_with_sql_mocked()

    queries = [
        call.args[0]
        for call in mock_execute.await_args_list + mock_query.await_args_list
    ]
    assert any(
        '"AgentNodeExecutionInputOutput"' in q and 'io."agentPresetId" = p."id"' in q
        for q in queries
    ), (
        "migrate_llm_models must run UPDATEs against AgentNodeExecutionInputOutput "
        "for preset rows, not just AgentNode.constantInput."
    )
    # Both preset statements are bounded to preset rows: without the bound
    # the planner walks the whole execution-I/O table at every boot.
    preset_statements = {q for q in queries if '"AgentNodeExecutionInputOutput"' in q}
    assert len(preset_statements) == 2
    assert all('io."agentPresetId" IS NOT NULL' in q for q in preset_statements)


def test_graph_meta_from_db_carries_org_team():
    """Graph-bound resources (webhooks, presets) inherit the GRAPH's tenant,
    so from_db must surface the row's organizationId/teamId — and exports
    must strip them like user_id."""
    from datetime import datetime

    import prisma.enums
    import prisma.models

    from backend.data.graph import GraphMeta

    row = prisma.models.AgentGraph(
        id="g-org",
        version=1,
        name="Org Graph",
        description="",
        userId="u1",
        ownerType="USER",
        isActive=True,
        createdAt=datetime.now(),
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        organizationId="org-1",
        teamId="team-1",
    )

    meta = GraphMeta.from_db(row)
    assert meta.organization_id == "org-1"
    assert meta.team_id == "team-1"

    model = GraphModel.from_db(row)
    assert model.organization_id == "org-1"
    assert model.team_id == "team-1"

    exported = GraphModel.from_db(row, for_export=True)
    assert exported.organization_id is None
    assert exported.team_id is None


@pytest.mark.asyncio
async def test_delete_graph_scopes_to_active_org(mocker):
    """Regression: ``delete_graph`` accepted ``organization_id`` but silently
    dropped it from the where clause — an org-scoped delete request executed
    tenant-blind."""
    from backend.data.graph import delete_graph

    mock_client = AsyncMock()
    mock_client.delete_many.return_value = 1
    mocker.patch.object(prisma.models.AgentGraph, "prisma", return_value=mock_client)

    await delete_graph("g-1", user_id="u-1", organization_id="org-A")
    where = mock_client.delete_many.call_args.kwargs["where"]
    assert where["id"] == "g-1"
    assert where["userId"] == "u-1"
    assert where["organizationId"] == "org-A"

    await delete_graph("g-1", user_id="u-1")
    where = mock_client.delete_many.call_args.kwargs["where"]
    assert "organizationId" not in where


@pytest.mark.asyncio
async def test_get_graph_org_visibility_where_clause(mocker):
    """With an active org, get_graph must use the membership predicate —
    a member can open any graph the list endpoints show them — instead of
    strict userId ownership."""
    mock_client = AsyncMock()
    mock_client.find_first.return_value = None
    store_client = AsyncMock()
    store_client.find_first.return_value = None
    lib_client = AsyncMock()
    lib_client.find_first.return_value = None
    mocker.patch.object(prisma.models.AgentGraph, "prisma", return_value=mock_client)
    mocker.patch.object(
        prisma.models.StoreListingVersion, "prisma", return_value=store_client
    )
    mocker.patch.object(prisma.models.LibraryAgent, "prisma", return_value=lib_client)
    mocker.patch(
        "backend.data.graph.get_user_team_ids",
        AsyncMock(return_value=["team-a"]),
    )

    await get_graph("g-1", None, user_id="u-1", organization_id="org-1")

    where = mock_client.find_first.call_args.kwargs["where"]
    assert "userId" not in where
    assert where["AND"] == [
        {
            "OR": [
                {"organizationId": "org-1", "teamId": None},
                {"organizationId": "org-1", "teamId": {"in": ["team-a"]}},
            ]
        }
    ]


@pytest.mark.asyncio
async def test_get_graph_without_org_keeps_strict_ownership(mocker):
    mock_client = AsyncMock()
    mock_client.find_first.return_value = None
    store_client = AsyncMock()
    store_client.find_first.return_value = None
    lib_client = AsyncMock()
    lib_client.find_first.return_value = None
    mocker.patch.object(prisma.models.AgentGraph, "prisma", return_value=mock_client)
    mocker.patch.object(
        prisma.models.StoreListingVersion, "prisma", return_value=store_client
    )
    mocker.patch.object(prisma.models.LibraryAgent, "prisma", return_value=lib_client)

    await get_graph("g-1", None, user_id="u-1")

    where = mock_client.find_first.call_args.kwargs["where"]
    assert where["userId"] == "u-1"
    assert "AND" not in where


# ============================================================================
# Tests for discriminated credentials aggregation (codex transport hotfix)
#
# A node that has not pinned its discriminator still resolves it at execution
# time: blocks/_base.py builds `self.input_schema(**input_default)`, so pydantic
# fills the schema default. Aggregation must resolve it the same way, or the
# graph advertises credentials the node can never actually use.
#
# The fallback is scoped to fields whose credential TYPE depends on the
# discriminator (discriminator_type_mapping). For those, the un-discriminated
# union is a cross-product that asserts invalid pairs — e.g. (codex, api_key)
# and (openai, oauth2) — neither of which exists. For mapping-only
# discriminators the type set is a singleton, so the union is faithful and is
# deliberately left alone: its aggregated slot key is load-bearing for
# persisted preset and schedule credentials.
# ============================================================================

CODEX_CODEGEN_BLOCK_ID = "86a2a099-30df-47b4-b7e4-34ae5f83e0d5"
AI_STRUCTURED_RESPONSE_BLOCK_ID = "ed55ac19-356e-4243-a6cb-bc599e9b716f"


def _graph_with(nodes: list[NodeModel]) -> GraphModel:
    from datetime import datetime, timezone

    return GraphModel(
        id="agg-graph",
        version=1,
        name="Aggregation",
        description="",
        user_id="u-1",
        created_at=datetime.now(timezone.utc),
        nodes=nodes,
        links=[],
    )


def _node(node_id: str, block_id: str, input_default: dict[str, Any]) -> NodeModel:
    return NodeModel(
        id=node_id,
        block_id=block_id,
        input_default=input_default,
        graph_id="agg-graph",
        graph_version=1,
    )


def _slots(graph: GraphModel) -> dict[str, tuple[set[str], set[str], bool]]:
    schema = graph.credentials_input_schema
    required = set(schema["required"])
    return {
        key: (
            {getattr(p, "value", p) for p in prop["credentials_provider"]},
            set(prop["credentials_types"]),
            key in required,
        )
        for key, prop in schema["properties"].items()
    }


def test_codegen_without_transport_resolves_to_schema_default():
    """The discriminator defaults to openai_api, so the slot must be OpenAI
    only. Advertising codex here let a non-entitled user see a required
    credential for a plan-gated provider they cannot connect."""
    graph = _graph_with([_node("n1", CODEX_CODEGEN_BLOCK_ID, {"prompt": "hi"})])

    assert _slots(graph) == {
        "openai_api_key_credentials": ({"openai"}, {"api_key"}, True)
    }


def test_codegen_with_linked_transport_does_not_assume_schema_default():
    graph = _graph_with([_node("n1", CODEX_CODEGEN_BLOCK_ID, {"prompt": "hi"})])
    graph.links = [
        Link(
            source_id="source",
            sink_id="n1",
            source_name="value",
            sink_name="transport",
        )
    ]

    assert _slots(graph) == {
        "codex-openai_api_key-oauth2_credentials": (
            {"codex", "openai"},
            {"api_key", "oauth2"},
            True,
        )
    }


def test_multi_provider_bindings_keep_empty_and_optional_inputs():
    required = _node("required", CODEX_CODEGEN_BLOCK_ID, {"prompt": "hi"})
    optional = _node("optional", CODEX_CODEGEN_BLOCK_ID, {"prompt": "hi"})
    optional.metadata = {"credentials_optional": True}
    graph = _graph_with([required, optional])
    graph.links = [
        Link(
            source_id="source",
            sink_id=node.id,
            source_name="value",
            sink_name="transport",
        )
        for node in graph.nodes
    ]

    fields = graph.credentials_input_schema["properties"]
    assert fields["codex-openai_api_key-oauth2_credentials"]["credential_bindings"] == [
        {"node_id": "optional", "field_name": "credentials", "required": False},
        {"node_id": "required", "field_name": "credentials", "required": True},
    ]


def test_optional_steps_keep_their_own_keys_when_a_run_leaves_a_field_out():
    from backend.blocks.tavily.search import TavilySearchBlock

    def key(credentials_id: str) -> dict[str, str]:
        return {"id": credentials_id, "provider": "tavily", "type": "api_key"}

    tavily = TavilySearchBlock().id
    required = _node("required", tavily, {"credentials": key("shared")})
    optional = _node("optional", tavily, {"credentials": key("shared")})
    optional.metadata = {"credentials_optional": True}
    unset = _node("unset", tavily, {})
    unset.metadata = {"credentials_optional": True}
    graph = _graph_with([required, optional, unset])
    [field] = graph.credentials_input_schema["required"]

    assert graph.optional_step_credentials_masks({}) == {
        "optional": {"credentials": key("shared")}
    }
    # A key the run sends fills every step, so nothing is added.
    assert graph.optional_step_credentials_masks({field: key("other")}) == {}


def test_optional_only_fields_leave_saved_keys_unread():
    from backend.blocks.tavily.search import TavilySearchBlock

    optional = _node(
        "optional",
        TavilySearchBlock().id,
        {"credentials": {"id": "stale", "provider": "tavily", "type": "api_key"}},
    )
    optional.metadata = {"credentials_optional": True}

    assert _graph_with([optional]).optional_step_credentials_masks({}) == {}


def test_codegen_with_explicit_openai_transport_matches_default_case():
    graph = _graph_with(
        [
            _node(
                "n1",
                CODEX_CODEGEN_BLOCK_ID,
                {"prompt": "hi", "transport": "openai_api"},
            )
        ]
    )

    assert _slots(graph) == {
        "openai_api_key_credentials": ({"openai"}, {"api_key"}, True)
    }


def test_codegen_with_codex_transport_yields_codex_slot():
    graph = _graph_with(
        [
            _node(
                "n1",
                CODEX_CODEGEN_BLOCK_ID,
                {"prompt": "hi", "transport": "codex_app_server"},
            )
        ]
    )

    assert _slots(graph) == {"codex_oauth2_credentials": ({"codex"}, {"oauth2"}, True)}


def test_autopilot_codex_credentials_slot_is_not_required():
    """Otto's codex_credentials declares default=None, so the graph must
    not demand it — the block falls back to the platform transport."""
    graph = _graph_with([_node("n1", AUTOPILOT_BLOCK_ID, {"prompt": "hi"})])

    assert _slots(graph) == {"codex_oauth2_credentials": ({"codex"}, {"oauth2"}, False)}


# Some saved MCP Tool steps carry `credentials_optional`; others don't.
@pytest.mark.parametrize(
    "metadata", [{}, {"credentials_optional": True}], ids=["unmarked", "marked"]
)
def test_a_run_need_not_name_an_mcp_tool_steps_credential(metadata: dict):
    """Its server often needs none, and the step says when it does, so a run
    form must not wait for a credential that may not exist."""
    node = _node("n1", MCPToolBlock().id, {"server_url": "https://mcp.example/mcp"})
    node.metadata = metadata

    slots = _slots(_graph_with([node]))

    assert [required for _, _, required in slots.values()] == [False]


def test_codex_transport_node_merges_with_autopilot_codex_slot():
    """Both resolve to (codex, oauth2), so they share one slot instead of
    presenting the user two separate codex rows."""
    graph = _graph_with(
        [
            _node("n1", AUTOPILOT_BLOCK_ID, {"prompt": "hi"}),
            _node(
                "n2",
                CODEX_CODEGEN_BLOCK_ID,
                {"prompt": "hi", "transport": "codex_app_server"},
            ),
        ]
    )

    slots = _slots(graph)
    assert list(slots) == ["codex_oauth2_credentials"]
    # Required because the CodeGen node requires it, even though Otto's is optional.
    assert slots["codex_oauth2_credentials"] == ({"codex"}, {"oauth2"}, True)


def test_unlinked_codex_transport_requires_both_receiving_inputs():
    graph = _graph_with(
        [
            _node("n1", AUTOPILOT_BLOCK_ID, {"transport": "codex_app_server"}),
            _node("n2", CODEX_CODEGEN_BLOCK_ID, {"transport": "codex_app_server"}),
        ]
    )
    schema = graph.credentials_input_schema
    assert schema["required"] == ["codex_oauth2_credentials"]
    field = schema["properties"]["codex_oauth2_credentials"]
    assert field["credential_bindings"] == [
        {"node_id": "n1", "field_name": "codex_credentials", "required": True},
        {"node_id": "n2", "field_name": "credentials", "required": True},
    ]


def test_llm_block_union_is_left_intact_without_model():
    """Remote providers keep their union slot; local Ollama needs no slot."""
    from backend.blocks.llm import AITextGeneratorBlock

    graph = _graph_with([_node("n1", AITextGeneratorBlock().id, {"prompt": "hi"})])

    slots = _slots(graph)
    assert list(slots) == [
        "aiml_api-anthropic-groq-llama_api-ollama-open_router-openai-v0_api_key_credentials"
    ], (
        "Saved presets and triggers store credentials under this name. When a "
        "provider joins the AI blocks, map the new name to it in data/model.py."
    )
    providers, types, required = slots[list(slots)[0]]
    assert providers == {
        "aiml_api",
        "anthropic",
        "groq",
        "llama_api",
        "ollama",
        "open_router",
        "openai",
        "v0",
        "xai",
    }
    assert types == {"api_key"}
    assert required is True


def test_an_openai_or_xai_field_does_not_take_the_openai_fields_name():
    from backend.data.model import CredentialsFieldInfo

    def field(*providers: str) -> CredentialsFieldInfo:
        return CredentialsFieldInfo(
            credentials_provider=frozenset(providers),
            credentials_types=frozenset({"api_key"}),
        )

    combined = CredentialsFieldInfo.combine(
        (field("openai"), "one"), (field("openai", "xai"), "either")
    )

    assert set(combined) == {
        "openai_api_key_credentials",
        "openai-xai_api_key_credentials",
    }


def test_a_fixed_xai_model_gets_its_own_slot():
    from backend.blocks.llm import AITextGeneratorBlock

    node = _node("n1", AITextGeneratorBlock().id, {"prompt": "hi", "model": "grok-4.7"})

    slots = _slots(_graph_with([node]))

    assert slots == {"xai_api_key_credentials": ({"xai"}, {"api_key"}, True)}


def test_llm_block_with_model_discriminates_normally():
    from backend.blocks.llm import AITextGeneratorBlock

    graph = _graph_with(
        [_node("n1", AITextGeneratorBlock().id, {"prompt": "hi", "model": "gpt-4o"})]
    )

    assert _slots(graph) == {
        "openai_api_key_credentials": ({"openai"}, {"api_key"}, True)
    }


def test_llm_block_with_ollama_model_contributes_no_credential():
    from backend.blocks.llm import AITextGeneratorBlock

    graph = _graph_with(
        [
            _node(
                "n1",
                AITextGeneratorBlock().id,
                {"prompt": "hi", "model": "llama3.3"},
            )
        ]
    )

    assert _slots(graph) == {}


def test_only_known_blocks_use_discriminator_type_mapping():
    """Guard on the fallback's trigger condition. If a new block adds
    discriminator_type_mapping, it silently inherits schema-default
    discrimination — this test forces that to be a conscious decision."""
    from backend.blocks import load_all_blocks

    users = set()
    construction_failures: list[str] = []
    for block_cls in load_all_blocks().values():
        try:
            block = block_cls()
        except Exception as e:
            # Never skip silently: an excluded block is one this guard did not
            # actually check, so the assertion below could pass while a new
            # block quietly adopts schema-default discrimination.
            construction_failures.append(f"{block_cls.__name__}: {e!r}")
            continue
        rendered = block.input_schema.get_credentials_fields()
        for name, info in block.input_schema.get_credentials_fields_info().items():
            if name in rendered and info.discriminator_type_mapping:
                users.add((block.name, name))

    assert not construction_failures, (
        "blocks failed to construct, so they were not covered by this guard: "
        + "; ".join(construction_failures)
    )
    assert users == {("CodeGenerationBlock", "credentials")}


def test_graph_credential_slots_agree_with_executor_defaults():
    """The graph schema must not advertise a provider the executor cannot
    select. For every discriminated credentials field, the providers offered
    for an unpinned node must be reachable from the block's own default."""
    from backend.blocks import load_all_blocks

    construction_failures: list[str] = []
    for block_cls in load_all_blocks().values():
        try:
            block = block_cls()
        except Exception as e:
            construction_failures.append(f"{block_cls.__name__}: {e!r}")
            continue
        rendered = block.input_schema.get_credentials_fields()
        info = block.input_schema.get_credentials_fields_info()
        for name in rendered:
            field = info[name]
            if not field.discriminator_type_mapping:
                continue
            default = block.input_schema.jsonschema()["properties"][
                field.discriminator
            ].get("default")
            expected = field.discriminate(default)
            graph = _graph_with([_node("n1", block.id, {})])
            for providers, types, _ in _slots(graph).values():
                assert providers == {
                    getattr(p, "value", p) for p in expected.provider
                }, f"{block.name}.{name} advertises unreachable providers"
                assert types == set(expected.supported_types)

    assert not construction_failures, (
        "blocks failed to construct, so they were not covered by this guard: "
        + "; ".join(construction_failures)
    )


def test_unmapped_discriminator_value_contributes_no_credential():
    """Otto's `platform` transport is deliberately absent from
    `discriminator_mapping` because it needs no credential. Discriminating on
    it raises ("is not supported. It may have been deprecated"), and this runs
    inside the `credentials_input_schema` computed_field — so an unguarded
    call crashed schema generation for any graph containing a node saved with
    the default transport."""
    graph = _graph_with(
        [
            _node(
                "n1",
                AUTOPILOT_BLOCK_ID,
                {"prompt": "hi", "transport": "platform"},
            )
        ]
    )

    slots = _slots(graph)

    # The node asks for nothing, so it adds no credential slot at all.
    assert slots == {}


def test_unmapped_discriminator_on_a_required_credential_still_raises():
    """The skip above is scoped to optional credentials fields on purpose.

    A node pinned to a model since removed from the catalog also lands on an
    unmapped discriminator value, but there the credential is required and the
    node is simply broken. `discriminate()` raising is what surfaces the
    actionable "may have been deprecated" message; skipping would drop the
    slot silently, and the run form would never ask for the key.
    """
    graph = _graph_with(
        [
            _node(
                "n1",
                AI_STRUCTURED_RESPONSE_BLOCK_ID,
                {"prompt": "hi", "model": "a-model-that-was-retired"},
            )
        ]
    )

    with pytest.raises(ValueError, match="may have been deprecated"):
        _slots(graph)


def test_mapped_discriminator_value_still_yields_its_slot():
    graph = _graph_with(
        [
            _node(
                "n1",
                AUTOPILOT_BLOCK_ID,
                {"prompt": "hi", "transport": "codex_app_server"},
            )
        ]
    )

    providers = {p for providers, _, _ in _slots(graph).values() for p in providers}

    assert providers == {"codex"}


# ============================================================================
# Tests for the credentials-discriminator dependency check
# (a node saved before a block gained a discriminator carries a credential
# and no discriminator value — that shape must stay valid)
# ============================================================================


_LEGACY_CODEX_META = {
    "id": "11111111-1111-1111-1111-111111111111",
    "provider": "codex",
    "type": "oauth2",
    "title": "My ChatGPT",
}


def _autopilot_graph(input_default: dict) -> Graph:
    """Build a 1-node Otto graph with whatever input shape the test pins."""
    node = Node(
        id="00000000-0000-0000-0000-0000000000a1",
        block_id=AUTOPILOT_BLOCK_ID,
        input_default=input_default,
    )
    return Graph(
        id="autopilot-graph",
        name="Test",
        description="Test",
        nodes=[node],
        links=[],
    )


@pytest.mark.parametrize("for_run", [False, True])
def test_legacy_autopilot_node_without_transport_is_valid(for_run: bool):
    """Every Otto node saved before `transport` existed has a codex
    connection and no transport. Making `codex_credentials` depend on
    `transport` turned that shape into "Requires transport to be set" — a 400
    on save *and* on execute, naming a field the user's exported JSON does not
    contain. The startup backfill only repairs rows already in the database,
    so imports and older API clients would have stayed broken permanently.

    Both fields are optional, so "unset" is a legal state and the block
    decides what it means (an attached connection is the choice).
    """
    graph = _autopilot_graph(
        {"prompt": "do a thing", "codex_credentials": _LEGACY_CODEX_META}
    )

    errors = GraphModel._validate_graph_get_errors(graph, for_run=for_run)

    assert errors.get(graph.nodes[0].id, {}) == {}, errors


@pytest.mark.parametrize(
    "transport", [AutoPilotTransport.PLATFORM, AutoPilotTransport.CODEX_APP_SERVER]
)
def test_autopilot_node_with_an_explicit_transport_is_valid(
    transport: AutoPilotTransport,
):
    """The migrated shape keeps validating, on both branches."""
    graph = _autopilot_graph(
        {
            "prompt": "do a thing",
            "transport": transport.value,
            "codex_credentials": _LEGACY_CODEX_META,
        }
    )

    errors = GraphModel._validate_graph_get_errors(graph, for_run=True)

    assert errors.get(graph.nodes[0].id, {}) == {}, errors


def test_linked_llm_model_preserves_required_legacy_credential_slot():
    from backend.blocks.llm import AITextGeneratorBlock

    graph = _graph_with(
        [_node("n1", AITextGeneratorBlock().id, {"prompt": "hi", "model": "llama3.3"})]
    )
    graph.links = [
        Link(source_id="source", sink_id="n1", source_name="value", sink_name="model")
    ]

    slots = _slots(graph)
    assert list(slots) == [
        "aiml_api-anthropic-groq-llama_api-ollama-open_router-openai-v0_api_key_credentials"
    ]
    assert next(iter(slots.values()))[2] is True
    field = graph.credentials_input_schema["properties"][next(iter(slots))]
    assert field["credential_bindings"] == [
        {"node_id": "n1", "field_name": "credentials", "required": True}
    ]


@pytest.fixture(autouse=True)
def _mock_grants_prisma():
    """No-grant baseline for graph access checks.

    ``get_graph``'s team-grant fallback and ``validate_graph_execution_permissions``
    both call ``resolve_graph_grants``, which queries ``backend.data.grants.prisma``.
    The get_graph/validate tests mock the AgentGraph/StoreListingVersion/LibraryAgent
    clients but not this one, so without a patch the grant lookup hits the real,
    unconnected client. Return no grant rows so the no-grant path is explicit;
    tests that exercise grants patch this themselves.
    """
    with patch("backend.data.grants.prisma") as mock_grants_prisma:
        mock_grants_prisma.agentgraphgrant.find_many = AsyncMock(return_value=[])
        yield mock_grants_prisma


@pytest.mark.asyncio
async def test_fork_graph_separates_source_and_target_tenancy(mocker):
    import backend.data.graph as graph_db

    source = MagicMock(id="g1", version=1, name="Shared agent")
    source_get_mock = mocker.patch.object(
        graph_db, "get_graph", new=AsyncMock(return_value=source)
    )
    create_mock = mocker.patch.object(
        graph_db, "_create_graph_with_barriers", new=AsyncMock()
    )

    result = await graph_db.fork_graph(
        "g1",
        1,
        "viewer",
        organization_id="target-org",
        team_id="target-team",
        source_organization_id="source-org",
        source_team_id=None,
    )

    assert result is source
    source_get_mock.assert_awaited_once_with(
        "g1",
        1,
        user_id="viewer",
        organization_id="source-org",
        team_id=None,
        for_export=True,
    )
    source.reassign_ids.assert_called_once_with(
        user_id="viewer", reassign_graph_id=True
    )
    source.validate_graph.assert_called_once_with(for_run=False)
    create_mock.assert_awaited_once_with(
        source,
        "viewer",
        organization_id="target-org",
        team_id="target-team",
    )


@pytest.mark.asyncio
async def test_get_graph_tries_every_covering_grant_until_one_resolves() -> None:
    requester_id = "team-user"
    graph_id = "graph-id"
    active_v3 = _make_mock_db_graph("owner-user")
    active_v3.version = 3
    pinned_v2 = _make_mock_db_graph("owner-user")
    pinned_v2.version = 2
    expected = MagicMock(name="PinnedGraphModel")
    follow_latest = MagicMock(
        organizationId="org-1",
        followLatest=True,
        agentGraphVersion=1,
    )
    pinned = MagicMock(
        organizationId="org-1",
        followLatest=False,
        agentGraphVersion=2,
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.StoreListingVersion.prisma") as mock_slv_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.resolve_graph_grants",
            new_callable=AsyncMock,
            return_value=[follow_latest, pinned],
        ),
        patch("backend.data.graph.GraphModel.from_db", return_value=expected),
    ):
        mock_ag_prisma.return_value.find_first = AsyncMock(
            side_effect=[None, active_v3, pinned_v2]
        )
        mock_slv_prisma.return_value.find_first = AsyncMock(return_value=None)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)

        result = await get_graph(
            graph_id=graph_id,
            version=2,
            user_id=requester_id,
        )

    assert result is expected
    assert mock_ag_prisma.return_value.find_first.await_count == 3


@pytest.mark.asyncio
async def test_validate_execution_permissions_accepts_later_matching_grant() -> None:
    requester_id = "team-user"
    graph_id = "graph-id"
    graph_version = 2
    mock_graph = MagicMock(
        userId="owner-user",
        organizationId="matching-org",
        isActive=True,
    )
    wrong_org = MagicMock(
        organizationId="wrong-org",
        followLatest=False,
        agentGraphVersion=graph_version,
    )
    matching = MagicMock(
        organizationId="matching-org",
        followLatest=False,
        agentGraphVersion=graph_version,
    )

    with (
        patch("backend.data.graph.AgentGraph.prisma") as mock_ag_prisma,
        patch("backend.data.graph.LibraryAgent.prisma") as mock_lib_prisma,
        patch(
            "backend.data.graph.resolve_graph_grants",
            new_callable=AsyncMock,
            return_value=[wrong_org, matching],
        ),
        patch(
            "backend.data.graph.is_graph_published_in_marketplace",
            new_callable=AsyncMock,
            return_value=False,
        ) as mock_is_published,
    ):
        mock_ag_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)

        await validate_graph_execution_permissions(
            user_id=requester_id,
            graph_id=graph_id,
            graph_version=graph_version,
        )

    mock_is_published.assert_not_awaited()


def _graph(name: str, graph_id: str | None = None, **kwargs) -> Graph:
    return Graph(
        id=graph_id or str(uuid4()),
        name=name,
        description="",
        nodes=[],
        links=[],
        **kwargs,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_create_graph_refuses_a_version_under_another_users_graph_id(
    server: SpinTestServer,
):
    """A graph ID belongs to whoever created it, for the graph and its sub-graphs."""
    owner = await create_test_user()
    other = await create_test_user(alt_user=True)
    owned = await db_create_graph(_graph("owned"), owner.id)

    with pytest.raises(NotFoundError):
        await db_create_graph(_graph("other's", graph_id=owned.id), other.id)

    with pytest.raises(NotFoundError):
        await db_create_graph(
            _graph(
                "their own graph",
                sub_graphs=[BaseGraph(id=owned.id, name="other's", description="")],
            ),
            other.id,
        )

    rows = await AgentGraph.prisma().find_many(where={"id": owned.id})
    assert [(row.version, row.userId) for row in rows] == [(1, owner.id)]

    # The owner's own next save still lands, as the next version.
    second = await db_create_graph(_graph("owned v2", graph_id=owned.id), owner.id)
    assert second.version == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_a_graph_ids_owner_is_the_owner_of_its_first_version(
    server: SpinTestServer,
):
    """A graph ID stays its creator's, whoever owns a later version of it. The
    other owner is in the workspace the graph is in: a version's owner must
    be."""
    owner = await create_test_user()
    other = await create_test_user(alt_user=True)
    owned = await db_create_graph(_graph("owned"), owner.id)
    await prisma.models.OrgMember.prisma().upsert(
        where={"orgId_userId": {"orgId": owned.organization_id, "userId": other.id}},
        data={
            "create": {
                "orgId": owned.organization_id,
                "userId": other.id,
                "status": "ACTIVE",
            },
            "update": {"status": "ACTIVE"},
        },
    )
    await prisma.models.TeamMember.prisma().upsert(
        where={"teamId_userId": {"teamId": owned.team_id, "userId": other.id}},
        data={
            "create": {"teamId": owned.team_id, "userId": other.id, "status": "ACTIVE"},
            "update": {"status": "ACTIVE"},
        },
    )
    await AgentGraph.prisma().create(
        data={
            # In the first version's workspace, as every version of a graph is.
            "organizationId": owned.organization_id,
            "teamId": owned.team_id,
            "id": owned.id,
            "version": 2,
            "name": "owned",
            "description": "",
            "isActive": True,
            "userId": other.id,
        }
    )

    assert not await is_others_graph(owned.id, owner.id)
    assert await is_others_graph(owned.id, other.id)
    saved = await db_create_graph(_graph("owned v3", graph_id=owned.id), owner.id)
    assert (saved.version, saved.user_id) == (3, owner.id)


@pytest.mark.asyncio(loop_scope="session")
async def test_create_graph_appends_after_the_latest_version_it_finds(
    server: SpinTestServer,
):
    """The stored version number is the database's, never the request's."""
    owner = await create_test_user()
    first = await db_create_graph(_graph("versioned"), owner.id)

    requested = _graph("versioned", graph_id=first.id, version=7)
    saved = await db_create_graph(requested, owner.id)

    assert saved.version == first.version + 1
    assert requested.version == first.version + 1


@pytest.mark.asyncio(loop_scope="session")
async def test_update_graph_in_library_forks_another_users_graph(
    server: SpinTestServer,
):
    """Editing a workflow the caller does not own saves the caller's own copy."""
    owner = await create_test_user()
    other = await create_test_user(alt_user=True)
    owned = await db_create_graph(_graph("installed"), owner.id)

    edited = _graph("installed, edited", graph_id=owned.id, version=owned.version)
    forked, library_agent = await library_db.update_graph_in_library(edited, other.id)

    assert forked.id != owned.id
    assert forked.user_id == other.id
    assert forked.forked_from_id == owned.id
    assert forked.forked_from_version == owned.version
    assert library_agent.graph_id == forked.id

    rows = await AgentGraph.prisma().find_many(where={"id": owned.id})
    assert [(row.version, row.userId) for row in rows] == [(1, owner.id)]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_copy_saved_without_a_workspace_lands_with_its_entry_in_the_default_team(
    server: SpinTestServer,
):
    """Saved without a workspace, the caller's copy goes to their default team
    together with its library entry, which defaults there: never a graph left
    outside its own entry's workspace."""
    owner = await create_test_user()
    other = await create_test_user(alt_user=True)
    owned = await db_create_graph(_graph("installed"), owner.id)

    edited = _graph("installed, edited", graph_id=owned.id, version=owned.version)
    forked, library_agent = await library_db.update_graph_in_library(edited, other.id)

    default_team = await get_user_default_team(other.id)
    assert default_team[0] is not None
    saved = await AgentGraph.prisma().find_unique(
        where={"graphVersionId": {"id": forked.id, "version": forked.version}}
    )
    entry = await LibraryAgent.prisma().find_unique(where={"id": library_agent.id})
    assert saved is not None and entry is not None
    assert (saved.organizationId, saved.teamId) == default_team
    assert (entry.organizationId, entry.teamId) == default_team


@pytest.mark.asyncio(loop_scope="session")
async def test_create_graph_rejects_unsafe_pin_names(server: SpinTestServer):
    """The store path refuses a graph whose node input-default key or link name
    carries an unsafe dynamic object-attribute token, so one never persists.

    The base of each token is a real input field, so graph validation — which
    inspects base names, not the flattened tokens — would pass it on.
    """
    # Local import: the module-level name `create_graph` is taken by a
    # CreateGraph request object throughout this file.
    from backend.data.graph import create_graph as create_graph_db

    value_block = StoreValueBlock().id
    node_a, node_b = str(uuid4()), str(uuid4())

    # Unsafe token in a node input-default key.
    bad_input = Graph(
        name="bad-input",
        description="",
        nodes=[
            Node(
                id=node_a,
                block_id=value_block,
                input_default={"input_@___class__": "x"},
            )
        ],
        links=[],
    )
    with pytest.raises(ValueError, match="unsafe object attribute"):
        await create_graph_db(bad_input, DEFAULT_USER_ID)

    # Unsafe token in a link sink name.
    bad_link = Graph(
        name="bad-link",
        description="",
        nodes=[
            Node(id=node_a, block_id=value_block),
            Node(id=node_b, block_id=value_block),
        ],
        links=[
            Link(
                source_id=node_a,
                sink_id=node_b,
                source_name="output",
                sink_name="input_@___class__",
            )
        ],
    )
    with pytest.raises(ValueError, match="unsafe object attribute"):
        await create_graph_db(bad_link, DEFAULT_USER_ID)

    bad_link.links[0].sink_name = "input"
    for name, error in [
        ("output_@___class__", "unsafe object attribute"),
        ("output_$_10001", "out of range"),
    ]:
        bad_link.links[0].source_name = name
        with pytest.raises(ValueError, match=error):
            await create_graph_db(bad_link, DEFAULT_USER_ID)

    # Nothing was written by these refusals.
    for refused in (bad_input, bad_link):
        assert (
            await get_graph(refused.id, refused.version, user_id=DEFAULT_USER_ID)
        ) is None


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("location", ["source", "sink", "default"])
async def test_create_graph_charges_list_padding_only_for_input_pins(
    server: SpinTestServer, location: str
):
    path = "_$_0_$_10000"
    block_id = StoreValueBlock().id
    source = Node(block_id=block_id)
    sink = Node(block_id=block_id)
    link = Link(
        source_id=source.id,
        source_name="output" + (path if location == "source" else ""),
        sink_id=sink.id,
        sink_name="input" + (path if location == "sink" else ""),
    )
    if location == "default":
        sink.input_default["input" + path] = None
    graph = Graph(
        name="nested lists", description="", nodes=[source, sink], links=[link]
    )
    if location == "source":
        saved = await db_create_graph(graph, DEFAULT_USER_ID)
        selector = saved.links[0].source_name
        assert selector == "output" + path
        assert (
            parse_execution_output(("output", [list(range(10001))]), selector) == 10000
        )
    else:
        with pytest.raises(ValueError, match="padding exceeds"):
            await db_create_graph(graph, DEFAULT_USER_ID)


@pytest.mark.asyncio(loop_scope="session")
async def test_create_graph_checks_pin_names_and_the_owner_before_any_write(
    server: SpinTestServer,
):
    """A re-save of an existing graph ID passes both checks before anything is
    written, sub-graphs included, and the owner's clean save still lands."""
    owner = await create_test_user()
    other = await create_test_user(alt_user=True)
    owned = await db_create_graph(_graph("owned"), owner.id)
    sub_graph = BaseGraph(
        id=str(uuid4()),
        name="sub",
        description="",
        nodes=[
            Node(
                id=str(uuid4()),
                block_id=StoreValueBlock().id,
                input_default={"input_@___class__": "x"},
            )
        ],
    )

    with pytest.raises(ValueError, match="unsafe object attribute"):
        await db_create_graph(
            _graph("owned v2", graph_id=owned.id, sub_graphs=[sub_graph]), owner.id
        )
    with pytest.raises(NotFoundError):
        await db_create_graph(_graph("other's", graph_id=owned.id), other.id)

    rows = await AgentGraph.prisma().find_many(
        where={"id": {"in": [owned.id, sub_graph.id]}}
    )
    assert [(row.id, row.version, row.userId) for row in rows] == [
        (owned.id, 1, owner.id)
    ]
    saved = await db_create_graph(_graph("owned v2", graph_id=owned.id), owner.id)
    assert saved.version == 2


# ============================================================================
# A link into an MCP tool's argument
# ============================================================================


@pytest.mark.parametrize(
    "sink_name,argument",
    [
        ("query", "query"),
        ("createRequest_#_objects", "createRequest"),
        ("tool_arguments_#_query", "query"),
    ],
)
def test_a_link_into_an_mcp_tool_argument_is_valid(sink_name: str, argument: str):
    """The builder and AutoPilot name a link into a tool argument after the
    argument, and validation refused that name, so the workflow could neither
    be saved nor run. A `tool_arguments_#_` link saved, but its argument still
    read as missing at run time. Either form now provides the argument."""
    graph = make_graph_model(
        _value_to_mcp_tool_graph(sink_name, required=[argument]), user_id="user-1"
    )

    graph.validate_graph(for_run=False)
    assert graph.validate_graph_get_errors(for_run=True) == {}


def test_a_nested_link_into_a_tool_that_declares_tool_arguments_provides_nothing():
    """Such a tool's executor passes `tool_arguments_#_query` into its own
    `tool_arguments` parameter, so a run must still find `query` missing."""
    graph = _value_to_mcp_tool_graph("tool_arguments_#_query", required=["query"])
    schema = graph.nodes[1].input_default["tool_input_schema"]
    schema["properties"]["tool_arguments"] = {"type": "object"}

    errors = make_graph_model(graph, user_id="user-1").validate_graph_get_errors(
        for_run=True
    )

    assert errors == {"tool": {"query": "This field is required"}}


@pytest.mark.parametrize(
    "tool_input_schema",
    [None, "not a schema", {"type": "object", "properties": 5}],
)
def test_a_link_into_an_mcp_tool_without_an_object_schema_is_refused(
    tool_input_schema: Any,
):
    """A malformed schema is a 400 (`ValueError`), not an `AttributeError` 500."""
    graph = _value_to_mcp_tool_graph("query", required=[])
    graph.nodes[1].input_default["tool_input_schema"] = tool_input_schema

    with pytest.raises(ValueError):
        make_graph_model(graph, user_id="user-1").validate_graph(for_run=False)


def test_a_refused_link_into_an_mcp_tool_names_its_arguments():
    graph = make_graph_model(
        _value_to_mcp_tool_graph("bogus", required=[]), user_id="user-1"
    )

    with pytest.raises(ValueError, match="`bogus` invalid") as refused:
        graph.validate_graph(for_run=False)

    assert "'query'" in str(refused.value)
    assert "'createRequest'" in str(refused.value)


def test_links_into_an_mcp_tool_do_not_copy_its_arguments_per_link(mocker):
    copies = 0

    class CountingArguments(dict):
        def __iter__(self):
            nonlocal copies
            copies += 1
            return super().__iter__()

    mocker.patch(
        "backend.data.graph._tool_properties",
        side_effect=lambda node_input: CountingArguments(
            _tool_properties(node_input) or {}
        ),
    )
    link_count = 200
    graph = _value_to_mcp_tool_graph("query", required=[])
    graph.nodes[1].input_default["tool_input_schema"]["properties"] = {
        f"argument_{i}": {"type": "string"} for i in range(link_count)
    }
    graph.links = [
        Link(
            source_id="value",
            sink_id="tool",
            source_name="output",
            sink_name=f"argument_{i}",
        )
        for i in range(link_count)
    ]

    make_graph_model(graph, user_id="user-1").validate_graph(for_run=False)

    assert copies < link_count


def _value_to_mcp_tool_graph(sink_name: str, required: list[str]) -> Graph:
    return Graph(
        name="Value to MCP tool",
        description="",
        nodes=[
            Node(
                id="value",
                block_id=StoreValueBlock().id,
                input_default={"input": "hi"},
            ),
            Node(
                id="tool",
                block_id=MCPToolBlock().id,
                input_default={
                    "server_url": "https://mcp.example.com/mcp",
                    "selected_tool": "add_lead",
                    "tool_input_schema": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "createRequest": {"type": "object"},
                        },
                        "required": required,
                    },
                },
            ),
        ],
        links=[
            Link(
                source_id="value",
                sink_id="tool",
                source_name="output",
                sink_name=sink_name,
            )
        ],
    )
