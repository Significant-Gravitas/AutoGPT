"""Tests for the graph routes."""

import json
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any
from unittest.mock import AsyncMock, Mock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from fastapi.routing import APIRoute
from pytest_snapshot.plugin import Snapshot

from backend.api.features.graphs.routes import router
from backend.api.rest_api import app as real_app
from backend.api.utils.exceptions import add_exception_handlers
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.basic import StoreValueBlock
from backend.blocks.generic_webhook.triggers import GenericWebhookTriggerBlock
from backend.blocks.google.sheets import GoogleSheetsReadBlock
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.blocks.mcp.block import MCPToolBlock
from backend.blocks.sql_query_block import SQLQueryBlock
from backend.data import execution as execution_db
from backend.data.execution import ExecutionStatus
from backend.data.graph import (
    SUB_WORKFLOW_RUNS_ITSELF,
    GraphModel,
    GraphSettings,
    NodeModel,
)
from backend.data.onboarding import OnboardingStep
from backend.util.exceptions import (
    GraphInUseError,
    GraphValidationError,
    NotAuthorizedError,
)

app = fastapi.FastAPI()
app.include_router(router)
# Same handler set as the real app (GraphActivationError -> 400 included), so
# the atomicity tests verify the behaviour it actually exposes.
add_exception_handlers(app)
client = fastapi.testclient.TestClient(app)


def _request_context(user_id: str, team_id: str | None = None):
    from autogpt_libs.auth.models import RequestContext

    return RequestContext(
        user_id=user_id,
        org_id="test-org",
        team_id=team_id,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user, test_user_id):
    from autogpt_libs.auth.dependencies import get_request_context
    from autogpt_libs.auth.jwt_utils import get_jwt_payload
    from autogpt_libs.auth.models import RequestContext

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]

    async def _fake_request_context() -> RequestContext:
        return _request_context(test_user_id)

    app.dependency_overrides[get_request_context] = _fake_request_context
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def allow_live_scope(mocker: pytest_mock.MockFixture):
    """The live tenancy barriers read memberships, and the graph attachment
    barriers take advisory locks, in the database; these tests pin the
    routes, not the barriers, so the scope is held open and unlocked. A view
    that locks reads the caller's teams once for its reads; here they have
    none."""

    @asynccontextmanager
    async def allowed(*_args, **_kwargs):
        yield True

    @asynccontextmanager
    async def unlocked(*_args, **_kwargs):
        yield

    routes = "backend.api.features.graphs.routes"
    mocker.patch("backend.api.live_auth.live_resource_permission_barrier", allowed)
    mocker.patch(f"{routes}.live_resource_access_barrier", allowed)
    mocker.patch(f"{routes}.agent_graph_attachment_barrier", unlocked)
    mocker.patch(f"{routes}.agent_graph_attachment_barriers", unlocked)
    mocker.patch(f"{routes}.get_user_team_ids", new=AsyncMock(return_value=[]))


@pytest.fixture(autouse=True)
def caller_owns_every_graph_id(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.is_others_graph",
        new=AsyncMock(return_value=False),
    )
    # A person's graph, not a team's or organization's.
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.shared_graph_placement",
        new=AsyncMock(return_value=None),
    )


@pytest.fixture(autouse=True)
def role_where_versions_live(mocker: pytest_mock.MockFixture) -> AsyncMock:
    """The role check against a workflow's own org and team reads membership
    rows; it allows everything unless a test makes it refuse."""
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.owned_graph_scopes",
        new=AsyncMock(return_value={("test-org", None)}),
    )
    return mocker.patch(
        "backend.api.features.graphs.routes.require_role_where_resource_lives",
        new=AsyncMock(),
    )


@pytest.fixture(autouse=True)
def workflow_visible_in_the_request_org(mocker: pytest_mock.MockFixture) -> None:
    """The run route looks the workflow up in the request's org before it runs
    it; here every workflow is found."""
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        new=AsyncMock(return_value=Mock()),
    )


@pytest.fixture(autouse=True)
def workflow_in_the_callers_library(mocker: pytest_mock.MockFixture) -> None:
    """Before they act, the write and delete routes read the workflow's
    versions in the request's org, and the run route its library entry there,
    from the database; here each workflow has one active version in the org's
    home, in the caller's library. A test that needs other answers patches
    its own."""
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        new=AsyncMock(return_value=[Mock(is_active=True, team_id=None)]),
    )

    async def entry_in_the_requested_scope(**kwargs: Any) -> Mock:
        return Mock(team_id=kwargs.get("team_id_restriction"))

    mocker.patch(
        "backend.api.features.graphs.routes.library_db.get_library_agent_by_graph_id",
        new=AsyncMock(side_effect=entry_in_the_requested_scope),
    )


def _execution_meta() -> execution_db.GraphExecutionMeta:
    return execution_db.GraphExecutionMeta(
        id="exec-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=1,
        inputs={},
        credential_inputs=None,
        nodes_input_masks=None,
        preset_id=None,
        status=ExecutionStatus.QUEUED,
        stats=None,
    )


EXPECTED_OPERATIONS = {
    ("get", "/api/graphs"): "getV1List user graphs",
    ("post", "/api/graphs"): "postV1Create new graph",
    ("get", "/api/graphs/{graph_id}"): "getV1Get specific graph",
    ("put", "/api/graphs/{graph_id}"): "putV1Update graph version",
    ("delete", "/api/graphs/{graph_id}"): "deleteV1Delete graph permanently",
    ("get", "/api/graphs/{graph_id}/versions"): "getV1Get all graph versions",
    ("get", "/api/graphs/{graph_id}/versions/{version}"): "getV1Get graph version",
    ("put", "/api/graphs/{graph_id}/versions/active"): "putV1Set active graph version",
    ("patch", "/api/graphs/{graph_id}/settings"): "patchV1Update graph settings",
    ("post", "/api/graphs/{graph_id}/execute/{graph_version}"): (
        "postV1Execute graph agent"
    ),
    ("post", "/api/graphs/{graph_id}/give-to-team"): "postV1Give a graph to its team",
}


@pytest.mark.parametrize(
    "method,path,operation_id",
    [(m, p, oid) for (m, p), oid in EXPECTED_OPERATIONS.items()],
)
def test_graph_operation_is_published(method: str, path: str, operation_id: str):
    operation = real_app.openapi()["paths"][path][method]
    assert operation["operationId"] == operation_id
    assert operation["tags"] == ["v1", "graphs"]
    # Publishing `security` is all this proves; the dependency behind it is
    # asserted by test_graph_route_requires_an_authenticated_user below.
    assert "security" in operation


@pytest.mark.parametrize("path", sorted({p for _, p in EXPECTED_OPERATIONS}))
def test_graph_route_requires_an_authenticated_user(path: str):
    """`security` in the spec does not prove this: each handler's own
    Security(get_user_id) puts it there, so removing the router's
    requires_user leaves the schema unchanged. Assert the dependency."""
    for route in real_app.routes:
        if isinstance(route, APIRoute) and route.path == path:
            assert "requires_user" in {
                d.call.__name__ for d in route.dependant.dependencies if d.call
            }


def test_execute_graph_is_behind_the_payment_paywall():
    """The only route with a dependency beyond auth, and the one whose loss
    would be silent: it gates spending, and no other test exercises it."""
    route = next(
        r
        for r in real_app.routes
        if isinstance(r, APIRoute)
        and r.path == "/api/graphs/{graph_id}/execute/{graph_version}"
    )
    assert "enforce_payment_paywall" in {
        d.call.__name__ for d in route.dependant.dependencies if d.call
    }


def test_graph_surface_has_no_other_operations():
    served = {
        (method.lower(), route.path)
        for route in real_app.routes
        if isinstance(route, APIRoute)
        and route.endpoint.__module__ == "backend.api.features.graphs.routes"
        for method in route.methods
        if method != "HEAD"
    }
    assert served == set(EXPECTED_OPERATIONS)


# /api/graphs/{graph_id}/* is served by three modules. Every fourth segment
# is literal, so order between them is unobservable - this is what keeps it so.
@pytest.mark.parametrize(
    "path,module",
    [
        ("/api/graphs/{graph_id}", "backend.api.features.graphs.routes"),
        (
            "/api/graphs/{graph_id}/execute/{graph_version}",
            "backend.api.features.graphs.routes",
        ),
        ("/api/graphs/{graph_id}/settings", "backend.api.features.graphs.routes"),
        ("/api/graphs/{graph_id}/give-to-team", "backend.api.features.graphs.routes"),
        ("/api/graphs/{graph_id}/versions", "backend.api.features.graphs.routes"),
        (
            "/api/graphs/{graph_id}/versions/active",
            "backend.api.features.graphs.routes",
        ),
        (
            "/api/graphs/{graph_id}/versions/{version}",
            "backend.api.features.graphs.routes",
        ),
        ("/api/graphs/{graph_id}/schedules", "backend.api.features.schedules.routes"),
        (
            "/api/graphs/{graph_id}/executions",
            "backend.api.features.graph_executions.routes",
        ),
        (
            "/api/graphs/{graph_id}/executions/{graph_exec_id}",
            "backend.api.features.graph_executions.routes",
        ),
        (
            "/api/graphs/{graph_id}/executions/{graph_exec_id}/stop",
            "backend.api.features.graph_executions.routes",
        ),
        (
            "/api/graphs/{graph_id}/executions/{graph_exec_id}/share",
            "backend.api.features.graph_executions.routes",
        ),
    ],
)
def test_graph_subpath_is_served_by_the_expected_module(path: str, module: str):
    handlers = {
        route.endpoint.__module__
        for route in real_app.routes
        if isinstance(route, APIRoute) and route.path == path
    }
    assert handlers == {module}


def test_agent_server_helpers_reference_this_module():
    """rest_api.py's AgentServer test helpers call these five directly, and the
    whole backend suite reaches graphs through them."""
    import backend.api.rest_api as rest_api

    for name in (
        "execute_graph",
        "get_graph",
        "CreateGraph",
        "create_new_graph",
        "delete_graph",
    ):
        assert getattr(rest_api.graphs_routes, name) is not None


def test_get_graphs(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
    test_user_id: str,
) -> None:
    """Test get graphs endpoint"""
    mock_graph = GraphModel(
        id="graph-123",
        version=1,
        is_active=True,
        name="Test Graph",
        description="A test graph",
        user_id=test_user_id,
        created_at=datetime(2025, 9, 4, 13, 37),
    )

    mocker.patch(
        "backend.data.graph.list_graphs_paginated",
        return_value=([mock_graph], Mock()),
    )

    response = client.get("/graphs")

    assert response.status_code == 200
    response_data = response.json()
    assert len(response_data) == 1
    assert response_data[0]["id"] == "graph-123"

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(response_data, indent=2, sort_keys=True),
        "grphs_all",
    )


def test_get_graph(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
    test_user_id: str,
) -> None:
    """Test get single graph endpoint"""
    mock_graph = GraphModel(
        id="graph-123",
        version=1,
        is_active=True,
        name="Test Graph",
        description="A test graph",
        user_id=test_user_id,
        created_at=datetime(2025, 9, 4, 13, 37),
    )

    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        return_value=mock_graph,
    )

    response = client.get("/graphs/graph-123")

    assert response.status_code == 200
    response_data = response.json()
    assert response_data["id"] == "graph-123"

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(response_data, indent=2, sort_keys=True),
        "grph_single",
    )


def _graph_owned_by(owner_id: str) -> GraphModel:
    owner = {
        "user_id": owner_id,
        "organization_id": "owner-org",
        "team_id": "owner-team",
        "created_at": datetime(2025, 9, 4, 13, 37),
    }
    sub_graph = GraphModel(
        id="sub-graph",
        name="Sub",
        description="",
        nodes=[
            NodeModel(
                id="query",
                block_id=SQLQueryBlock().id,
                graph_id="sub-graph",
                graph_version=1,
                input_default={"host": "db.internal", "query": "select 1"},
            )
        ],
        **owner,
    )
    return GraphModel(
        id="graph-123",
        version=1,
        is_active=True,
        name="Shared",
        description="",
        nodes=[
            NodeModel(
                id="trigger",
                block_id=GenericWebhookTriggerBlock().id,
                graph_id="graph-123",
                graph_version=1,
                input_default={"secret_token": "owner-token"},
                webhook_id="owner-webhook",
            )
        ],
        sub_graphs=[sub_graph],
        **owner,
    )


@pytest.mark.parametrize(
    "path",
    [
        "/graphs/graph-123",
        "/graphs/graph-123?for_export=false",
        "/graphs/graph-123/versions/1",
    ],
)
def test_get_graph_gives_someone_who_isnt_the_owner_an_export(
    mocker: pytest_mock.MockFixture, path: str
) -> None:
    """A teammate or library member reading a graph they don't own gets what
    an export gives, whatever they ask for: no stored secrets, no trigger
    subscription, no owner."""
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        return_value=_graph_owned_by("someone-else"),
    )

    response = client.get(path)

    assert response.status_code == 200
    graph = response.json()
    assert (graph["user_id"], graph["organization_id"], graph["team_id"]) == (
        "",
        None,
        None,
    )
    [trigger] = graph["nodes"]
    assert trigger["webhook_id"] is None
    assert "secret_token" not in trigger["input_default"]
    [sub_graph] = graph["sub_graphs"]
    assert not any(
        sub_graph.get(key) for key in ("user_id", "organization_id", "team_id")
    )
    assert "host" not in sub_graph["nodes"][0]["input_default"]


def test_get_graph_gives_the_owner_their_graph_as_saved(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        return_value=_graph_owned_by(test_user_id),
    )

    graph = client.get("/graphs/graph-123").json()

    assert (graph["user_id"], graph["organization_id"], graph["team_id"]) == (
        test_user_id,
        "owner-org",
        "owner-team",
    )
    [trigger] = graph["nodes"]
    assert trigger["webhook_id"] == "owner-webhook"
    assert trigger["input_default"]["secret_token"] == "owner-token"
    assert graph["sub_graphs"][0]["nodes"][0]["input_default"]["host"] == "db.internal"


def test_an_owners_export_keeps_everything_the_export_kept(
    mocker: pytest_mock.MockFixture,
) -> None:
    """An export comes back with its owner blanked, so the route can't tell an
    owner's export from anyone else's and sends it through `shared_copy`.
    That has to take nothing away, such as the plain inputs an export keeps
    on a node whose block is missing."""
    export = GraphModel(
        id="graph-123",
        version=1,
        is_active=True,
        name="Exported",
        description="",
        user_id="",
        created_at=datetime(2025, 9, 4, 13, 37),
        nodes=[
            NodeModel(
                id="gone",
                block_id="00000000-0000-0000-0000-0000000dead00",
                graph_id="graph-123",
                graph_version=1,
                input_default={"note": "plain"},
            )
        ],
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        return_value=export,
    )

    graph = client.get("/graphs/graph-123?for_export=true").json()

    assert graph["nodes"][0]["input_default"] == {"note": "plain"}


def test_get_graph_all_versions_exports_only_the_versions_someone_else_owns(
    mocker: pytest_mock.MockFixture, test_user_id: str
) -> None:
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        return_value=[_graph_owned_by(test_user_id), _graph_owned_by("teammate")],
    )

    own, teammates = client.get("/graphs/graph-123/versions").json()

    assert own["user_id"] == test_user_id
    assert own["nodes"][0]["webhook_id"] == "owner-webhook"
    assert own["nodes"][0]["input_default"]["secret_token"] == "owner-token"
    assert teammates["user_id"] == ""
    assert teammates["nodes"][0]["webhook_id"] is None
    assert "secret_token" not in teammates["nodes"][0]["input_default"]
    assert "sub_graphs" not in own and "sub_graphs" not in teammates


def test_get_graph_not_found(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Test get graph with non-existent ID"""
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        return_value=None,
    )

    response = client.get("/graphs/nonexistent-graph")

    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def _deletable_graph(owner_id: str) -> GraphModel:
    return GraphModel(
        id="graph-123",
        version=1,
        is_active=True,
        name="Test Graph",
        description="A test graph",
        user_id=owner_id,
        created_at=datetime(2025, 9, 4, 13, 37),
    )


def test_delete_graph(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
    test_user_id: str,
) -> None:
    """Test delete graph endpoint"""
    # Mock active graph for deactivation
    mock_graph = GraphModel(
        id="graph-123",
        version=1,
        is_active=True,
        name="Test Graph",
        description="A test graph",
        user_id=test_user_id,
        created_at=datetime(2025, 9, 4, 13, 37),
    )

    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        return_value=mock_graph,
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        return_value=[mock_graph],
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.user_owns_graph",
        return_value=True,
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.assert_graph_deletable",
        return_value=None,
    )
    deactivate = mocker.patch(
        "backend.api.features.graphs.routes.on_graph_deactivate",
        return_value=None,
    )
    cleanup = mocker.patch(
        "backend.api.features.graphs.routes.library_db.cleanup_graph_for_permanent_delete",
        return_value=None,
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.delete_graph_permanently",
        return_value=3,  # Number of versions deleted
    )

    response = client.delete("/graphs/graph-123")

    assert response.status_code == 200
    response_data = response.json()
    assert response_data["version_counts"] == 3
    deactivate.assert_awaited_once_with(mock_graph, user_id=test_user_id)
    cleanup.assert_awaited_once_with(
        "graph-123", test_user_id, organization_id=None, team_id=None
    )

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(response_data, indent=2, sort_keys=True),
        "grphs_del",
    )


def test_delete_graph_in_use_returns_409_and_keeps_triggers(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    """A graph other users or a store listing reference is refused with 409
    (not a 500 FK violation), before its triggers are deactivated."""
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        return_value=[_deletable_graph(test_user_id)],
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.user_owns_graph",
        return_value=True,
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.assert_graph_deletable",
        side_effect=GraphInUseError("in use by other users"),
    )
    deactivate = mocker.patch(
        "backend.api.features.graphs.routes.on_graph_deactivate",
    )
    cleanup = mocker.patch(
        "backend.api.features.graphs.routes.library_db.cleanup_graph_for_permanent_delete",
    )
    delete = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.delete_graph_permanently",
    )

    response = client.delete("/graphs/graph-123")

    assert response.status_code == 409
    assert "in use" in response.json()["detail"]
    deactivate.assert_not_called()
    cleanup.assert_not_called()
    delete.assert_not_called()


def test_delete_graph_by_non_owner_returns_200_with_zero_count(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A non-owner's delete keeps the pre-#15637 behaviour: 200 with
    version_counts 0, without the in-use check (whose 409 would wrongly say
    "in use by other users" and confirm the graph exists), deactivation or
    any cleanup. Here the caller sees the graph through a team grant, so the
    live delete check finds it."""
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        return_value=[_deletable_graph("someone-else")],
    )
    owns = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.user_owns_graph",
        return_value=False,
    )
    deletable = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.assert_graph_deletable",
    )
    deactivate = mocker.patch(
        "backend.api.features.graphs.routes.on_graph_deactivate",
    )
    cleanup = mocker.patch(
        "backend.api.features.graphs.routes.library_db.cleanup_graph_for_permanent_delete",
    )
    delete = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.delete_graph_permanently",
    )

    response = client.delete("/graphs/graph-123")

    assert response.status_code == 200
    assert response.json() == {"version_counts": 0}
    owns.assert_awaited_once()
    deletable.assert_not_called()
    deactivate.assert_not_called()
    cleanup.assert_not_called()
    delete.assert_not_called()


def test_create_new_graph_returns_400_and_persists_nothing_on_activation_error(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Core atomicity guarantee: when before_graph_activate raises,
    POST /graphs must return 400 and never call create_graph / create_library_agent.
    Reordering activation back to post-save would break this test."""
    from backend.integrations.webhooks.graph_lifecycle_hooks import GraphActivationError

    mock_graph_model = Mock()
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.make_graph_model",
        return_value=mock_graph_model,
    )
    activate_mock = mocker.patch(
        "backend.api.features.graphs.routes.before_graph_activate",
        new=AsyncMock(
            side_effect=GraphActivationError(
                "Credential #cred-1 needs reconnect — please reconnect"
            )
        ),
    )
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )
    create_lib_agent_mock = mocker.patch(
        "backend.api.features.graphs.routes.library_db.create_library_agent",
        new=AsyncMock(),
    )

    response = client.post(
        "/graphs",
        json={
            "graph": {
                "name": "Test Graph",
                "description": "Test",
                "nodes": [],
                "links": [],
            }
        },
    )

    assert response.status_code == 400
    assert "reconnect" in response.json()["detail"]
    activate_mock.assert_awaited_once()
    create_graph_mock.assert_not_awaited()
    create_lib_agent_mock.assert_not_awaited()


def test_update_graph_returns_400_and_persists_nothing_on_activation_error(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Same atomicity guarantee on PUT /graphs/{id}: an activation failure
    must short-circuit with 400 before any new graph version is written."""
    from backend.integrations.webhooks.graph_lifecycle_hooks import GraphActivationError

    mock_graph_model = Mock(is_active=True)
    existing_version = Mock(version=1, is_active=True)
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        new=AsyncMock(return_value=[existing_version]),
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.make_graph_model",
        return_value=mock_graph_model,
    )
    activate_mock = mocker.patch(
        "backend.api.features.graphs.routes.before_graph_activate",
        new=AsyncMock(
            side_effect=GraphActivationError(
                "Credential #cred-1 needs reconnect — please reconnect"
            )
        ),
    )
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )
    update_lib_agent_mock = mocker.patch(
        "backend.api.features.graphs.routes.library_db.update_agent_version_in_library",
        new=AsyncMock(),
    )

    response = client.put(
        "/graphs/graph-123",
        json={
            "id": "graph-123",
            "name": "Test Graph",
            "description": "Test",
            "nodes": [],
            "links": [],
        },
    )

    assert response.status_code == 400
    assert "reconnect" in response.json()["detail"]
    activate_mock.assert_awaited_once()
    create_graph_mock.assert_not_awaited()
    update_lib_agent_mock.assert_not_awaited()


@pytest.mark.parametrize("field_name", ["name", "description"])
def test_create_new_graph_rejects_a_nul_in_its_metadata(
    mocker: pytest_mock.MockFixture, field_name: str
) -> None:
    """A NUL cannot be stored in a Postgres text column: creating a
    workflow whose name or description carries one is a 422 validation
    error, not a 500 from the database write."""
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )
    graph = {"name": "Test Graph", "description": "Test", "nodes": [], "links": []}
    graph[field_name] = "night\x00shift"

    response = client.post("/graphs", json={"graph": graph})

    assert response.status_code == 422
    assert f"Workflow {field_name} contains an invisible" in response.text
    create_graph_mock.assert_not_awaited()


@pytest.mark.parametrize("field_name", ["name", "description"])
def test_update_graph_rejects_a_nul_in_its_metadata(
    mocker: pytest_mock.MockFixture, field_name: str
) -> None:
    """Same on PUT /graphs/{id}: renaming to a NUL-carrying name is a 422,
    and no new version is written."""
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )
    graph = {
        "id": "graph-123",
        "name": "Test Graph",
        "description": "Test",
        "nodes": [],
        "links": [],
    }
    graph[field_name] = "Renamed\x00 x"

    response = client.put("/graphs/graph-123", json=graph)

    assert response.status_code == 422
    assert f"Workflow {field_name} contains an invisible" in response.text
    create_graph_mock.assert_not_awaited()


def test_create_new_graph_refuses_a_workflow_that_runs_itself(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Its sub-workflow node names the id the workflow was sent with, which
    saving rewrites to the new workflow's own id. The builder gets the node
    marked under the id it sent, and nothing is saved."""
    activate_mock = mocker.patch(
        "backend.api.features.graphs.routes.before_graph_activate", new=AsyncMock()
    )
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )
    runs_itself = {
        "id": "runs-itself",
        "block_id": AgentExecutorBlock().id,
        "input_default": {
            "user_id": "",
            "graph_id": "as-sent",
            "graph_version": 1,
            "inputs": {},
            "input_schema": {},
            "output_schema": {},
        },
    }

    response = client.post(
        "/graphs",
        json={
            "graph": {
                "id": "as-sent",
                "name": "Runs itself",
                "description": "",
                "nodes": [runs_itself],
                "links": [],
            }
        },
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["message"] == SUB_WORKFLOW_RUNS_ITSELF
    assert detail["node_errors"] == {
        "runs-itself": {"graph_id": SUB_WORKFLOW_RUNS_ITSELF}
    }
    activate_mock.assert_not_awaited()
    create_graph_mock.assert_not_awaited()


def test_get_graph_all_versions_returns_404_when_empty(
    mocker: pytest_mock.MockFixture,
) -> None:
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        AsyncMock(return_value=[]),
    )

    response = client.get("/graphs/graph-1/versions")

    assert response.status_code == 404


def test_update_graph_settings_requires_a_library_agent(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Settings live on the caller's library agent, so a graph the caller has
    not added must not be settable."""
    mocker.patch(
        "backend.api.features.graphs.routes.library_db.get_library_agent_by_graph_id",
        AsyncMock(return_value=None),
    )

    response = client.patch("/graphs/graph-1/settings", json={})

    assert response.status_code == 404


def test_update_graph_settings_scopes_the_write_to_the_caller(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    entry = Mock(id="lib-1")
    mocker.patch(
        "backend.api.features.graphs.routes.library_db.get_library_agent_by_graph_id",
        AsyncMock(return_value=entry),
    )
    save = mocker.patch(
        "backend.api.features.graphs.routes.library_db.save_graph_settings",
        AsyncMock(return_value=GraphSettings()),
    )

    response = client.patch("/graphs/graph-1/settings", json={})

    assert response.status_code == 200
    assert save.await_args.args[:2] == ("lib-1", test_user_id)


def test_execute_graph_refuses_a_zero_balance(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The balance gate is the last thing between an empty account and a paid
    run; a 402 here is what stops it."""
    credit_model = Mock()
    credit_model.get_credits = AsyncMock(return_value=0)
    mocker.patch(
        "backend.api.features.graphs.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    started = mocker.patch(
        "backend.api.features.graphs.routes.execution_utils.add_graph_execution",
        AsyncMock(),
    )

    response = client.post("/graphs/graph-1/execute/1", json={})

    assert response.status_code == 402
    started.assert_not_awaited()


def test_execute_graph_skips_the_balance_check_for_a_dry_run(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A dry run costs nothing, so it must not be blocked by an empty balance
    — and must not consult the credit model at all."""
    credit = mocker.patch(
        "backend.api.features.graphs.routes.get_credit_model", AsyncMock()
    )
    mocker.patch(
        "backend.api.features.graphs.routes.execution_utils.add_graph_execution",
        AsyncMock(return_value=_execution_meta()),
    )
    mocker.patch("backend.api.features.graphs.routes.record_graph_operation", Mock())

    response = client.post("/graphs/graph-1/execute/1", json={"dry_run": True})

    assert response.status_code == 200
    credit.assert_not_awaited()


def test_execute_graph_forwards_the_org_and_team_scope(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    """Dropping either would run the graph outside the caller's tenancy.

    The file-wide context has team_id=None, which cannot tell a forwarded team
    from a dropped one, so this test supplies a context that carries one.
    """
    from autogpt_libs.auth.dependencies import get_request_context

    async def _team_scoped_context():
        return _request_context(test_user_id, team_id="test-team")

    app.dependency_overrides[get_request_context] = _team_scoped_context

    credit_model = Mock()
    credit_model.get_credits = AsyncMock(return_value=100)
    mocker.patch(
        "backend.api.features.graphs.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    started = mocker.patch(
        "backend.api.features.graphs.routes.execution_utils.add_graph_execution",
        AsyncMock(return_value=_execution_meta()),
    )
    mocker.patch("backend.api.features.graphs.routes.record_graph_operation", Mock())

    response = client.post("/graphs/graph-1/execute/2", json={})

    assert response.status_code == 200
    kwargs = started.await_args.kwargs
    assert kwargs["organization_id"] == "test-org"
    assert kwargs["team_id"] == "test-team"
    assert kwargs["graph_version"] == 2


def test_execute_graph_marks_the_onboarding_step_for_a_library_run(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The step is keyed off `source`, so a run started from the library is the
    only thing that can complete it."""
    credit_model = Mock()
    credit_model.get_credits = AsyncMock(return_value=100)
    mocker.patch(
        "backend.api.features.graphs.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    mocker.patch(
        "backend.api.features.graphs.routes.execution_utils.add_graph_execution",
        AsyncMock(return_value=_execution_meta()),
    )
    mocker.patch("backend.api.features.graphs.routes.record_graph_operation", Mock())
    step = mocker.patch(
        "backend.api.features.graphs.routes.complete_onboarding_step", AsyncMock()
    )

    response = client.post("/graphs/graph-1/execute/1", json={"source": "library"})

    assert response.status_code == 200
    assert step.await_args.args[1] is OnboardingStep.LIBRARY_RUN_AGENT


def test_execute_graph_accepts_deeply_nested_json_payload(
    mocker: pytest_mock.MockFixture,
) -> None:
    """FastAPI must decode ~950 nested arrays before the handler runs; the
    graph accepts arbitrary JSON in its `inputs` mapping."""
    depth = 950

    credit_model = Mock()
    credit_model.get_credits = AsyncMock(return_value=100)
    mocker.patch(
        "backend.api.features.graphs.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    started = mocker.patch(
        "backend.api.features.graphs.routes.execution_utils.add_graph_execution",
        AsyncMock(return_value=_execution_meta()),
    )
    mocker.patch("backend.api.features.graphs.routes.record_graph_operation", Mock())

    # TestClient's JSON encoder recurses on this payload under Python 3.11.
    body = '{"inputs":{"payload":' + "[" * depth + "]" * depth + "}}"
    response = client.post(
        "/graphs/graph-1/execute/1",
        content=body,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 200
    received = started.await_args.kwargs["inputs"]["payload"]
    for _ in range(depth):
        assert isinstance(received, list)
        received = received[0] if received else None
    assert received is None


def test_execute_graph_returns_structured_validation_errors(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The builder parses `node_errors` to highlight the offending nodes; a
    plain 500 would lose that."""
    credit_model = Mock()
    credit_model.get_credits = AsyncMock(return_value=100)
    mocker.patch(
        "backend.api.features.graphs.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    mocker.patch(
        "backend.api.features.graphs.routes.execution_utils.add_graph_execution",
        AsyncMock(
            side_effect=GraphValidationError(
                message="bad graph", node_errors={"node-1": "missing input"}
            )
        ),
    )
    mocker.patch("backend.api.features.graphs.routes.record_graph_operation", Mock())

    response = client.post("/graphs/graph-1/execute/1", json={})

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["type"] == "validation_error"
    assert detail["node_errors"] == {"node-1": "missing input"}


def test_update_graph_rejects_an_id_that_contradicts_the_uri(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Without this the body's id would silently win over the URI's."""
    response = client.put(
        "/graphs/graph-1",
        json={
            "id": "graph-2",
            "name": "x",
            "description": "",
            "nodes": [],
            "links": [],
        },
    )

    assert response.status_code == 400


def test_update_graph_returns_404_for_an_unknown_graph(
    mocker: pytest_mock.MockFixture,
) -> None:
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        AsyncMock(return_value=[]),
    )

    response = client.put(
        "/graphs/graph-1",
        json={
            "id": "graph-1",
            "name": "x",
            "description": "",
            "nodes": [],
            "links": [],
        },
    )

    assert response.status_code == 404


def test_create_new_graph_reassigns_ids_and_persists_in_order(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The graph gets fresh ids before anything is written, and the library
    agent is created only after the graph — the same ordering the activation
    -error test above pins from the failure side. Reassignment matters because
    a submitted id would otherwise let a caller collide with someone else's."""
    calls: list[str] = []

    def save(graph, **_):
        calls.append("graph")
        return graph

    mocker.patch(
        "backend.api.features.graphs.routes.before_graph_activate",
        new=AsyncMock(side_effect=lambda g, **_: g),
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph",
        new=AsyncMock(side_effect=save),
    )
    mocker.patch(
        "backend.api.features.graphs.routes.library_db.create_library_agent",
        new=AsyncMock(side_effect=lambda *a, **k: calls.append("library")),
    )

    response = client.post(
        "/graphs",
        json={
            "graph": {
                "id": "submitted-id",
                "name": "x",
                "description": "",
                "nodes": [],
                "links": [],
            }
        },
    )

    assert response.status_code == 200
    assert calls == ["graph", "library"]
    assert response.json()["id"] != "submitted-id"


def _unnamed_output_graph() -> dict:
    """Store Value wired into an Agent Output whose required Name is empty."""
    return {
        "name": "Unnamed output",
        "description": "",
        "nodes": [
            {
                "id": "value",
                "block_id": StoreValueBlock().id,
                "input_default": {"input": "hi"},
            },
            {"id": "output", "block_id": AgentOutputBlock().id, "input_default": {}},
        ],
        "links": [
            {
                "source_id": "value",
                "sink_id": "output",
                "source_name": "output",
                "sink_name": "value",
            }
        ],
    }


def test_create_new_graph_names_the_missing_field_on_the_submitted_node(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Saving used to answer "'Input' object has no attribute 'name'". The
    builder needs the field, keyed by the node id it sent rather than the
    fresh one the graph is given, to mark it on the canvas."""
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )

    response = client.post("/graphs", json={"graph": _unnamed_output_graph()})

    assert response.status_code == 400
    assert response.json()["detail"] == {
        "type": "validation_error",
        "message": "Agent Output › Name: This field is required",
        "node_errors": {"output": {"name": "This field is required"}},
    }
    create_graph_mock.assert_not_awaited()


@pytest.mark.parametrize("sink_name,status", [("query", 200), ("not_an_argument", 400)])
def test_create_new_graph_takes_a_link_named_after_an_mcp_tool_argument(
    mocker: pytest_mock.MockFixture, sink_name: str, status: int
) -> None:
    """The builder names a link into an MCP tool's argument after the
    argument, and saving it answered 400 "invalid, Allowed fields". A name
    that is neither an argument nor a field of the block is still refused."""
    mocker.patch(
        "backend.api.features.graphs.routes.before_graph_activate",
        new=AsyncMock(side_effect=lambda g, **_: g),
    )
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )
    mocker.patch(
        "backend.api.features.graphs.routes.library_db.create_library_agent",
        new=AsyncMock(),
    )
    graph = {
        "name": "Value to MCP tool",
        "description": "",
        "nodes": [
            {
                "id": "value",
                "block_id": StoreValueBlock().id,
                "input_default": {"input": "hi"},
            },
            {
                "id": "tool",
                "block_id": MCPToolBlock().id,
                "input_default": {
                    "server_url": "https://mcp.example.com/mcp",
                    "selected_tool": "search",
                    "tool_input_schema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
        ],
        "links": [
            {
                "source_id": "value",
                "sink_id": "tool",
                "source_name": "output",
                "sink_name": sink_name,
            }
        ],
    }

    response = client.post("/graphs", json={"graph": graph})

    assert response.status_code == status, response.text
    assert create_graph_mock.await_count == (status == 200)


@pytest.mark.parametrize(
    "block,title",
    [(AgentInputBlock, "Agent Input"), (AgentOutputBlock, "Agent Output")],
    ids=["input", "output"],
)
@pytest.mark.parametrize("name", [None, "", "   "], ids=["null", "empty", "whitespace"])
def test_create_new_graph_refuses_a_blank_input_or_output_name(
    mocker: pytest_mock.MockFixture, block: type, title: str, name: str | None
) -> None:
    """A name that is there but blank names nothing either; it would add a
    nameless field to the graph's inputs or outputs."""
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )
    graph = {
        "name": "Blank name",
        "description": "",
        "nodes": [
            {"id": "io", "block_id": block().id, "input_default": {"name": name}}
        ],
        "links": [],
    }

    response = client.post("/graphs", json={"graph": graph})

    assert response.status_code == 400
    assert response.json()["detail"] == {
        "type": "validation_error",
        "message": f"{title} › Name: This field is required",
        "node_errors": {"io": {"name": "This field is required"}},
    }
    create_graph_mock.assert_not_awaited()


def test_update_graph_names_the_missing_field_on_the_submitted_node(
    mocker: pytest_mock.MockFixture,
) -> None:
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        new=AsyncMock(return_value=[Mock(version=1, is_active=True)]),
    )
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )

    response = client.put(
        "/graphs/graph-1", json={"id": "graph-1", **_unnamed_output_graph()}
    )

    assert response.status_code == 400
    assert response.json()["detail"]["node_errors"] == {
        "output": {"name": "This field is required"}
    }
    create_graph_mock.assert_not_awaited()


def _sheets_read_graph(credentials_id: str) -> dict:
    """A Google Sheets Read agent whose spreadsheet was chosen in the Drive
    picker, which embeds the credential it used as `_credentials_id`."""
    return {
        "name": "Sheets",
        "description": "",
        "nodes": [
            {
                "id": "node-1",
                "block_id": GoogleSheetsReadBlock().id,
                "input_default": {
                    "spreadsheet": {
                        "_credentials_id": credentials_id,
                        "id": "sheet-1",
                        "name": "test",
                        "mimeType": "application/vnd.google-apps.spreadsheet",
                    },
                    "range": "A1",
                },
            }
        ],
        "links": [],
    }


@pytest.fixture
def google_sheets_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    """Google blocks disable themselves when no OAuth client is configured, as
    in CI, and graph validation rejects a disabled block."""
    monkeypatch.setattr("backend.blocks.google.sheets.GOOGLE_SHEETS_DISABLED", False)


def _own_credentials(mocker: pytest_mock.MockFixture, *credentials_ids: str) -> None:
    mocker.patch(
        "backend.integrations.webhooks.graph_lifecycle_hooks.credentials_manager.store.get_all_creds",
        new=AsyncMock(return_value=[Mock(id=cid) for cid in credentials_ids]),
    )


@pytest.mark.usefixtures("google_sheets_enabled")
@pytest.mark.parametrize(
    "owned_ids,expected_credentials_id",
    [(["own-cred"], "own-cred"), ([], None)],
    ids=["picked-with-own-account", "imported-with-someone-elses"],
)
def test_create_new_graph_keeps_only_a_file_picked_with_the_callers_credentials(
    mocker: pytest_mock.MockFixture,
    owned_ids: list[str],
    expected_credentials_id: str | None,
) -> None:
    """[SECRT-1772] Saving a new agent kept the range but dropped the Drive
    file you had picked, because every save nulled picker inputs. A file that
    embeds someone else's credentials is still cleared."""
    _own_credentials(mocker, *owned_ids)
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )
    mocker.patch(
        "backend.api.features.graphs.routes.library_db.create_library_agent",
        new=AsyncMock(),
    )

    response = client.post("/graphs", json={"graph": _sheets_read_graph("own-cred")})

    assert response.status_code == 200
    saved: GraphModel = create_graph_mock.await_args.args[0]
    spreadsheet = saved.nodes[0].input_default["spreadsheet"]
    assert (spreadsheet or {}).get("_credentials_id") == expected_credentials_id
    assert saved.nodes[0].input_default["range"] == "A1"


@pytest.mark.usefixtures("google_sheets_enabled")
def test_update_graph_keeps_the_file_the_owner_picked(
    mocker: pytest_mock.MockFixture,
) -> None:
    """[SECRT-1772] Saving a new version dropped the picked file the same way
    (reproduced on dev by re-picking the file and saving again)."""
    _own_credentials(mocker, "own-cred")
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        new=AsyncMock(return_value=[Mock(version=1, is_active=False)]),
    )
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph",
        new=AsyncMock(return_value=Mock(version=2, is_active=False)),
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        new=AsyncMock(side_effect=lambda *a, **k: create_graph_mock.await_args.args[0]),
    )

    response = client.put(
        "/graphs/graph-1", json={"id": "graph-1", **_sheets_read_graph("own-cred")}
    )

    assert response.status_code == 200
    saved: GraphModel = create_graph_mock.await_args.args[0]
    assert saved.nodes[0].input_default["spreadsheet"]["_credentials_id"] == "own-cred"
    assert saved.nodes[0].input_default["range"] == "A1"


@pytest.mark.usefixtures("google_sheets_enabled")
def test_update_graph_clears_someone_elses_file_in_an_inactive_version(
    mocker: pytest_mock.MockFixture,
) -> None:
    """An inactive version skips activation, but must not keep a file picked
    with someone else's credentials either: activating it later won't
    rewrite its nodes."""
    _own_credentials(mocker, "own-cred")
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        new=AsyncMock(return_value=[Mock(version=1, is_active=True)]),
    )
    create_graph_mock = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph",
        new=AsyncMock(return_value=Mock(version=2, is_active=False)),
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        new=AsyncMock(side_effect=lambda *a, **k: create_graph_mock.await_args.args[0]),
    )
    graph = {"id": "graph-1", "is_active": False, **_sheets_read_graph("foreign")}

    response = client.put("/graphs/graph-1", json=graph)

    assert response.status_code == 200
    saved: GraphModel = create_graph_mock.await_args.args[0]
    assert not saved.is_active
    assert saved.nodes[0].input_default == {"spreadsheet": None, "range": "A1"}


def test_set_active_version_returns_404_for_an_unknown_version(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The lookup is scoped to the caller, so a version belonging to someone
    else reads as absent rather than being activated."""
    lookup = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        AsyncMock(return_value=None),
    )
    activate = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.set_graph_active_version",
        AsyncMock(),
    )

    response = client.put(
        "/graphs/graph-1/versions/active", json={"active_graph_version": 7}
    )

    assert response.status_code == 404
    activate.assert_not_awaited()
    assert lookup.await_args.kwargs["user_id"]


def test_get_graph_all_versions_scopes_to_the_caller_org(
    mocker: pytest_mock.MockFixture,
) -> None:
    lookup = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        AsyncMock(return_value=[]),
    )

    client.get("/graphs/graph-1/versions")

    assert lookup.await_args.kwargs["organization_id"] == "test-org"


def test_execute_graph_marks_the_builder_onboarding_step(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Sibling of the library case: the two sources complete different steps,
    so collapsing them would silently mark the wrong one."""
    credit_model = Mock()
    credit_model.get_credits = AsyncMock(return_value=100)
    mocker.patch(
        "backend.api.features.graphs.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    mocker.patch(
        "backend.api.features.graphs.routes.execution_utils.add_graph_execution",
        AsyncMock(return_value=_execution_meta()),
    )
    mocker.patch("backend.api.features.graphs.routes.record_graph_operation", Mock())
    step = mocker.patch(
        "backend.api.features.graphs.routes.complete_onboarding_step", AsyncMock()
    )

    response = client.post("/graphs/graph-1/execute/1", json={"source": "builder"})

    assert response.status_code == 200
    assert step.await_args.args[1] is OnboardingStep.BUILDER_RUN_AGENT


def test_execute_graph_records_a_failure_and_re_raises(
    mocker: pytest_mock.MockFixture,
) -> None:
    """An unexpected error must still be counted; swallowing it would make the
    execute metric read as if nothing went wrong."""
    credit_model = Mock()
    credit_model.get_credits = AsyncMock(return_value=100)
    mocker.patch(
        "backend.api.features.graphs.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    mocker.patch(
        "backend.api.features.graphs.routes.execution_utils.add_graph_execution",
        AsyncMock(side_effect=RuntimeError("boom")),
    )
    record = mocker.patch(
        "backend.api.features.graphs.routes.record_graph_operation", Mock()
    )

    with pytest.raises(RuntimeError):
        client.post("/graphs/graph-1/execute/1", json={})

    assert record.call_args.kwargs["status"] == "error"


def test_execute_graph_refuses_an_input_nested_too_deep(
    mocker: pytest_mock.MockFixture,
) -> None:
    """#15648: an input nested ~1000 levels deep answered 422 but still saved
    an INCOMPLETE run whose ``inputs`` column held a string, which broke every
    later listing of the user's runs. The real ``add_graph_execution`` must
    refuse it as a validation error before anything is written."""
    credit_model = Mock()
    credit_model.get_credits = AsyncMock(return_value=100)
    mocker.patch(
        "backend.api.features.graphs.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    mocker.patch(
        "backend.executor.utils.require_entitlement", AsyncMock(return_value=None)
    )
    # The workflow is in the caller's library in this workspace, and the
    # caller belongs to it, so the run reaches the input validation.
    mocker.patch(
        "backend.api.features.graphs.routes.library_db.get_library_agent_by_graph_id",
        AsyncMock(return_value=Mock(team_id=None)),
    )
    mocker.patch("backend.executor.utils._refuse_unless_runner_belongs", AsyncMock())
    mocker.patch(
        "backend.executor.utils.is_user_refused", AsyncMock(return_value=False)
    )
    created = mocker.patch(
        "backend.executor.utils.execution_db.create_graph_execution", AsyncMock()
    )
    mocker.patch("backend.api.features.graphs.routes.record_graph_operation", Mock())
    value: Any = "abyss"
    for _ in range(300):
        value = [value]

    response = client.post(
        "/graphs/graph-1/execute/1", json={"inputs": {"shift_tags": value}}
    )

    assert response.status_code == 400
    detail = response.json()["detail"]
    assert detail["type"] == "validation_error"
    assert "shift_tags" in detail["message"]
    created.assert_not_awaited()


def _team_viewer_context():
    """Someone who may only look at team-1, an org admin outside it: their one
    role there is the viewer's, whatever flags the context carries."""
    return RequestContext(
        user_id="viewer",
        org_id="test-org",
        team_id="team-1",
        is_org_owner=False,
        is_org_admin=True,
        is_org_billing_manager=True,
        is_team_admin=False,
        is_team_billing_manager=True,
        seat_status="ACTIVE",
        team_view_only=True,
    )


# The workflow routes that do more than look at a workflow.
GRAPH_WRITE_CALLS = [
    ("post", "/graphs", {"graph": {"name": "W", "description": "", "nodes": []}}),
    ("put", "/graphs/graph-1", {"name": "W", "description": "", "nodes": []}),
    ("delete", "/graphs/graph-1", None),
    ("put", "/graphs/graph-1/versions/active", {"active_graph_version": 2}),
    ("patch", "/graphs/graph-1/settings", {}),
    ("post", "/graphs/graph-1/execute/1", {"inputs": {}}),
]


@pytest.mark.parametrize(
    "method,path,body",
    GRAPH_WRITE_CALLS,
    ids=[f"{m} {p}" for m, p, _ in GRAPH_WRITE_CALLS],
)
def test_someone_who_only_views_the_team_changes_or_runs_none_of_its_workflows(
    mocker: pytest_mock.MockFixture,
    method: str,
    path: str,
    body: dict | None,
) -> None:
    """The team role is checked before anything is read or written. A billing manager is a member like any other there (`resource_roles_db_test.py`)."""

    async def viewer():
        return _team_viewer_context()

    app.dependency_overrides[get_request_context] = viewer
    reads = [
        mocker.patch(f"backend.api.features.graphs.routes.graph_db.{name}")
        for name in (
            "list_graphs_paginated",
            "get_graph",
            "get_graph_all_versions",
            "create_graph",
            "user_owns_graph",
        )
    ]
    run = mocker.patch(
        "backend.api.features.graphs.routes.execution_utils.add_graph_execution"
    )

    response = client.request(method, path, json=body)

    assert response.status_code == 403, response.text
    for read in [*reads, run]:
        read.assert_not_called()


def test_delete_graph_checks_the_role_where_each_version_lives(
    mocker: pytest_mock.MockFixture,
    role_where_versions_live: AsyncMock,
    test_user_id: str,
) -> None:
    """A version can live in a team the request doesn't name, so dropping the
    team header must not get a delete past the role there."""
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.user_owns_graph",
        return_value=True,
    )
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.owned_graph_scopes",
        new=AsyncMock(return_value={("test-org", "team-1")}),
    )
    role_where_versions_live.side_effect = NotAuthorizedError("no")
    deletable = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.assert_graph_deletable"
    )
    delete = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.delete_graph_permanently"
    )

    response = client.delete("/graphs/graph-123")

    assert response.status_code == 403
    role_where_versions_live.assert_awaited_once_with(
        test_user_id,
        "test-org",
        "team-1",
        OrgAction.CREATE_RESOURCES,
        TeamAction.CREATE_AGENTS,
    )
    deletable.assert_not_called()
    delete.assert_not_called()


def test_update_graph_checks_the_role_where_the_existing_versions_live(
    mocker: pytest_mock.MockFixture,
    role_where_versions_live: AsyncMock,
    test_user_id: str,
) -> None:
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph_all_versions",
        new=AsyncMock(
            return_value=[
                Mock(version=1, is_active=True, organization_id="o", team_id="t1"),
                Mock(version=2, is_active=False, organization_id="o", team_id=None),
            ]
        ),
    )
    role_where_versions_live.side_effect = [None, NotAuthorizedError("no")]
    create_graph = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.create_graph", new=AsyncMock()
    )

    response = client.put(
        "/graphs/graph-123",
        json={
            "id": "graph-123",
            "name": "W",
            "description": "",
            "nodes": [],
            "links": [],
        },
    )

    assert response.status_code == 403
    checked = {call.args[1:3] for call in role_where_versions_live.await_args_list}
    assert checked == {("o", "t1"), ("o", None)}
    assert {call.args[0] for call in role_where_versions_live.await_args_list} == {
        test_user_id
    }
    create_graph.assert_not_awaited()


def test_set_active_version_checks_the_role_where_both_versions_live(
    mocker: pytest_mock.MockFixture,
    role_where_versions_live: AsyncMock,
) -> None:
    versions = {
        2: Mock(version=2, organization_id="o", team_id="t1"),
        None: Mock(version=1, organization_id="o", team_id="t2"),
    }
    mocker.patch(
        "backend.api.features.graphs.routes.graph_db.get_graph",
        new=AsyncMock(
            side_effect=lambda graph_id, version=None, **_: versions[version]
        ),
    )
    role_where_versions_live.side_effect = NotAuthorizedError("no")
    activate = mocker.patch(
        "backend.api.features.graphs.routes.graph_db.set_graph_active_version",
        AsyncMock(),
    )

    response = client.put(
        "/graphs/graph-1/versions/active", json={"active_graph_version": 2}
    )

    assert response.status_code == 403
    assert role_where_versions_live.await_args.args[1] == "o"
    assert role_where_versions_live.await_args.args[2] in {"t1", "t2"}
    activate.assert_not_awaited()
