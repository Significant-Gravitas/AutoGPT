import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import AgentExecutionStatus

import backend.api.features.admin.diagnostics_admin_routes as diagnostics_admin_routes
from backend.api.features.experts import experts_db
from backend.data.diagnostics import (
    AgentDiagnosticsSummary,
    ExecutionDiagnosticsSummary,
    FailedExecutionDetail,
    OrphanedScheduleDetail,
    RunningExecutionDetail,
    ScheduleDetail,
    ScheduleHealthMetrics,
)
from backend.data.execution import (
    ExecutionStatus,
    GraphExecutionMeta,
    GraphExecutionOwner,
)
from backend.executor import utils as executor_utils
from backend.executor.utils import ExecutionNotRequeuedError

app = fastapi.FastAPI()
app.include_router(diagnostics_admin_routes.router)

client = fastapi.testclient.TestClient(app)
# Ends a test that hangs; far longer than any wait a passing test makes.
_HANG_SECONDS = 10


@pytest.fixture(autouse=True)
def send_cancels(mocker: pytest_mock.MockFixture) -> AsyncMock:
    return mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.send_graph_execution_cancels",
        new_callable=AsyncMock,
    )


@pytest.fixture(autouse=True)
def setup_app_admin_auth(mock_jwt_admin):
    """Setup admin auth overrides for all tests in this module"""
    app.dependency_overrides[get_jwt_payload] = mock_jwt_admin["get_jwt_payload"]
    yield
    app.dependency_overrides.clear()


def test_get_execution_diagnostics_success(
    mocker: pytest_mock.MockFixture,
):
    """Test fetching execution diagnostics with invalid state detection"""
    mock_diagnostics = ExecutionDiagnosticsSummary(
        running_count=10,
        queued_db_count=5,
        rabbitmq_queue_depth=3,
        cancel_queue_depth=0,
        orphaned_running=2,
        orphaned_queued=1,
        failed_count_1h=5,
        failed_count_24h=20,
        failure_rate_24h=0.83,
        stuck_running_24h=1,
        stuck_running_1h=3,
        oldest_running_hours=26.5,
        stuck_queued_1h=2,
        queued_never_started=1,
        invalid_queued_with_start=1,  # New invalid state
        invalid_running_without_start=1,  # New invalid state
        completed_1h=50,
        completed_24h=1200,
        throughput_per_hour=50.0,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_execution_diagnostics",
        return_value=mock_diagnostics,
    )

    response = client.get("/admin/diagnostics/executions")

    assert response.status_code == 200
    data = response.json()

    # Verify new invalid state fields are included
    assert data["invalid_queued_with_start"] == 1
    assert data["invalid_running_without_start"] == 1
    # Verify all expected fields present
    assert "running_executions" in data
    assert "orphaned_running" in data
    assert "failed_count_24h" in data


def test_list_invalid_executions(
    mocker: pytest_mock.MockFixture,
):
    """Test listing executions in invalid states (read-only endpoint)"""
    mock_invalid_executions = [
        RunningExecutionDetail(
            execution_id="exec-invalid-1",
            graph_id="graph-123",
            graph_name="Test Graph",
            graph_version=1,
            user_id="user-123",
            user_email="test@example.com",
            status="QUEUED",
            created_at=datetime.now(timezone.utc),
            started_at=datetime.now(
                timezone.utc
            ),  # QUEUED but has startedAt - INVALID!
            queue_status=None,
        ),
        RunningExecutionDetail(
            execution_id="exec-invalid-2",
            graph_id="graph-456",
            graph_name="Another Graph",
            graph_version=2,
            user_id="user-456",
            user_email="user@example.com",
            status="RUNNING",
            created_at=datetime.now(timezone.utc),
            started_at=None,  # RUNNING but no startedAt - INVALID!
            queue_status=None,
        ),
    ]

    mock_diagnostics = ExecutionDiagnosticsSummary(
        running_count=10,
        queued_db_count=5,
        rabbitmq_queue_depth=3,
        cancel_queue_depth=0,
        orphaned_running=0,
        orphaned_queued=0,
        failed_count_1h=0,
        failed_count_24h=0,
        failure_rate_24h=0.0,
        stuck_running_24h=0,
        stuck_running_1h=0,
        oldest_running_hours=None,
        stuck_queued_1h=0,
        queued_never_started=0,
        invalid_queued_with_start=1,
        invalid_running_without_start=1,
        completed_1h=0,
        completed_24h=0,
        throughput_per_hour=0.0,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_invalid_executions_details",
        return_value=mock_invalid_executions,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_execution_diagnostics",
        return_value=mock_diagnostics,
    )

    response = client.get("/admin/diagnostics/executions/invalid?limit=100&offset=0")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2  # Sum of both invalid state types
    assert len(data["executions"]) == 2
    # Verify both types of invalid states are returned
    assert data["executions"][0]["execution_id"] in [
        "exec-invalid-1",
        "exec-invalid-2",
    ]
    assert data["executions"][1]["execution_id"] in [
        "exec-invalid-1",
        "exec-invalid-2",
    ]


def test_requeue_single_execution_with_add_graph_execution(
    mocker: pytest_mock.MockFixture,
    admin_user_id: str,
):
    """Test requeueing uses add_graph_execution in requeue mode"""
    mock_exec_meta = GraphExecutionMeta(
        id="exec-stuck-123",
        user_id="user-123",
        graph_id="graph-456",
        graph_version=1,
        inputs=None,
        credential_inputs=None,
        nodes_input_masks=None,
        preset_id=None,
        status=AgentExecutionStatus.QUEUED,
        started_at=datetime.now(timezone.utc),
        ended_at=datetime.now(timezone.utc),
        stats=None,
    )

    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=[mock_exec_meta],
    )

    mock_add_graph_execution = mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.add_graph_execution",
        return_value=AsyncMock(),
    )

    response = client.post(
        "/admin/diagnostics/executions/requeue",
        json={"execution_id": "exec-stuck-123"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["requeued_count"] == 1

    # Verify it used add_graph_execution in requeue mode
    mock_add_graph_execution.assert_called_once()
    call_kwargs = mock_add_graph_execution.call_args.kwargs
    assert call_kwargs["graph_exec_id"] == "exec-stuck-123"  # Requeue mode!
    assert call_kwargs["graph_id"] == "graph-456"
    assert call_kwargs["user_id"] == "user-123"
    # QUEUED -> QUEUED is not a valid CAS transition; admin mode skips it.
    assert call_kwargs["admin_requeue"] is True


def _queued_meta(exec_id: str) -> GraphExecutionMeta:
    return GraphExecutionMeta(
        id=exec_id,
        user_id="user-123",
        graph_id="graph-456",
        graph_version=1,
        inputs=None,
        credential_inputs=None,
        nodes_input_masks=None,
        preset_id=None,
        status=AgentExecutionStatus.QUEUED,
        started_at=datetime.now(timezone.utc),
        ended_at=datetime.now(timezone.utc),
        stats=None,
    )


def test_requeue_single_not_requeued_reports_failure(
    mocker: pytest_mock.MockFixture,
    admin_user_id: str,
):
    """#15282: a skipped publish must not be reported as a successful requeue."""
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=[_queued_meta("exec-stuck-123")],
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.add_graph_execution",
        side_effect=ExecutionNotRequeuedError("not requeued"),
    )

    response = client.post(
        "/admin/diagnostics/executions/requeue",
        json={"execution_id": "exec-stuck-123"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert data["requeued_count"] == 0


def test_requeue_bulk_counts_only_published_executions(
    mocker: pytest_mock.MockFixture,
    admin_user_id: str,
):
    """#15282: requeued_count excludes executions whose publish was skipped."""
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=[_queued_meta("exec-0"), _queued_meta("exec-1")],
    )

    async def fake_add(**kwargs):
        assert kwargs["admin_requeue"] is True
        if kwargs["graph_exec_id"] == "exec-1":
            raise ExecutionNotRequeuedError("not requeued")

    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.add_graph_execution",
        side_effect=fake_add,
    )

    response = client.post(
        "/admin/diagnostics/executions/requeue-bulk",
        json={"execution_ids": ["exec-0", "exec-1"]},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["requeued_count"] == 1


def test_requeue_all_stuck_counts_only_published_executions(
    mocker: pytest_mock.MockFixture,
    admin_user_id: str,
):
    """#15282: requeue-all-stuck must not count a skipped publish as success."""
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_all_stuck_queued_execution_ids",
        return_value=["exec-0", "exec-1"],
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=[_queued_meta("exec-0"), _queued_meta("exec-1")],
    )

    async def fake_add(**kwargs):
        assert kwargs["admin_requeue"] is True
        if kwargs["graph_exec_id"] == "exec-1":
            raise ExecutionNotRequeuedError("not requeued")

    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.add_graph_execution",
        side_effect=fake_add,
    )

    response = client.post("/admin/diagnostics/executions/requeue-all-stuck")

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["requeued_count"] == 1


def test_requeue_single_expert_workspace_unavailable_returns_503(
    mocker: pytest_mock.MockFixture,
    admin_user_id: str,
):
    mock_exec_meta = GraphExecutionMeta(
        id="exec-stuck-123",
        user_id="user-123",
        graph_id="graph-456",
        graph_version=1,
        inputs=None,
        credential_inputs=None,
        nodes_input_masks=None,
        preset_id=None,
        status=AgentExecutionStatus.QUEUED,
        started_at=datetime.now(timezone.utc),
        ended_at=datetime.now(timezone.utc),
        stats=None,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=[mock_exec_meta],
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.add_graph_execution",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertPrivateTenancyNotFoundError("expert-1"),
    )

    response = client.post(
        "/admin/diagnostics/executions/requeue",
        json={"execution_id": "exec-stuck-123"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "The expert workspace is still being set up. Try again shortly."
    }


def test_requeue_single_unavailable_expert_returns_generic_404(
    mocker: pytest_mock.MockFixture,
    admin_user_id: str,
):
    mock_exec_meta = GraphExecutionMeta(
        id="exec-stuck-123",
        user_id="user-123",
        graph_id="graph-456",
        graph_version=1,
        inputs=None,
        credential_inputs=None,
        nodes_input_masks=None,
        preset_id=None,
        status=AgentExecutionStatus.QUEUED,
        started_at=datetime.now(timezone.utc),
        ended_at=datetime.now(timezone.utc),
        stats=None,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=[mock_exec_meta],
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.add_graph_execution",
        new_callable=AsyncMock,
        side_effect=experts_db.ExpertNotFoundError("shared-expert"),
    )

    response = client.post(
        "/admin/diagnostics/executions/requeue",
        json={"execution_id": "exec-stuck-123"},
    )

    assert response.status_code == 404
    assert response.json() == {"detail": "Expert not found"}


def test_stop_single_execution_with_stop_graph_execution(
    mocker: pytest_mock.MockFixture,
    admin_user_id: str,
):
    """Test stopping uses robust stop_graph_execution"""
    mock_exec_meta = GraphExecutionMeta(
        id="exec-running-123",
        user_id="user-789",
        graph_id="graph-999",
        graph_version=2,
        inputs=None,
        credential_inputs=None,
        nodes_input_masks=None,
        preset_id=None,
        status=AgentExecutionStatus.RUNNING,
        started_at=datetime.now(timezone.utc),
        ended_at=datetime.now(timezone.utc),
        stats=None,
    )

    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=[mock_exec_meta],
    )

    mock_stop_graph_execution = mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.stop_graph_execution",
        return_value=AsyncMock(),
    )

    response = client.post(
        "/admin/diagnostics/executions/stop",
        json={"execution_id": "exec-running-123"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["stopped_count"] == 1

    # Verify it used stop_graph_execution with cascade
    mock_stop_graph_execution.assert_called_once()
    call_kwargs = mock_stop_graph_execution.call_args.kwargs
    assert call_kwargs["graph_exec_id"] == "exec-running-123"
    assert call_kwargs["user_id"] == "user-789"
    assert call_kwargs["cascade"] is True  # Stops children too!
    assert call_kwargs["wait_timeout"] == 15.0


def test_requeue_not_queued_execution_fails(
    mocker: pytest_mock.MockFixture,
):
    """Test that requeue fails if execution is not in QUEUED status"""
    # Mock an execution that's RUNNING (not QUEUED)
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=[],  # No QUEUED executions found
    )

    response = client.post(
        "/admin/diagnostics/executions/requeue",
        json={"execution_id": "exec-running-123"},
    )

    assert response.status_code == 404
    assert "not found or not in QUEUED status" in response.json()["detail"]


def test_list_invalid_executions_no_bulk_actions(
    mocker: pytest_mock.MockFixture,
):
    """Verify invalid executions endpoint is read-only (no bulk actions)"""
    # This is a documentation test - the endpoint exists but should not
    # have corresponding cleanup/stop/requeue endpoints

    # These endpoints should NOT exist for invalid states:
    invalid_bulk_endpoints = [
        "/admin/diagnostics/executions/cleanup-invalid",
        "/admin/diagnostics/executions/stop-invalid",
        "/admin/diagnostics/executions/requeue-invalid",
    ]

    for endpoint in invalid_bulk_endpoints:
        response = client.post(endpoint, json={"execution_ids": ["test"]})
        assert response.status_code == 404, f"{endpoint} should not exist (read-only)"


def test_execution_ids_filter_efficiency(
    mocker: pytest_mock.MockFixture,
):
    """Test that bulk operations use efficient execution_ids filter"""
    mock_exec_metas = [
        GraphExecutionMeta(
            id=f"exec-{i}",
            user_id=f"user-{i}",
            graph_id="graph-123",
            graph_version=1,
            inputs=None,
            credential_inputs=None,
            nodes_input_masks=None,
            preset_id=None,
            status=AgentExecutionStatus.QUEUED,
            started_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
            stats=None,
        )
        for i in range(3)
    ]

    mock_get_graph_executions = mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=mock_exec_metas,
    )

    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.add_graph_execution",
        return_value=AsyncMock(),
    )

    response = client.post(
        "/admin/diagnostics/executions/requeue-bulk",
        json={"execution_ids": ["exec-0", "exec-1", "exec-2"]},
    )

    assert response.status_code == 200

    # Verify it used execution_ids filter (not fetching all queued)
    mock_get_graph_executions.assert_called_once()
    call_kwargs = mock_get_graph_executions.call_args.kwargs
    assert "execution_ids" in call_kwargs
    assert call_kwargs["execution_ids"] == ["exec-0", "exec-1", "exec-2"]
    assert call_kwargs["statuses"] == [AgentExecutionStatus.QUEUED]


# ---------------------------------------------------------------------------
# Helper: reusable mock diagnostics summary
# ---------------------------------------------------------------------------


def _make_mock_diagnostics(**overrides) -> ExecutionDiagnosticsSummary:
    defaults = dict(
        running_count=10,
        queued_db_count=5,
        rabbitmq_queue_depth=3,
        cancel_queue_depth=0,
        orphaned_running=2,
        orphaned_queued=1,
        failed_count_1h=5,
        failed_count_24h=20,
        failure_rate_24h=0.83,
        stuck_running_24h=3,
        stuck_running_1h=5,
        oldest_running_hours=26.5,
        stuck_queued_1h=2,
        queued_never_started=1,
        invalid_queued_with_start=1,
        invalid_running_without_start=1,
        completed_1h=50,
        completed_24h=1200,
        throughput_per_hour=50.0,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    defaults.update(overrides)
    return ExecutionDiagnosticsSummary(**defaults)


_SENTINEL = object()


def _make_mock_execution(
    exec_id: str = "exec-1",
    status: str = "RUNNING",
    started_at: datetime | None | object = _SENTINEL,
) -> RunningExecutionDetail:
    return RunningExecutionDetail(
        execution_id=exec_id,
        graph_id="graph-123",
        graph_name="Test Graph",
        graph_version=1,
        user_id="user-123",
        user_email="test@example.com",
        status=status,
        created_at=datetime.now(timezone.utc),
        started_at=(
            datetime.now(timezone.utc) if started_at is _SENTINEL else started_at
        ),
        queue_status=None,
    )


def _make_mock_failed_execution(
    exec_id: str = "exec-fail-1",
) -> FailedExecutionDetail:
    return FailedExecutionDetail(
        execution_id=exec_id,
        graph_id="graph-123",
        graph_name="Test Graph",
        graph_version=1,
        user_id="user-123",
        user_email="test@example.com",
        status="FAILED",
        created_at=datetime.now(timezone.utc),
        started_at=datetime.now(timezone.utc),
        failed_at=datetime.now(timezone.utc),
        error_message="Something went wrong",
    )


def _make_mock_schedule_health(**overrides) -> ScheduleHealthMetrics:
    defaults = dict(
        total_schedules=15,
        user_schedules=10,
        system_schedules=5,
        orphaned_deleted_graph=2,
        orphaned_no_library_access=1,
        orphaned_invalid_credentials=0,
        orphaned_validation_failed=0,
        total_orphaned=3,
        schedules_next_hour=4,
        schedules_next_24h=8,
        total_runs_next_hour=12,
        total_runs_next_24h=48,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    defaults.update(overrides)
    return ScheduleHealthMetrics(**defaults)


# ---------------------------------------------------------------------------
# GET endpoints: execution list variants
# ---------------------------------------------------------------------------


def test_list_running_executions(mocker: pytest_mock.MockFixture):
    mock_execs = [
        _make_mock_execution("exec-run-1"),
        _make_mock_execution("exec-run-2"),
    ]
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_running_executions_details",
        return_value=mock_execs,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_execution_diagnostics",
        return_value=_make_mock_diagnostics(),
    )

    response = client.get("/admin/diagnostics/executions/running?limit=50&offset=0")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 15  # running_count(10) + queued_db_count(5)
    assert len(data["executions"]) == 2
    assert data["executions"][0]["execution_id"] == "exec-run-1"


def test_list_orphaned_executions(mocker: pytest_mock.MockFixture):
    mock_execs = [_make_mock_execution("exec-orphan-1", status="RUNNING")]
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_orphaned_executions_details",
        return_value=mock_execs,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_execution_diagnostics",
        return_value=_make_mock_diagnostics(),
    )

    response = client.get("/admin/diagnostics/executions/orphaned?limit=50&offset=0")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 3  # orphaned_running(2) + orphaned_queued(1)
    assert len(data["executions"]) == 1


def test_list_failed_executions(mocker: pytest_mock.MockFixture):
    mock_execs = [_make_mock_failed_execution("exec-fail-1")]
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_failed_executions_details",
        return_value=mock_execs,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_failed_executions_count",
        return_value=42,
    )

    response = client.get(
        "/admin/diagnostics/executions/failed?limit=50&offset=0&hours=24"
    )

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 42
    assert len(data["executions"]) == 1
    assert data["executions"][0]["error_message"] == "Something went wrong"


@pytest.mark.parametrize(
    "query",
    [
        "offset=-1",
        "limit=-1",
        "limit=0",
        "limit=1001",
        "hours=0",
        "hours=-1",
        "hours=8761",
        "hours=1000000000",
    ],
)
def test_list_failed_executions_rejects_out_of_range_params(
    mocker: pytest_mock.MockFixture, query: str
):
    details = mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_failed_executions_details",
        return_value=[],
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_failed_executions_count",
        return_value=0,
    )

    response = client.get(f"/admin/diagnostics/executions/failed?{query}")

    assert response.status_code == 422
    details.assert_not_called()


def test_list_long_running_executions(mocker: pytest_mock.MockFixture):
    mock_execs = [_make_mock_execution("exec-long-1")]
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_long_running_executions_details",
        return_value=mock_execs,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_execution_diagnostics",
        return_value=_make_mock_diagnostics(),
    )

    response = client.get(
        "/admin/diagnostics/executions/long-running?limit=50&offset=0"
    )

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 3  # stuck_running_24h
    assert len(data["executions"]) == 1


def test_list_stuck_queued_executions(mocker: pytest_mock.MockFixture):
    mock_execs = [
        _make_mock_execution("exec-stuck-1", status="QUEUED", started_at=None)
    ]
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_stuck_queued_executions_details",
        return_value=mock_execs,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_execution_diagnostics",
        return_value=_make_mock_diagnostics(),
    )

    response = client.get(
        "/admin/diagnostics/executions/stuck-queued?limit=50&offset=0"
    )

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 2  # stuck_queued_1h
    assert len(data["executions"]) == 1


# ---------------------------------------------------------------------------
# GET endpoints: agent + schedule diagnostics
# ---------------------------------------------------------------------------


def test_get_agent_diagnostics(mocker: pytest_mock.MockFixture):
    mock_diag = AgentDiagnosticsSummary(
        agents_with_active_executions=7,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_agent_diagnostics",
        return_value=mock_diag,
    )

    response = client.get("/admin/diagnostics/agents")

    assert response.status_code == 200
    data = response.json()
    assert data["agents_with_active_executions"] == 7


def test_get_schedule_diagnostics(mocker: pytest_mock.MockFixture):
    mock_metrics = _make_mock_schedule_health()
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_schedule_health_metrics",
        return_value=mock_metrics,
    )

    response = client.get("/admin/diagnostics/schedules")

    assert response.status_code == 200
    data = response.json()
    assert data["user_schedules"] == 10
    assert data["total_orphaned"] == 3
    assert data["total_runs_next_hour"] == 12


def test_list_all_schedules(mocker: pytest_mock.MockFixture):
    mock_schedules = [
        ScheduleDetail(
            schedule_id="sched-1",
            schedule_name="Daily Run",
            graph_id="graph-1",
            graph_name="My Agent",
            graph_version=1,
            user_id="user-1",
            user_email="alice@example.com",
            cron="0 9 * * *",
            timezone="UTC",
            next_run_time=datetime.now(timezone.utc).isoformat(),
        ),
    ]
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_all_schedules_details",
        return_value=mock_schedules,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_schedule_health_metrics",
        return_value=_make_mock_schedule_health(),
    )

    response = client.get("/admin/diagnostics/schedules/all?limit=50&offset=0")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 10
    assert len(data["schedules"]) == 1
    assert data["schedules"][0]["schedule_name"] == "Daily Run"


def test_list_orphaned_schedules(mocker: pytest_mock.MockFixture):
    mock_orphans = [
        OrphanedScheduleDetail(
            schedule_id="sched-orphan-1",
            schedule_name="Ghost Schedule",
            graph_id="graph-deleted",
            graph_version=1,
            user_id="user-1",
            orphan_reason="deleted_graph",
            error_detail=None,
            next_run_time=datetime.now(timezone.utc).isoformat(),
        ),
    ]
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_orphaned_schedules_details",
        return_value=mock_orphans,
    )

    response = client.get("/admin/diagnostics/schedules/orphaned")

    assert response.status_code == 200
    data = response.json()
    assert data["total"] == 1
    assert data["schedules"][0]["orphan_reason"] == "deleted_graph"


# ---------------------------------------------------------------------------
# POST endpoints: bulk stop, cleanup, requeue
# ---------------------------------------------------------------------------


def test_stop_multiple_executions(mocker: pytest_mock.MockFixture):
    owners = mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_execution_owners",
        return_value={
            "exec-0": _owner("user-0"),
            "exec-1": _owner("user-1"),
        },
    )
    stop = mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.stop_graph_execution",
        return_value=AsyncMock(),
    )

    response = client.post(
        "/admin/diagnostics/executions/stop-bulk",
        json={"execution_ids": ["exec-0", "exec-1"]},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["stopped_count"] == 2
    owners.assert_awaited_once_with(["exec-0", "exec-1"])
    assert sorted(
        (call.kwargs["graph_exec_id"], call.kwargs["user_id"])
        for call in stop.await_args_list
    ) == [("exec-0", "user-0"), ("exec-1", "user-1")]


def test_stop_multiple_executions_stops_a_few_at_a_time(
    mocker: pytest_mock.MockFixture,
):
    ids = [f"exec-{n}" for n in range(3 * diagnostics_admin_routes.STOP_CONCURRENCY)]
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_execution_owners",
        return_value={exec_id: _owner("user-1") for exec_id in ids},
    )
    stopping = 0
    most_at_once = 0

    async def stop(
        user_id: str, graph_exec_id: str, wait_timeout: float, cascade: bool
    ) -> None:
        nonlocal stopping, most_at_once
        stopping += 1
        most_at_once = max(most_at_once, stopping)
        await asyncio.sleep(0)
        stopping -= 1

    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.stop_graph_execution",
        side_effect=stop,
    )

    response = client.post(
        "/admin/diagnostics/executions/stop-bulk", json={"execution_ids": ids}
    )

    assert response.json()["stopped_count"] == len(ids)
    assert most_at_once == diagnostics_admin_routes.STOP_CONCURRENCY


def test_stop_multiple_executions_sends_every_cancel_before_any_stop_waits(
    mocker: pytest_mock.MockFixture,
):
    """A run waiting for one of the few stop slots has already been told to stop."""
    ids = [f"exec-{n}" for n in range(3 * diagnostics_admin_routes.STOP_CONCURRENCY)]
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_execution_owners",
        return_value={exec_id: _owner("user-1") for exec_id in ids},
    )
    order: list[str] = []

    async def cancel(graph_exec_ids: list[str]) -> None:
        order.extend(f"cancel {exec_id}" for exec_id in graph_exec_ids)

    async def stop(*, graph_exec_id: str, **_: object) -> None:
        order.append(f"stop {graph_exec_id}")

    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.send_graph_execution_cancels",
        side_effect=cancel,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.stop_graph_execution",
        side_effect=stop,
    )

    response = client.post(
        "/admin/diagnostics/executions/stop-bulk", json={"execution_ids": ids}
    )

    assert response.json()["stopped_count"] == len(ids)
    assert order[: len(ids)] == [f"cancel {exec_id}" for exec_id in ids]


def test_stop_multiple_executions_ends_idle_runs_before_its_deadline_starts(
    mocker: pytest_mock.MockFixture, send_cancels: AsyncMock
):
    """A run that isn't running ignores its cancel, so only its stop ends it; that
    stop comes before the deadline starts, so the deadline can cut off only the
    running runs, which the response lists as still stopping."""
    # A deadline that fires at its first wait: nothing inside it gets to run.
    mocker.patch.object(diagnostics_admin_routes, "STOP_DEADLINE_SECONDS", 0)
    running = ["running-0", "running-1"]
    idle = {
        "queued": ExecutionStatus.QUEUED,
        "incomplete": ExecutionStatus.INCOMPLETE,
        "review": ExecutionStatus.REVIEW,
    }
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_execution_owners",
        return_value={
            **{r: _owner("user-1") for r in running},
            **{r: _owner("user-1", status) for r, status in idle.items()},
        },
    )
    stop = mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.stop_graph_execution",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/admin/diagnostics/executions/stop-bulk",
        json={"execution_ids": [*running, *idle]},
    )

    data = response.json()
    assert sorted(c.kwargs["graph_exec_id"] for c in stop.await_args_list) == sorted(
        idle
    )
    # Outside the deadline, so a run that has started since waits only briefly.
    assert {c.kwargs["wait_timeout"] for c in stop.await_args_list} == {
        diagnostics_admin_routes.IDLE_STOP_WAIT_SECONDS
    }
    assert data["stopped_count"] == len(idle)
    assert data["still_stopping"] == running


def test_stop_multiple_executions_lists_a_run_whose_own_wait_ran_out_as_stopping(
    mocker: pytest_mock.MockFixture,
):
    """Its cancel has gone out, so it's still stopping, not failed."""
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_execution_owners",
        return_value={"slow": _owner("user-1"), "quick": _owner("user-1")},
    )

    async def stop(*, graph_exec_id: str, **_: object) -> None:
        if graph_exec_id == "slow":
            raise TimeoutError("still running")

    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.stop_graph_execution",
        side_effect=stop,
    )

    response = client.post(
        "/admin/diagnostics/executions/stop-bulk",
        json={"execution_ids": ["slow", "quick"]},
    )

    data = response.json()
    assert (data["stopped_count"], data["still_stopping"]) == (1, ["slow"])


def test_stop_multiple_executions_still_stops_every_run_when_the_broker_is_down(
    mocker: pytest_mock.MockFixture,
):
    mocker.patch.object(
        diagnostics_admin_routes,
        "send_graph_execution_cancels",
        executor_utils.send_graph_execution_cancels,
    )
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        side_effect=ConnectionError("broker down"),
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_execution_owners",
        return_value={"run-1": _owner("user-1"), "run-2": _owner("user-1")},
    )
    stop = mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.stop_graph_execution",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/admin/diagnostics/executions/stop-bulk",
        json={"execution_ids": ["run-1", "run-2"]},
    )

    assert response.status_code == 200
    assert sorted(c.kwargs["graph_exec_id"] for c in stop.await_args_list) == [
        "run-1",
        "run-2",
    ]


def test_stop_multiple_executions_none_found(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_execution_owners",
        return_value={},
    )

    response = client.post(
        "/admin/diagnostics/executions/stop-bulk",
        json={"execution_ids": ["nonexistent"]},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert data["stopped_count"] == 0


def test_cleanup_orphaned_executions(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.cleanup_orphaned_executions_bulk",
        return_value=3,
    )

    response = client.post(
        "/admin/diagnostics/executions/cleanup-orphaned",
        json={"execution_ids": ["exec-1", "exec-2", "exec-3"]},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["stopped_count"] == 3


def test_cleanup_orphaned_schedules(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.cleanup_orphaned_schedules_bulk",
        return_value=2,
    )

    response = client.post(
        "/admin/diagnostics/schedules/cleanup-orphaned",
        json={"schedule_ids": ["sched-1", "sched-2"]},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["deleted_count"] == 2


def test_stop_all_long_running_executions(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.stop_all_long_running_executions",
        return_value=5,
    )

    response = client.post("/admin/diagnostics/executions/stop-all-long-running")

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["stopped_count"] == 5


def test_cleanup_all_orphaned_executions(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_all_orphaned_execution_ids",
        return_value=["exec-1", "exec-2"],
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.cleanup_orphaned_executions_bulk",
        return_value=2,
    )

    response = client.post("/admin/diagnostics/executions/cleanup-all-orphaned")

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["stopped_count"] == 2


def test_cleanup_all_orphaned_executions_none(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_all_orphaned_execution_ids",
        return_value=[],
    )

    response = client.post("/admin/diagnostics/executions/cleanup-all-orphaned")

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["stopped_count"] == 0
    assert "No orphaned" in data["message"]


def test_cleanup_all_stuck_queued_executions(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.cleanup_all_stuck_queued_executions",
        return_value=4,
    )

    response = client.post("/admin/diagnostics/executions/cleanup-all-stuck-queued")

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["stopped_count"] == 4


def test_requeue_all_stuck_executions(mocker: pytest_mock.MockFixture):
    mock_exec_metas = [
        GraphExecutionMeta(
            id=f"exec-stuck-{i}",
            user_id=f"user-{i}",
            graph_id="graph-123",
            graph_version=1,
            inputs=None,
            credential_inputs=None,
            nodes_input_masks=None,
            preset_id=None,
            status=AgentExecutionStatus.QUEUED,
            started_at=None,
            ended_at=None,
            stats=None,
        )
        for i in range(3)
    ]
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_all_stuck_queued_execution_ids",
        return_value=["exec-stuck-0", "exec-stuck-1", "exec-stuck-2"],
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=mock_exec_metas,
    )
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.add_graph_execution",
        return_value=AsyncMock(),
    )

    response = client.post("/admin/diagnostics/executions/requeue-all-stuck")

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["requeued_count"] == 3


def test_requeue_all_stuck_executions_none(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_all_stuck_queued_execution_ids",
        return_value=[],
    )

    response = client.post("/admin/diagnostics/executions/requeue-all-stuck")

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["requeued_count"] == 0
    assert "No stuck" in data["message"]


def test_requeue_bulk_none_found(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=[],
    )

    response = client.post(
        "/admin/diagnostics/executions/requeue-bulk",
        json={"execution_ids": ["nonexistent"]},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is False
    assert data["requeued_count"] == 0


def test_stop_single_execution_not_found(mocker: pytest_mock.MockFixture):
    mocker.patch(
        "backend.api.features.admin.diagnostics_admin_routes.get_graph_executions",
        return_value=[],
    )

    response = client.post(
        "/admin/diagnostics/executions/stop",
        json={"execution_id": "nonexistent"},
    )

    assert response.status_code == 404
    assert "not found" in response.json()["detail"]


def _owner(
    user_id: str, status: ExecutionStatus = ExecutionStatus.RUNNING
) -> GraphExecutionOwner:
    return GraphExecutionOwner(user_id=user_id, status=status)
