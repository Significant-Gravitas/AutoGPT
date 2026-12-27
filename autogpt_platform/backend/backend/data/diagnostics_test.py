"""Unit tests for diagnostics data layer functions."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pika.exceptions import ChannelClosedByBroker

from backend.data.diagnostics import (
    _calculate_total_runs,
    _detect_orphaned_schedules,
    get_execution_diagnostics,
    get_rabbitmq_cancel_queue_depth,
    get_rabbitmq_queue_depth,
    get_schedule_health_metrics,
)
from backend.executor.scheduler_models import GraphExecutionJobInfo

# ---------------------------------------------------------------------------
# get_execution_diagnostics tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_execution_diagnostics_full():
    """Test get_execution_diagnostics aggregates all data correctly."""
    mock_row = {
        "running_count": 10,
        "queued_db_count": 5,
        "orphaned_running": 2,
        "orphaned_queued": 1,
        "failed_count_1h": 3,
        "failed_count_24h": 12,
        "stuck_running_24h": 1,
        "stuck_running_1h": 2,
        "stuck_queued_1h": 4,
        "queued_never_started": 3,
        "invalid_queued_with_start": 1,
        "invalid_running_without_start": 0,
        "completed_1h": 50,
        "completed_24h": 600,
    }

    mock_exec = MagicMock()
    mock_exec.started_at = datetime.now(timezone.utc) - timedelta(hours=48)

    with (
        patch(
            "backend.data.diagnostics.query_raw_with_schema",
            new_callable=AsyncMock,
            return_value=[mock_row],
        ) as mock_query,
        patch(
            "backend.data.diagnostics.get_rabbitmq_queue_depth",
            return_value=7,
        ),
        patch(
            "backend.data.diagnostics.get_rabbitmq_cancel_queue_depth",
            return_value=2,
        ),
        patch(
            "backend.data.diagnostics.get_graph_executions",
            new_callable=AsyncMock,
            return_value=[mock_exec],
        ),
    ):
        result = await get_execution_diagnostics()

    sql = mock_query.await_args.args[0]
    assert sql.count('AND "endedAt" >=') == 4
    assert 'AND "updatedAt" >=' not in sql

    assert result.running_count == 10
    assert result.queued_db_count == 5
    assert result.orphaned_running == 2
    assert result.orphaned_queued == 1
    assert result.failed_count_1h == 3
    assert result.failed_count_24h == 12
    assert result.failure_rate_24h == 12 / 24.0
    assert result.stuck_running_24h == 1
    assert result.stuck_running_1h == 2
    assert result.stuck_queued_1h == 4
    assert result.queued_never_started == 3
    assert result.invalid_queued_with_start == 1
    assert result.invalid_running_without_start == 0
    assert result.completed_1h == 50
    assert result.completed_24h == 600
    assert result.throughput_per_hour == 600 / 24.0
    assert result.rabbitmq_queue_depth == 7
    assert result.cancel_queue_depth == 2
    assert result.oldest_running_hours is not None
    assert result.oldest_running_hours > 47.0


@pytest.mark.asyncio
async def test_get_execution_diagnostics_empty_db():
    """Test get_execution_diagnostics with empty database."""
    with (
        patch(
            "backend.data.diagnostics.query_raw_with_schema",
            new_callable=AsyncMock,
            return_value=[{}],
        ),
        patch(
            "backend.data.diagnostics.get_rabbitmq_queue_depth",
            return_value=-1,
        ),
        patch(
            "backend.data.diagnostics.get_rabbitmq_cancel_queue_depth",
            return_value=-1,
        ),
        patch(
            "backend.data.diagnostics.get_graph_executions",
            new_callable=AsyncMock,
            return_value=[],
        ),
    ):
        result = await get_execution_diagnostics()

    assert result.running_count == 0
    assert result.queued_db_count == 0
    assert result.failure_rate_24h == 0.0
    assert result.throughput_per_hour == 0.0
    assert result.oldest_running_hours is None
    assert result.rabbitmq_queue_depth == -1
    assert result.cancel_queue_depth == -1


@pytest.mark.asyncio
async def test_get_execution_diagnostics_no_started_at():
    """Test oldest_running_hours when oldest execution has no started_at."""
    mock_row = {
        "running_count": 1,
        "queued_db_count": 0,
        "orphaned_running": 0,
        "orphaned_queued": 0,
        "failed_count_1h": 0,
        "failed_count_24h": 0,
        "stuck_running_24h": 0,
        "stuck_running_1h": 0,
        "stuck_queued_1h": 0,
        "queued_never_started": 0,
        "invalid_queued_with_start": 0,
        "invalid_running_without_start": 1,
        "completed_1h": 0,
        "completed_24h": 0,
    }

    mock_exec = MagicMock()
    mock_exec.started_at = None

    with (
        patch(
            "backend.data.diagnostics.query_raw_with_schema",
            new_callable=AsyncMock,
            return_value=[mock_row],
        ),
        patch(
            "backend.data.diagnostics.get_rabbitmq_queue_depth",
            return_value=0,
        ),
        patch(
            "backend.data.diagnostics.get_rabbitmq_cancel_queue_depth",
            return_value=0,
        ),
        patch(
            "backend.data.diagnostics.get_graph_executions",
            new_callable=AsyncMock,
            return_value=[mock_exec],
        ),
    ):
        result = await get_execution_diagnostics()

    assert result.oldest_running_hours is None


# ---------------------------------------------------------------------------
# RabbitMQ queue depth tests
# ---------------------------------------------------------------------------


def test_rabbitmq_queue_depth_success():
    """Test successful RabbitMQ queue depth retrieval."""
    mock_method_frame = MagicMock()
    mock_method_frame.method.message_count = 42

    mock_channel = MagicMock()
    mock_channel.queue_declare.return_value = mock_method_frame

    mock_rabbitmq = MagicMock()
    mock_rabbitmq._channel = mock_channel

    with (
        patch(
            "backend.data.diagnostics.create_execution_queue_config",
            return_value=MagicMock(),
        ),
        patch(
            "backend.data.diagnostics.SyncRabbitMQ",
            return_value=mock_rabbitmq,
        ),
    ):
        result = get_rabbitmq_queue_depth()

    assert result == 42
    mock_rabbitmq.connect.assert_called_once()
    mock_rabbitmq.disconnect.assert_called_once()


def test_rabbitmq_queue_depth_connection_error():
    """Test RabbitMQ queue depth returns -1 on connection error."""
    mock_rabbitmq = MagicMock()
    mock_rabbitmq.connect.side_effect = Exception("Connection refused")

    with (
        patch(
            "backend.data.diagnostics.create_execution_queue_config",
            return_value=MagicMock(),
        ),
        patch(
            "backend.data.diagnostics.SyncRabbitMQ",
            return_value=mock_rabbitmq,
        ),
    ):
        result = get_rabbitmq_queue_depth()

    assert result == -1


def test_rabbitmq_queue_depth_no_channel():
    """Test RabbitMQ queue depth when channel is None."""
    mock_rabbitmq = MagicMock()
    mock_rabbitmq._channel = None

    with (
        patch(
            "backend.data.diagnostics.create_execution_queue_config",
            return_value=MagicMock(),
        ),
        patch(
            "backend.data.diagnostics.SyncRabbitMQ",
            return_value=mock_rabbitmq,
        ),
    ):
        result = get_rabbitmq_queue_depth()

    # Should return -1 because RuntimeError is caught
    assert result == -1


def test_rabbitmq_cancel_queue_depth_success():
    """Test successful RabbitMQ cancel queue depth retrieval."""
    mock_method_frame = MagicMock()
    mock_method_frame.method.message_count = 5

    mock_channel = MagicMock()
    mock_channel.queue_declare.return_value = mock_method_frame

    mock_rabbitmq = MagicMock()
    mock_rabbitmq._channel = mock_channel

    with (
        patch(
            "backend.data.diagnostics.create_execution_queue_config",
            return_value=MagicMock(),
        ),
        patch(
            "backend.data.diagnostics.SyncRabbitMQ",
            return_value=mock_rabbitmq,
        ),
    ):
        result = get_rabbitmq_cancel_queue_depth()

    assert result == 5


def test_rabbitmq_cancel_queue_depth_is_zero_when_the_retired_queue_is_gone():
    """An environment created after the per-pod split never declared the
    fleet-wide queue; absent means nothing is stuck, not an error."""
    mock_channel = MagicMock()
    mock_channel.queue_declare.side_effect = ChannelClosedByBroker(404, "NOT_FOUND")
    mock_rabbitmq = MagicMock()
    mock_rabbitmq._channel = mock_channel

    with (
        patch(
            "backend.data.diagnostics.create_execution_queue_config",
            return_value=MagicMock(),
        ),
        patch(
            "backend.data.diagnostics.SyncRabbitMQ",
            return_value=mock_rabbitmq,
        ),
    ):
        result = get_rabbitmq_cancel_queue_depth()

    assert result == 0


def test_rabbitmq_cancel_queue_depth_error():
    """Test RabbitMQ cancel queue depth returns -1 on error."""
    mock_rabbitmq = MagicMock()
    mock_rabbitmq.connect.side_effect = Exception("Connection refused")

    with (
        patch(
            "backend.data.diagnostics.create_execution_queue_config",
            return_value=MagicMock(),
        ),
        patch(
            "backend.data.diagnostics.SyncRabbitMQ",
            return_value=mock_rabbitmq,
        ),
    ):
        result = get_rabbitmq_cancel_queue_depth()

    assert result == -1


def test_rabbitmq_disconnect_error_handled():
    """Test that disconnect errors are handled gracefully."""
    mock_method_frame = MagicMock()
    mock_method_frame.method.message_count = 10

    mock_channel = MagicMock()
    mock_channel.queue_declare.return_value = mock_method_frame

    mock_rabbitmq = MagicMock()
    mock_rabbitmq._channel = mock_channel
    mock_rabbitmq.disconnect.side_effect = Exception("Disconnect failed")

    with (
        patch(
            "backend.data.diagnostics.create_execution_queue_config",
            return_value=MagicMock(),
        ),
        patch(
            "backend.data.diagnostics.SyncRabbitMQ",
            return_value=mock_rabbitmq,
        ),
    ):
        # Should still return the count even if disconnect fails
        result = get_rabbitmq_queue_depth()

    assert result == 10


# ---------------------------------------------------------------------------
# _calculate_total_runs tests
# ---------------------------------------------------------------------------


def _schedule(
    cron: str, zone: str | None = "UTC", next_run_time: str = "", id: str = "schedule"
) -> GraphExecutionJobInfo:
    return GraphExecutionJobInfo.model_construct(
        id=id, name=id, cron=cron, timezone=zone, next_run_time=next_run_time
    )


def _runs(schedule: GraphExecutionJobInfo, start: str) -> tuple[int, int]:
    """The two numbers the page shows: runs in the next hour, and in 24 hours."""
    now = datetime.fromisoformat(start)
    hour, day = now + timedelta(hours=1), now + timedelta(hours=24)
    return (
        _calculate_total_runs([schedule], now, hour),
        _calculate_total_runs([schedule], now, day),
    )


@pytest.mark.asyncio
async def test_schedule_health_metrics_counts_a_run_in_the_schedules_time_zone():
    """17:30 in Tokyo is 08:30 UTC: within the hour, not nine hours later."""

    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 16, 8, 0, tzinfo=timezone.utc)

    tokyo = _schedule("30 17 * * *", "Asia/Tokyo", "2026-11-16T17:30:00+09:00", "tokyo")
    orphaned = _schedule("0 * * * *", "UTC", "2026-11-16T09:00:00+00:00", "orphan")
    scheduler = MagicMock(
        get_graph_execution_schedules=AsyncMock(return_value=[tokyo, orphaned])
    )
    orphans = {
        "deleted_graph": ["orphan"],
        "no_library_access": [],
        "invalid_credentials": [],
        "validation_failed": [],
    }

    with (
        patch("backend.data.diagnostics.datetime", FixedDateTime),
        patch("backend.data.diagnostics.get_scheduler_client", return_value=scheduler),
        patch(
            "backend.data.diagnostics._detect_orphaned_schedules",
            new=AsyncMock(return_value=orphans),
        ),
    ):
        metrics = await get_schedule_health_metrics()

    assert (metrics.schedules_next_hour, metrics.total_runs_next_hour) == (1, 1)
    assert (metrics.schedules_next_24h, metrics.total_runs_next_24h) == (1, 1)


def test_calculate_total_runs_multiple_schedules():
    """Test total runs across multiple schedules."""
    now = datetime(2026, 4, 17, 0, 0, 0, tzinfo=timezone.utc)
    schedules = [_schedule("0 * * * *"), _schedule("*/30 * * * *")]

    result = _calculate_total_runs(schedules, now, now + timedelta(hours=2))
    # 01:00, 02:00, and 00:30, 01:00, 01:30, 02:00
    assert result == 6


def test_calculate_total_runs_skips_a_schedule_it_cannot_read():
    now = datetime(2026, 4, 17, 0, 0, 0, tzinfo=timezone.utc)
    schedules = [_schedule("invalid cron expression"), _schedule("0 * * * *")]

    assert _calculate_total_runs(schedules, now, now + timedelta(hours=1)) == 1


@pytest.mark.parametrize("zone", [None, "", "Unknown/Zone"])
def test_calculate_total_runs_uses_utc_without_a_known_time_zone(zone: str | None):
    assert _runs(_schedule("30 9 * * *", zone), "2026-06-01T09:00:00Z") == (1, 1)


@pytest.mark.parametrize(
    ("cron", "zone", "start", "expected"),
    [
        pytest.param(
            "0 9 * * *",
            "Asia/Tokyo",
            "2026-11-19T23:00:00Z",
            (1, 1),
            id="includes-local-run-at-end",
        ),
        pytest.param(
            "0 9 * * *",
            "Asia/Tokyo",
            "2026-11-20T00:00:00Z",
            (0, 1),
            id="excludes-local-run-at-start",
        ),
        pytest.param(
            "0 9 * * 1-1",
            "UTC",
            "2026-11-17T08:30:00Z",
            (0, 0),
            id="single-day-weekday-range",
        ),
        pytest.param(
            "0 9 1 * mon",
            "UTC",
            "2026-11-16T08:30:00Z",
            (0, 0),
            id="day-of-month-and-weekday-intersection",
        ),
        pytest.param(
            "0-0/5 * * * *",
            "UTC",
            "2026-06-01T00:00:00Z",
            (1, 24),
            id="zero-width-minute-range-with-step",
        ),
        pytest.param(
            "* * * * *",
            "UTC",
            "2026-06-01T00:00:00Z",
            (60, 1440),
            id="every-minute",
        ),
    ],
)
def test_calculate_total_runs_reads_a_cron_as_the_scheduler_does(
    cron: str, zone: str, start: str, expected: tuple[int, int]
):
    assert _runs(_schedule(cron, zone), start) == expected


@pytest.mark.parametrize(
    ("cron", "start", "next_run_time", "expected"),
    [
        pytest.param(
            "30 2 * * *",
            "2026-03-08T07:05:00Z",
            "2026-03-08T02:30:00-05:00",
            (1, 2),
            id="spring-forward-run-queued-the-day-before",
        ),
        pytest.param(
            "30 2,3,23 * * *",
            "2026-03-08T04:00:00Z",
            "2026-03-07T23:30:00-05:00",
            (1, 3),
            id="spring-forward-skipped-hour-runs-once",
        ),
        pytest.param(
            "30 1 * * *",
            "2026-11-01T04:59:00Z",
            "2026-11-01T01:30:00-04:00",
            (1, 2),
            id="fall-back-repeated-hour-runs-twice",
        ),
        pytest.param(
            "0 9 * * *",
            "2026-06-01T04:00:00Z",
            "2026-05-31T09:00:00-04:00",
            (0, 1),
            id="stored-run-already-past-is-recomputed",
        ),
    ],
)
def test_calculate_total_runs_follows_the_scheduler_when_the_clocks_change(
    cron: str, start: str, next_run_time: str, expected: tuple[int, int]
):
    schedule = _schedule(cron, "America/New_York", next_run_time)

    assert _runs(schedule, start) == expected


def test_calculate_total_runs_empty():
    """Test with no schedules."""
    now = datetime(2026, 4, 17, 0, 0, 0, tzinfo=timezone.utc)
    end = now + timedelta(hours=1)

    result = _calculate_total_runs([], now, end)
    assert result == 0


# ---------------------------------------------------------------------------
# _detect_orphaned_schedules tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_detect_orphaned_schedules_deleted_graph():
    """Test detection of schedules with deleted graphs."""
    schedule = MagicMock()
    schedule.id = "sched-1"
    schedule.graph_id = "graph-deleted"
    schedule.graph_version = 1
    schedule.user_id = "user-1"

    with patch("backend.data.diagnostics.AgentGraph.prisma") as mock_graph_prisma:
        mock_graph_prisma.return_value.find_unique = AsyncMock(return_value=None)

        result = await _detect_orphaned_schedules([schedule])

    assert "sched-1" in result["deleted_graph"]
    assert len(result["no_library_access"]) == 0


@pytest.mark.asyncio
async def test_detect_orphaned_schedules_no_library_access():
    """Test detection of schedules where user lost library access."""
    schedule = MagicMock()
    schedule.id = "sched-2"
    schedule.graph_id = "graph-1"
    schedule.graph_version = 1
    schedule.user_id = "user-2"

    mock_graph = MagicMock()

    with (
        patch("backend.data.diagnostics.AgentGraph.prisma") as mock_graph_prisma,
        patch("backend.data.diagnostics.LibraryAgent.prisma") as mock_lib_prisma,
    ):
        mock_graph_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(return_value=None)

        result = await _detect_orphaned_schedules([schedule])

    assert "sched-2" in result["no_library_access"]
    assert len(result["deleted_graph"]) == 0


@pytest.mark.asyncio
async def test_detect_orphaned_schedules_validation_error():
    """Test detection of schedules that fail validation."""
    schedule = MagicMock()
    schedule.id = "sched-3"
    schedule.graph_id = "graph-1"
    schedule.graph_version = 1
    schedule.user_id = "user-3"

    with patch("backend.data.diagnostics.AgentGraph.prisma") as mock_graph_prisma:
        mock_graph_prisma.return_value.find_unique = AsyncMock(
            side_effect=Exception("DB connection error")
        )

        result = await _detect_orphaned_schedules([schedule])

    assert "sched-3" in result["validation_failed"]


@pytest.mark.asyncio
async def test_detect_orphaned_schedules_healthy():
    """Test that healthy schedules are not flagged."""
    schedule = MagicMock()
    schedule.id = "sched-ok"
    schedule.graph_id = "graph-1"
    schedule.graph_version = 1
    schedule.user_id = "user-1"

    mock_graph = MagicMock()
    mock_library_agent = MagicMock()

    with (
        patch("backend.data.diagnostics.AgentGraph.prisma") as mock_graph_prisma,
        patch("backend.data.diagnostics.LibraryAgent.prisma") as mock_lib_prisma,
    ):
        mock_graph_prisma.return_value.find_unique = AsyncMock(return_value=mock_graph)
        mock_lib_prisma.return_value.find_first = AsyncMock(
            return_value=mock_library_agent
        )

        result = await _detect_orphaned_schedules([schedule])

    assert len(result["deleted_graph"]) == 0
    assert len(result["no_library_access"]) == 0
    assert len(result["validation_failed"]) == 0
