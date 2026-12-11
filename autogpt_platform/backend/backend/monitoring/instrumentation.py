"""
Prometheus instrumentation for FastAPI services.

This module provides centralized metrics collection and instrumentation
for all FastAPI services in the AutoGPT platform.
"""

import logging
import os
from typing import Optional

from fastapi import FastAPI
from prometheus_client import Counter, Gauge, Histogram, Info, start_http_server
from prometheus_fastapi_instrumentator import Instrumentator, metrics

from backend.util.settings import Config

logger = logging.getLogger(__name__)

# Custom business metrics with controlled cardinality
GRAPH_EXECUTIONS = Counter(
    "autogpt_graph_executions_total",
    "Total number of graph executions",
    labelnames=[
        "status"
    ],  # Removed graph_id and user_id to prevent cardinality explosion
)

GRAPH_EXECUTIONS_BY_USER = Counter(
    "autogpt_graph_executions_by_user_total",
    "Total number of graph executions by user (sampled)",
    labelnames=["status"],  # Only status, user_id tracked separately when needed
)

# Terminal outcome of a graph RUN, recorded by the executor when the run's
# final status is persisted. Distinct from GRAPH_EXECUTIONS above, which counts
# execute *requests* at the API and cannot see a run that starts fine and then
# fails ten nodes in. This is the series an "agents are failing" alert reads.
GRAPH_RUN_COMPLETIONS = Counter(
    "autogpt_graph_run_completions_total",
    "Graph runs reaching a terminal status, by status",
    labelnames=["status"],  # COMPLETED / FAILED / TERMINATED — bounded
)

BLOCK_EXECUTIONS = Counter(
    "autogpt_block_executions_total",
    "Total number of block executions",
    labelnames=["block_type", "status"],  # block_type is bounded
)

BLOCK_DURATION = Histogram(
    "autogpt_block_duration_seconds",
    "Duration of block executions in seconds",
    labelnames=["block_type"],
    buckets=[0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60],
)

WEBSOCKET_CONNECTIONS = Gauge(
    "autogpt_websocket_connections_total",
    "Total number of active WebSocket connections",
    # Removed user_id label - track total only to prevent cardinality explosion
)

# What slow WebSocket clients hold in this process, waiting to be sent to them;
# bounded by ws_outbox.MAX_QUEUED_BYTES_PER_PROCESS.
WEBSOCKET_QUEUED_BYTES = Gauge(
    "autogpt_websocket_queued_bytes",
    "Bytes of events waiting for WebSocket clients that read slower than they come",
)

SCHEDULER_JOBS = Gauge(
    "autogpt_scheduler_jobs",
    "Current number of scheduled jobs",
    labelnames=["job_type", "status"],
)

# Scheduled copilot turns that were dispatched but then failed while running:
# the turn itself errored, or a tool it called returned an error. Counted in
# the copilot executor, because the scheduler only sees the dispatch.
COPILOT_SCHEDULED_TURN_FAILURES = Counter(
    "autogpt_copilot_scheduled_turn_failures_total",
    "Scheduled copilot turns that failed after dispatch",
    labelnames=["reason", "tool"],
)

# Every Stripe SDK call, by resource/method and how it ended. Stripe applies
# its rate limit per account rather than per endpoint, so the rate_limited
# outcome is worth alerting on regardless of which call path produced it.
STRIPE_REQUESTS = Counter(
    "autogpt_stripe_requests_total",
    "Stripe API requests by resource, method and outcome",
    labelnames=["resource", "method", "outcome"],
)

STRIPE_REQUEST_DURATION = Histogram(
    "autogpt_stripe_request_duration_seconds",
    "Stripe API request duration in seconds",
    labelnames=["resource", "method"],
)

DATABASE_QUERIES = Histogram(
    "autogpt_database_query_duration_seconds",
    "Duration of database queries in seconds",
    labelnames=["operation", "table"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5],
)

RABBITMQ_MESSAGES = Counter(
    "autogpt_rabbitmq_messages_total",
    "Total number of RabbitMQ messages",
    labelnames=["queue", "status"],
)

AUTHENTICATION_ATTEMPTS = Counter(
    "autogpt_auth_attempts_total",
    "Total number of authentication attempts",
    labelnames=["method", "status"],
)

API_KEY_USAGE = Counter(
    "autogpt_api_key_usage_total",
    "API key usage by provider",
    labelnames=["provider", "block_type", "status"],
)

# Function/operation level metrics with controlled cardinality
GRAPH_OPERATIONS = Counter(
    "autogpt_graph_operations_total",
    "Graph operations by type",
    labelnames=["operation", "status"],  # create, update, delete, execute, etc.
)

USER_OPERATIONS = Counter(
    "autogpt_user_operations_total",
    "User operations by type",
    labelnames=["operation", "status"],  # login, register, update_profile, etc.
)

RATE_LIMIT_HITS = Counter(
    "autogpt_rate_limit_hits_total",
    "Number of rate limit hits",
    labelnames=["endpoint"],  # Removed user_id to prevent cardinality explosion
)

LEGACY_API_PATH_HITS = Counter(
    "autogpt_legacy_api_path_requests_total",
    "Requests to the internal API at a path from before it moved under /api/internal",
    labelnames=["segment"],
)

ONBOARDING_VOICE_REFUSALS = Counter(
    "autogpt_onboarding_voice_refusals_total",
    "Onboarding voice calls refused at a budget, by scope (voice_interview: "
    "the account's voice budget; voice_start: the start budget) and the "
    "window that refused it (hour or day for the start budget, lifetime for "
    "the voice budget, which has no window)",
    labelnames=["scope", "window"],
)

SERVICE_INFO = Info(
    "autogpt_service",
    "Service information",
)

METRICS_ENV_VAR = "ENABLE_METRICS"


def metrics_enabled() -> bool:
    """The switch the HTTP instrumentation obeys, read the way it reads it."""
    return os.getenv(METRICS_ENV_VAR, "False").lower() in ("true", "1")


def start_metrics_server(port: int) -> None:
    """Serve this process's metrics on a listener of their own, when they are on.

    The public servers call this instead of routing /metrics on their app, so
    no client of theirs can read the metrics. Bound like the executors'
    metrics: pyro_host is every service's internal listener address.
    """
    if metrics_enabled():
        start_http_server(port, addr=Config().pyro_host)


def instrument_fastapi(
    app: FastAPI,
    service_name: str,
    expose_endpoint: bool = True,
    endpoint: str = "/metrics",
    include_in_schema: bool = False,
    excluded_handlers: Optional[list] = None,
) -> Instrumentator:
    """
    Instrument a FastAPI application with Prometheus metrics.

    Args:
        app: FastAPI application instance
        service_name: Name of the service for metrics labeling
        expose_endpoint: Whether to expose /metrics endpoint
        endpoint: Path for metrics endpoint
        include_in_schema: Whether to include metrics endpoint in OpenAPI schema
        excluded_handlers: List of paths to exclude from metrics

    Returns:
        Configured Instrumentator instance
    """

    # Set service info
    try:
        from importlib.metadata import version

        service_version = version("autogpt-platform-backend")
    except Exception:
        service_version = "unknown"

    SERVICE_INFO.info(
        {
            "service": service_name,
            "version": service_version,
        }
    )

    # Create instrumentator with default metrics
    # Use service-specific inprogress_name to avoid duplicate registration
    # when multiple FastAPI apps are instrumented in the same process
    service_subsystem = service_name.replace("-", "_")
    instrumentator = Instrumentator(
        should_group_status_codes=True,
        should_ignore_untemplated=True,
        should_respect_env_var=True,
        should_instrument_requests_inprogress=True,
        excluded_handlers=excluded_handlers or ["/health", "/readiness"],
        env_var_name=METRICS_ENV_VAR,
        inprogress_name=f"autogpt_{service_subsystem}_http_requests_inprogress",
        inprogress_labels=True,
    )

    # Add default HTTP metrics
    instrumentator.add(
        metrics.default(
            metric_namespace="autogpt",
            metric_subsystem=service_name.replace("-", "_"),
        )
    )

    # Add request size metrics
    instrumentator.add(
        metrics.request_size(
            metric_namespace="autogpt",
            metric_subsystem=service_name.replace("-", "_"),
        )
    )

    # Add response size metrics
    instrumentator.add(
        metrics.response_size(
            metric_namespace="autogpt",
            metric_subsystem=service_name.replace("-", "_"),
        )
    )

    # Add latency metrics with custom buckets for better granularity
    instrumentator.add(
        metrics.latency(
            metric_namespace="autogpt",
            metric_subsystem=service_name.replace("-", "_"),
            buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60],
        )
    )

    # Add combined metrics (requests by method and status)
    instrumentator.add(
        metrics.combined_size(
            metric_namespace="autogpt",
            metric_subsystem=service_name.replace("-", "_"),
        )
    )

    # Instrument the app
    instrumentator.instrument(app)

    # Expose metrics endpoint if requested
    if expose_endpoint:
        instrumentator.expose(
            app,
            endpoint=endpoint,
            include_in_schema=include_in_schema,
            tags=["monitoring"] if include_in_schema else None,
        )
        logger.info(f"Metrics endpoint exposed at {endpoint} for {service_name}")

    return instrumentator


def record_graph_execution(graph_id: str, status: str, user_id: str):
    """Record a graph execution event.

    Args:
        graph_id: Graph identifier (kept for future sampling/debugging)
        status: Execution status (success/error/validation_error)
        user_id: User identifier (kept for future sampling/debugging)
    """
    # Track overall executions without high-cardinality labels
    GRAPH_EXECUTIONS.labels(status=status).inc()

    # Optionally track per-user executions (implement sampling if needed)
    # For now, just track status to avoid cardinality explosion
    GRAPH_EXECUTIONS_BY_USER.labels(status=status).inc()


def record_graph_run_completion(status: str):
    """Record a graph run reaching a terminal status (COMPLETED/FAILED/TERMINATED)."""
    GRAPH_RUN_COMPLETIONS.labels(status=status).inc()


def record_block_execution(block_type: str, status: str, duration: float):
    """Record a block execution event with duration."""
    BLOCK_EXECUTIONS.labels(block_type=block_type, status=status).inc()
    BLOCK_DURATION.labels(block_type=block_type).observe(duration)


def update_websocket_connections(user_id: str, delta: int):
    """Update the number of active WebSocket connections.

    Args:
        user_id: User identifier (kept for future sampling/debugging)
        delta: Change in connection count (+1 for connect, -1 for disconnect)
    """
    # Track total connections without user_id to prevent cardinality explosion
    if delta > 0:
        WEBSOCKET_CONNECTIONS.inc(delta)
    else:
        WEBSOCKET_CONNECTIONS.dec(abs(delta))


def update_websocket_queued_bytes(delta: int) -> None:
    """Change the bytes waiting for WebSocket clients by ``delta``."""
    WEBSOCKET_QUEUED_BYTES.inc(delta)


def record_stripe_request(resource: str, method: str, outcome: str, duration: float):
    """Record one Stripe API call. ``outcome`` is one of ok / rate_limited /
    connection_error / timeout / api_error (see backend.data.stripe_client)."""
    STRIPE_REQUESTS.labels(resource=resource, method=method, outcome=outcome).inc()
    STRIPE_REQUEST_DURATION.labels(resource=resource, method=method).observe(duration)


def record_database_query(operation: str, table: str, duration: float):
    """Record a database query with duration."""
    DATABASE_QUERIES.labels(operation=operation, table=table).observe(duration)


def record_rabbitmq_message(queue: str, status: str):
    """Record a RabbitMQ message event."""
    RABBITMQ_MESSAGES.labels(queue=queue, status=status).inc()


def record_authentication_attempt(method: str, status: str):
    """Record an authentication attempt."""
    AUTHENTICATION_ATTEMPTS.labels(method=method, status=status).inc()


def record_api_key_usage(provider: str, block_type: str, status: str):
    """Record API key usage by provider and block."""
    API_KEY_USAGE.labels(provider=provider, block_type=block_type, status=status).inc()


def record_rate_limit_hit(endpoint: str, user_id: str):
    """Record a rate limit hit.

    Args:
        endpoint: API endpoint that was rate limited
        user_id: User identifier (kept for future sampling/debugging)
    """
    RATE_LIMIT_HITS.labels(endpoint=endpoint).inc()


def record_legacy_api_path_hit(segment: str):
    """Record a request to the internal API at its path from before ``/api/internal``."""
    LEGACY_API_PATH_HITS.labels(segment=segment).inc()


def record_onboarding_voice_refusal(scope: str, window: str):
    """Record an onboarding voice call refused at the budget *scope*, by
    the *window* that refused it: ``hour`` or ``day`` for the start budget,
    ``lifetime`` for the account's voice budget."""
    ONBOARDING_VOICE_REFUSALS.labels(scope=scope, window=window).inc()


def record_graph_operation(operation: str, status: str):
    """Record a graph operation (create, update, delete, execute, etc.)."""
    GRAPH_OPERATIONS.labels(operation=operation, status=status).inc()


def record_user_operation(operation: str, status: str):
    """Record a user operation (login, register, etc.)."""
    USER_OPERATIONS.labels(operation=operation, status=status).inc()
