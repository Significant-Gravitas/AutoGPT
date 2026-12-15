"""Sentry reporting for the limits an agent-graph tool enforces.

A limit a user can hit is logged at ERROR, the only level the backend's Sentry
``LoggingIntegration()`` turns into an event, and grouped into one issue per
limit so a rise in hits is visible per limit rather than per user.
"""

import logging
from typing import Any

import sentry_sdk

logger = logging.getLogger(__name__)


def log_limit_hit(
    limit: str, *, user_id: str | None, measured: int | None, cap: int
) -> None:
    """Report one hit of *limit*, carrying no part of the user's graph.

    *measured* is the size that exceeded *cap*, or None where what the user
    sent has no size (a node id that is not a string).
    """
    fields: dict[str, Any] = {
        "agent_graph_limit": limit,
        "measured": measured,
        "cap": cap,
        "user_id": user_id,
    }
    with sentry_sdk.isolation_scope() as scope:
        # Earlier log lines ride along as breadcrumbs, and some name a node.
        scope.clear_breadcrumbs()
        # Under an MCP call the request-scoped integration has already attached
        # the request body, which is the graph; send_default_pii does not gate
        # it, and a forked isolation scope inherits that processor.
        scope.add_event_processor(_without_request_content)
        scope.set_tag("agent_graph_limit", limit)
        scope.fingerprint = ["copilot-agent-graph-limit", limit]
        if user_id:
            scope.set_user({"id": user_id})
        logger.error(
            f"Copilot agent-graph limit hit: {limit}", extra={"json_fields": fields}
        )


def _without_request_content(event: Any, hint: Any) -> Any:
    """Drop what a request-scoped integration attached to this event.

    Runs after it, being added later on the same scope.
    """
    request = event.get("request")
    if request:
        for key in ("data", "query_string", "cookies"):
            request.pop(key, None)
    return event
