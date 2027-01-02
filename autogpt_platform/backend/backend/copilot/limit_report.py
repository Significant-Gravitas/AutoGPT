"""One report per copilot limit a user can hit, so none of them goes unnoticed."""

import logging
from typing import Any

import sentry_sdk

logger = logging.getLogger(__name__)


def cut_to_limit(text: str, cap: int, limit: str, user_id: str | None) -> str:
    """Cut *text* to *cap*, reporting the hit when there is one."""
    if len(text) <= cap:
        return text
    report_limit_hit(limit, len(text), cap, user_id)
    return text[:cap]


def report_limit_hit(
    limit: str,
    size: int,
    cap: int,
    user_id: str | None,
    session_id: str | None = None,
) -> None:
    """Log at ERROR so Sentry gets an event, grouped into one issue per limit.

    Carries the measured size and the cap, never the text itself. Breadcrumbs
    are cleared, so a limit bound to one chat passes its *session_id* here or
    the event cannot name it.
    """
    fields: dict[str, Any] = {
        "copilot_limit": limit,
        "size": size,
        "cap": cap,
        "user_id": user_id,
    }
    if session_id:
        fields["session_id"] = session_id
    with sentry_sdk.isolation_scope() as scope:
        # A turn's earlier log lines ride along as breadcrumbs, and carry text.
        scope.clear_breadcrumbs()
        scope.set_tag("copilot_limit", limit)
        scope.fingerprint = ["copilot-limit", limit]
        if user_id:
            scope.set_user({"id": user_id})
        logger.error(f"Copilot limit hit: {limit}", extra={"json_fields": fields})
