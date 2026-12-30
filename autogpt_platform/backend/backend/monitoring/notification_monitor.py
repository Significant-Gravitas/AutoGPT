"""Scheduled passes for the email system.

Three jobs, matching the families that are not purely event-driven: the
Alert's debounce window has to be emptied on a timer, the Briefing has to catch
each user's local morning, and Otto's task email waits for a task to go quiet.
"""

import logging

from backend.util.clients import get_notification_manager_client

logger = logging.getLogger(__name__)


def flush_matured_alerts() -> None:
    """Send everything that has sat out the ten-minute debounce window."""
    try:
        get_notification_manager_client().flush_matured_alerts()
    except Exception:
        logger.exception("Error flushing matured alerts")


def send_due_briefings() -> None:
    """Assemble briefings for the users whose local ~07:30 this hour is."""
    try:
        get_notification_manager_client().send_due_briefings()
    except Exception:
        logger.exception("Error sending due briefings")


def send_due_task_updates() -> None:
    """Queue Otto's email for tasks that need the person or have a result."""
    try:
        get_notification_manager_client().send_due_task_updates()
    except Exception:
        logger.exception("Error sending due task emails")
