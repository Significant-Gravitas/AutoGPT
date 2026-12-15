"""Best-effort recording of new schedules, whichever surface created them.

The scheduler is the one place every schedule passes through (REST route,
copilot tools, expert installs), so it records each new schedule once: a
``schedule.created`` ActivityEvent for the Home feed and the ``analytics.*``
views, and a ``schedule_created`` product event. Mirrors
``backend.executor.activity_events`` for run completions: recording the
schedule must never fail or delay the schedule.

The activity event goes through the DatabaseManager RPC, whose client keeps
retrying for a long time while the service is unreachable. That write is
therefore handed to a small background worker pool: the schedule call returns
immediately and a DatabaseManager outage costs a log line, not a stalled
scheduler. The pool is bounded so an outage queues records instead of
spawning a thread per schedule, and its workers are joined at interpreter
exit so an in-flight write is not cut off by shutdown.
"""

import logging
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from threading import Lock

from pydantic import BaseModel

from backend.data.activity_event import ActivityEventDraft
from backend.util import product_analytics
from backend.util.clients import get_database_manager_client
from backend.util.product_analytics import ScheduleTarget

logger = logging.getLogger(__name__)


class ScheduleCreatedRecord(BaseModel):
    user_id: str
    schedule_id: str
    title: str
    target: ScheduleTarget
    expert_id: str | None = None
    organization_id: str | None = None
    cron: str | None = None
    run_at: datetime | None = None
    graph_id: str | None = None
    session_id: str | None = None
    next_run_time: str | None = None


def record_schedule_created(record: ScheduleCreatedRecord) -> None:
    try:
        _submit(lambda: _write_activity_event(record))
    except Exception:
        logger.warning(
            "Failed to submit schedule.created for %s",
            record.schedule_id,
            exc_info=True,
        )
    product_analytics.track_schedule_created(
        user_id=record.user_id,
        schedule_id=record.schedule_id,
        target=record.target,
        expert_id=record.expert_id,
        cron=record.cron,
        run_at=record.run_at,
        graph_id=record.graph_id,
        session_id=record.session_id,
    )


def _write_activity_event(record: ScheduleCreatedRecord) -> None:
    try:
        get_database_manager_client().create_activity_event(
            user_id=record.user_id,
            draft=ActivityEventDraft(
                category="SCHEDULE",
                event_type="schedule.created",
                title=record.title,
                schedule_id=record.schedule_id,
                expert_id=record.expert_id,
                organization_id=record.organization_id,
                session_id=record.session_id,
                object_id=record.graph_id,
                data={
                    "target": record.target,
                    "cron": record.cron,
                    "run_at": record.run_at.isoformat() if record.run_at else None,
                    "next_run_time": record.next_run_time,
                    "is_recurring": record.cron is not None,
                },
            ),
            # Minted once, so the client's resend after a lost answer
            # records the event once.
            event_id=str(uuid.uuid4()),
        )
    except Exception:
        logger.warning(
            "Failed to record schedule.created for %s",
            record.schedule_id,
            exc_info=True,
        )


_executor: ThreadPoolExecutor | None = None
_executor_lock = Lock()


def _submit(work: Callable[[], None]) -> None:
    """Run *work* off the caller's thread. Tests replace this to run inline."""
    global _executor
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="schedule-created-activity-event"
            )
        executor = _executor
    executor.submit(work)
