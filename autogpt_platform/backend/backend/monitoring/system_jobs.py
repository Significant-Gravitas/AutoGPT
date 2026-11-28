"""The monitoring package's system jobs. ``backend/scheduler_service.py`` lists
them for the scheduler."""

from zoneinfo import ZoneInfo

from apscheduler.triggers.cron import CronTrigger

from backend.data.api_activity import no_plan_report_enabled
from backend.monitoring.no_plan_activity_monitor import report_no_plan_api_activity
from backend.util.settings import Config
from backend.util.system_jobs import (
    SCHEDULER_OPERATION_TIMEOUT_SECONDS,
    SystemJob,
    run_on_scheduler_loop,
)


def monitoring_system_jobs(_: Config) -> list[SystemJob]:
    return [
        # Just after the UTC day it reports ends, and only where an account can be
        # without a plan; kept like the PostHog sweep, so a late restart still runs it.
        SystemJob(
            id="report_no_plan_api_activity",
            func=no_plan_api_activity_report,
            trigger=CronTrigger(hour=0, minute=5, timezone=ZoneInfo("UTC")),
            enabled=no_plan_report_enabled(),
            max_instances=1,
            after_start=True,
            keep_if_unchanged=True,
        ),
    ]


def no_plan_api_activity_report():
    """Post the daily report of API activity by accounts without a plan."""
    return run_on_scheduler_loop(
        report_no_plan_api_activity(), timeout=SCHEDULER_OPERATION_TIMEOUT_SECONDS
    )
