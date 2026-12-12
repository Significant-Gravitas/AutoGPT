"""The table of system jobs a scheduler start registers, as a snapshot: under
default settings, and with each setting that switches a job on or off, or moves
its first run, flipped. The jobstore persists each job under its id and its
function's import path, so a renamed id or a moved function is a change to
stored rows, and shows here as one."""

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest
from apscheduler.job import Job
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger
from pydantic_core import PydanticUndefined
from pytest_snapshot.plugin import Snapshot

from backend.data import api_activity
from backend.executor import scheduler as scheduler_module
from backend.executor.scheduler import Jobstores, Scheduler
from backend.util import platform_payment
from backend.util.settings import Config

FLIPPED_SETTINGS = (
    "auth_identity_orphan_sweep_enabled",
    "account_erasure_sweep_enabled",
    "scheduler_startup_embedding_backfill",
    "enable_platform_payment",
)
# The Config instances the job switches read; each setting is pinned and flipped on all.
_CONFIGS = (
    scheduler_module.config,
    api_activity.config,
    platform_payment.settings.config,
)
# A trigger built without a timezone takes the host's; pinned so the table reads
# the same on every machine, and named "<local>" in it.
_LOCAL_ZONE = ZoneInfo("Pacific/Kiritimati")


def test_the_system_job_table(monkeypatch, tmp_path, snapshot: Snapshot):
    _pin_settings_to_their_defaults(monkeypatch)
    default = _job_table(tmp_path / "default")
    lines = ["default settings:", *default.values()]
    for name in FLIPPED_SETTINGS:
        value = not getattr(scheduler_module.config, name)
        with monkeypatch.context() as flip:
            for config in _CONFIGS:
                flip.setattr(config, name, value)
            flipped = _job_table(tmp_path / name)
        lines.append(f"{name}={value}:")
        for job_id in sorted(default.keys() | flipped.keys()):
            if default.get(job_id) != flipped.get(job_id):
                lines += [f"- {default[job_id]}"] if job_id in default else []
                lines += [f"+ {flipped[job_id]}"] if job_id in flipped else []

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match("\n".join(lines) + "\n", "scheduler_system_jobs")


def test_a_scheduler_without_system_tasks_registers_none(tmp_path):
    assert _job_table(tmp_path, register_system_tasks=False) == {}


# Registration replaces by id, so a repeated id drops the earlier job silently.
def test_declared_system_job_ids_are_unique():
    ids = [
        job.id
        for job in scheduler_module.scheduler_system_jobs(scheduler_module.config)
    ]
    assert [job_id for job_id in ids if ids.count(job_id) > 1] == []


def _pin_settings_to_their_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, field in Config.model_fields.items():
        default = field.get_default(call_default_factory=True)
        if default is not PydanticUndefined:
            for config in _CONFIGS:
                monkeypatch.setattr(config, name, default)


def _job_table(directory, register_system_tasks: bool = True) -> dict[str, str]:
    """One JSON line per job a real start registered, by id. APScheduler starts
    paused on a SQLite jobstore, so nothing runs and no platform row is read."""
    directory.mkdir(parents=True, exist_ok=True)
    real_start = BackgroundScheduler.start

    def start_paused(self, *args, **kwargs):
        real_start(self, paused=True)

    service = Scheduler(register_system_tasks=register_system_tasks)
    started_at = datetime.now(timezone.utc)
    with (
        patch.object(
            Scheduler,
            "_jobstore_database",
            return_value=(None, f"sqlite:///{directory}/jobs.sqlite"),
        ),
        patch.object(Scheduler, "_start_schedule_index_backfill"),
        patch.object(BackgroundScheduler, "start", start_paused),
        patch.object(scheduler_module, "load_dotenv"),
        patch("apscheduler.triggers.cron.get_localzone", return_value=_LOCAL_ZONE),
        patch("apscheduler.triggers.interval.get_localzone", return_value=_LOCAL_ZONE),
        # Blocks forever serving RPC; the start-up work before it is under test.
        patch("backend.util.service.AppService.run_service"),
    ):
        service.run_service()
    registered_by = datetime.now(timezone.utc)
    try:
        return {
            job.id: json.dumps(
                _row(job, alias.value, started_at, registered_by), sort_keys=True
            )
            for alias in Jobstores
            for job in sorted(
                service.scheduler.get_jobs(jobstore=alias.value), key=lambda j: j.id
            )
        }
    finally:
        service.cleanup()


def _row(job: Job, jobstore: str, started_at: datetime, registered_by: datetime):
    zone = str(job.trigger.timezone)
    return {
        "id": job.id,
        "name": job.name,
        "func": job.func_ref,
        "args": list(job.args),
        "kwargs": job.kwargs,
        "trigger": f"{type(job.trigger).__name__} {job.trigger}",
        "timezone": "<local>" if zone == str(_LOCAL_ZONE) else zone,
        "jobstore": jobstore,
        "max_instances": job.max_instances,
        "coalesce": job.coalesce,
        "misfire_grace_time": job.misfire_grace_time,
        "first_run": _first_run(job, started_at, registered_by),
    }


def _first_run(job: Job, started_at: datetime, registered_by: datetime) -> str:
    """When the job first runs, relative to the start; a cron's is its schedule."""
    if job.next_run_time is None:
        return "paused"
    if not isinstance(job.trigger, IntervalTrigger):
        return "by schedule"
    if job.next_run_time >= started_at + job.trigger.interval - timedelta(seconds=1):
        return "one interval after start"
    if job.next_run_time <= registered_by:
        return "at start"
    return "other"
