"""The scheduler's side of the expert idle sweep: it is registered as a
per-minute system job that never overlaps itself, and a missing scheduler, a
timeout or a failing sweep never raises out of the job. What the sweep decides
is ``idle_runs_test.py``."""

from __future__ import annotations

import concurrent.futures
from datetime import UTC
from unittest.mock import MagicMock, patch

import pytest
from apscheduler.jobstores.memory import MemoryJobStore
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.interval import IntervalTrigger

from backend.executor import scheduler as sm

_MEMORY = sm.Jobstores.MEMORY_CRON_RECONCILE.value


@pytest.fixture
def service():
    apscheduler = BackgroundScheduler(
        jobstores={_MEMORY: MemoryJobStore()}, timezone=UTC
    )
    apscheduler.start(paused=True)
    svc = sm.Scheduler(register_system_tasks=False)
    svc.scheduler = apscheduler
    try:
        yield svc
    finally:
        apscheduler.shutdown(wait=True)


def test_the_idle_sweep_is_registered_every_minute_without_overlap(service):
    service._register_idle_instructions_sweep()

    job = service.scheduler.get_job(sm.IDLE_SWEEP_JOB_ID, jobstore=_MEMORY)
    assert job is not None
    assert job.func is sm.run_idle_instructions_job
    assert isinstance(job.trigger, IntervalTrigger)
    assert job.trigger.interval.total_seconds() == sm.IDLE_SWEEP_INTERVAL_SECONDS
    assert job.max_instances == 1
    assert job.coalesce is True


def test_registering_twice_leaves_one_job(service):
    service._register_idle_instructions_sweep()
    service._register_idle_instructions_sweep()

    jobs = service.scheduler.get_jobs(jobstore=_MEMORY)
    assert [j.id for j in jobs] == [sm.IDLE_SWEEP_JOB_ID]


def test_the_sweep_is_bounded_below_its_own_interval():
    assert sm.IDLE_SWEEP_TIMEOUT_SECONDS < sm.IDLE_SWEEP_INTERVAL_SECONDS


def test_the_job_does_nothing_without_a_running_scheduler():
    with (
        patch.object(sm, "_scheduler_instance", None),
        patch.object(sm, "run_async") as run_async,
    ):
        sm.run_idle_instructions_job()

    run_async.assert_not_called()


def test_the_job_runs_the_sweep_with_a_timeout_that_cancels_it():
    sweep = MagicMock(return_value="sweep-coroutine")
    with (
        patch.object(sm, "_scheduler_instance", MagicMock()),
        patch.object(sm, "run_idle_sweep", sweep),
        patch.object(sm, "run_async", return_value={"started": 1}) as run_async,
    ):
        sm.run_idle_instructions_job()

    run_async.assert_called_once_with(
        "sweep-coroutine",
        timeout=sm.IDLE_SWEEP_TIMEOUT_SECONDS,
        cancel_on_timeout=True,
    )


@pytest.mark.parametrize(
    "error", [concurrent.futures.TimeoutError(), RuntimeError("db down")]
)
def test_a_timed_out_or_failing_sweep_does_not_raise(error):
    with (
        patch.object(sm, "_scheduler_instance", MagicMock()),
        patch.object(sm, "run_idle_sweep", MagicMock(return_value="coro")),
        patch.object(sm, "run_async", side_effect=error),
    ):
        sm.run_idle_instructions_job()
