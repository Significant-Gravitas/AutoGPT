"""``execution_schedule_exists`` tells a deleted schedule from one Home can't
read (#17360): only an absent or replaced job answers False."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from apscheduler.schedulers.background import BackgroundScheduler

from backend.executor.jobstore import READ_TIMEOUT, ResilientSQLAlchemyJobStore
from backend.executor.scheduler import Scheduler, config
from backend.executor.scheduler_jobstore_test_helpers import (
    STORE,
    USER,
    add_graph_job,
    sqlite_scheduler,
)


@pytest.fixture
def scheduler(tmp_path: Path) -> Iterator[Scheduler]:
    with sqlite_scheduler(tmp_path) as scheduler:
        yield scheduler


def test_a_stored_schedule_exists(scheduler: Scheduler):
    # Stored with no organization, as a legacy schedule is: the org-scoped
    # point read would reject it, but it still exists.
    add_graph_job(scheduler)

    assert scheduler.execution_schedule_exists("job-1", USER) is True


def test_a_paused_schedule_exists(scheduler: Scheduler):
    add_graph_job(scheduler)
    scheduler.scheduler.pause_job("job-1", jobstore=STORE)

    assert scheduler.execution_schedule_exists("job-1", USER) is True


def test_a_replacement_is_not_the_old_workflows_paused_job(scheduler: Scheduler):
    add_graph_job(scheduler)
    scheduler.scheduler.pause_job("job-1", jobstore=STORE)

    assert scheduler.execution_schedule_exists("job-1", USER, "old-graph") is False
    assert scheduler.execution_schedule_exists("job-1", USER, "graph-1") is True
    assert scheduler.execution_schedule_exists("job-1", "other", "old-graph") is None


def test_a_deleted_schedule_does_not_exist(scheduler: Scheduler):
    assert scheduler.execution_schedule_exists("job-1", USER) is False


def test_a_schedule_whose_data_no_longer_parses_is_unknown(scheduler: Scheduler):
    add_graph_job(scheduler, kwargs={"kind": "graph", "user_id": USER})

    assert scheduler.execution_schedule_exists("job-1", USER) is None


def test_a_schedule_whose_row_cannot_be_restored_is_unknown(tmp_path: Path):
    """The production store raises for a row it can't unpickle; Home keeps
    the row instead of failing the lookup."""
    store = ResilientSQLAlchemyJobStore(url=f"sqlite:///{tmp_path}/jobs.sqlite")
    aps = BackgroundScheduler()
    aps.add_jobstore(store, STORE)
    aps.start(paused=True)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.scheduler = aps
    try:
        add_graph_job(scheduler)
        with store.engine.begin() as conn:
            conn.execute(
                store.jobs_t.update()
                .where(store.jobs_t.c.id == "job-1")
                .values(job_state=b"not a pickle")
            )

        assert scheduler.execution_schedule_exists("job-1", USER) is None
        assert scheduler.execution_schedule_exists("job-2", USER) is False
    finally:
        aps.shutdown(wait=False)


def test_another_users_schedule_is_unknown(scheduler: Scheduler):
    add_graph_job(scheduler)

    assert scheduler.execution_schedule_exists("job-1", "user-2") is None


def test_home_bounds_the_read_while_the_scheduler_lock_is_held(
    scheduler: Scheduler, monkeypatch: pytest.MonkeyPatch
):
    original = scheduler.scheduler.get_job
    previous = READ_TIMEOUT.get()

    def check_timeout(*args, **kwargs):
        assert READ_TIMEOUT.get() == config.schedule_read_timeout_seconds
        return original(*args, **kwargs)

    monkeypatch.setattr(scheduler.scheduler, "get_job", check_timeout)
    assert scheduler.execution_schedule_exists("missing", USER) is False
    assert READ_TIMEOUT.get() == previous
