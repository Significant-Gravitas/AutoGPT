"""``execution_schedules_exist`` tells a deleted schedule from one Home can't
read (#17360): only an absent job, or one that is not the asker's schedule of
that workflow, answers False."""

import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from apscheduler.schedulers.background import BackgroundScheduler
from sqlalchemy import create_engine

from backend.executor import scheduler as scheduler_module
from backend.executor.jobstore import (
    READ_TIMEOUT,
    BoundedCheckoutPool,
    ResilientSQLAlchemyJobStore,
)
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

    assert scheduler.execution_schedules_exist([("job-1", "graph-1")], USER) == [True]


def test_a_paused_schedule_exists(scheduler: Scheduler):
    add_graph_job(scheduler)
    scheduler.scheduler.pause_job("job-1", jobstore=STORE)

    assert scheduler.execution_schedules_exist([("job-1", "graph-1")], USER) == [True]


def test_a_replacement_is_not_the_old_workflows_paused_job(scheduler: Scheduler):
    add_graph_job(scheduler)
    scheduler.scheduler.pause_job("job-1", jobstore=STORE)

    assert scheduler.execution_schedules_exist(
        [("job-1", "old-graph"), ("job-1", "graph-1")], USER
    ) == [False, True]
    assert scheduler.execution_schedules_exist([("job-1", "old-graph")], "other") == [
        False
    ]


def test_a_deleted_schedule_does_not_exist(scheduler: Scheduler):
    assert scheduler.execution_schedules_exist([("job-1", "graph-1")], USER) == [False]


def test_answers_come_back_in_the_order_asked(scheduler: Scheduler):
    add_graph_job(scheduler, job_id="job-2")
    add_graph_job(scheduler, job_id="job-4")

    assert scheduler.execution_schedules_exist(
        [
            ("job-4", "graph-1"),
            ("job-3", "graph-1"),
            ("job-2", "graph-1"),
            ("job-1", "graph-1"),
        ],
        USER,
    ) == [True, False, True, False]


def test_no_schedules_need_no_read(scheduler: Scheduler):
    assert scheduler.execution_schedules_exist([], USER) == []


def test_a_schedule_whose_data_no_longer_parses_is_unknown(scheduler: Scheduler):
    add_graph_job(scheduler, kwargs={"kind": "graph", "user_id": USER})

    assert scheduler.execution_schedules_exist([("job-1", "graph-1")], USER) == [None]


def test_a_schedule_whose_row_cannot_be_restored_is_unknown(tmp_path: Path):
    """The production store can't unpickle the row; Home keeps it instead of
    failing the other answers, and the read leaves the row unparked."""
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

        assert scheduler.execution_schedules_exist(
            [("job-1", "graph-1"), ("job-2", "graph-1")], USER
        ) == [None, False]
        with store.engine.begin() as conn:
            next_run_time = conn.execute(
                store.jobs_t.select().where(store.jobs_t.c.id == "job-1")
            ).one()
        assert next_run_time.next_run_time is not None
    finally:
        aps.shutdown(wait=False)


def test_another_accounts_job_under_the_id_reads_as_absent(scheduler: Scheduler):
    """The asking account's schedule is gone either way; answering unknown
    for a key another account now holds, but False for a vacant one, would
    tell the caller that the key is taken."""
    add_graph_job(scheduler)

    assert scheduler.execution_schedules_exist([("job-1", "graph-1")], "user-2") == [
        False
    ]
    assert scheduler.execution_schedules_exist(
        [("job-1", "graph-1")], "user-2"
    ) == scheduler.execution_schedules_exist([("job-9", "graph-1")], "user-2")


def test_another_accounts_unparseable_job_is_still_unknown(scheduler: Scheduler):
    """Only a job that can't be read stays unknown, whoever it belongs to."""
    add_graph_job(scheduler, kwargs={"kind": "graph", "user_id": "user-2"})

    assert scheduler.execution_schedules_exist([("job-1", "graph-1")], USER) == [None]


def test_a_busy_connection_pool_answers_unknown_without_waiting_it_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Every pooled connection is taken: the check gives up after Home's read
    timeout, not the pool's own 30 seconds, and keeps every row."""
    engine = create_engine(
        f"sqlite:///{tmp_path}/jobs.sqlite",
        poolclass=BoundedCheckoutPool,
        pool_size=1,
        max_overflow=0,
    )
    store = ResilientSQLAlchemyJobStore(engine=engine)
    aps = BackgroundScheduler()
    aps.add_jobstore(store, STORE)
    aps.start(paused=True)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.scheduler = aps
    monkeypatch.setattr(config, "schedule_read_timeout_seconds", 0.2)
    try:
        add_graph_job(scheduler)
        with engine.connect():
            started = time.monotonic()
            answers = scheduler.execution_schedules_exist(
                [("job-1", "graph-1"), ("job-2", "graph-1")], USER
            )
            waited = time.monotonic() - started

        assert answers == [None, None]
        assert waited < 5
        # A free connection again: the next check answers.
        assert scheduler.execution_schedules_exist([("job-1", "graph-1")], USER) == [
            True
        ]
    finally:
        aps.shutdown(wait=False)
        engine.dispose()


def test_every_schedule_is_read_in_one_bounded_statement(
    scheduler: Scheduler, monkeypatch: pytest.MonkeyPatch
):
    add_graph_job(scheduler)
    original = scheduler_module.stored_jobs
    previous = READ_TIMEOUT.get()
    reads: list[list[str]] = []

    def check_timeout(store, job_ids):
        assert READ_TIMEOUT.get() == config.schedule_read_timeout_seconds
        reads.append(list(job_ids))
        return original(store, job_ids)

    monkeypatch.setattr(scheduler_module, "stored_jobs", check_timeout)
    assert scheduler.execution_schedules_exist(
        [("job-1", "graph-1"), ("missing", "graph-1"), ("job-1", "old-graph")], USER
    ) == [True, False, False]
    assert reads == [["job-1", "missing"]]
    assert READ_TIMEOUT.get() == previous
