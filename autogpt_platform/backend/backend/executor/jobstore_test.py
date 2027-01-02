import logging
import os
import pickle
import re
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from enum import Enum
from unittest.mock import MagicMock, patch

import pytest
from apscheduler.jobstores.memory import MemoryJobStore
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.util import datetime_to_utc_timestamp
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from backend.executor.jobstore import (
    BoundedCheckoutPool,
    ResilientSQLAlchemyJobStore,
    UnreadableJobError,
    limited_reads,
    stored_job,
    stored_jobs,
    write_job_if_unchanged,
)
from backend.executor.jobstore_backfill import _strip_enums
from backend.executor.scheduler import Jobstores, Scheduler, _extract_schema_from_url

_SCHEDULER_PATH = "backend.executor.scheduler"


class _RemovedEnum(Enum):
    GONE = "gone"


# Pickled while GONE exists, then the class is rebound without it — the exact
# shape of SENTRY-1392, where a deploy dropped a NotificationType member.
POISONED_STATE = pickle.dumps(
    {"kwargs": {"x": _RemovedEnum.GONE}}, pickle.HIGHEST_PROTOCOL
)


class _RemovedEnum(Enum):  # noqa: F811 - deliberate rebind, drops GONE
    KEPT = "kept"


def noop():
    pass


def test_poison_reproduces_the_production_error():
    """The poison must fail the way production did — on the missing enum member,
    not merely as invalid bytes. Which exception carries that is the
    interpreter's business: 3.11.2 reduces a plain Enum member by NAME and
    raises AttributeError, every later build reduces by value and raises
    ValueError, so pinning one wording fails on the other."""
    with pytest.raises((ValueError, AttributeError)) as caught:
        pickle.loads(POISONED_STATE)

    assert "GONE" in str(caught.value) or "gone" in str(caught.value)


def test_unrestorable_job_is_parked_not_deleted():
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="good")
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        _poison(store, "poisoned")

        jobs = store._get_jobs()

        assert [j.id for j in jobs] == ["good"]
        # The row survives — this is the whole point of the fix.
        assert _ids(store) == {"good", "poisoned"}
        assert _next_run_time(store, "poisoned") is None
        assert _next_run_time(store, "good") is not None


def test_one_job_lookup_tells_an_unrestorable_row_from_an_absent_one():
    """A row that cannot restore raises ``UnreadableJobError``, never
    ``JobLookupError``, which ``get_job`` answers None for: a caller removing
    or reconciling a schedule would read that None as "already gone". The row
    is kept, and a paused job still restores."""
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="paused")
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        scheduler.pause_job("paused")
        _poison(store, "poisoned")

        with pytest.raises(UnreadableJobError):
            store.lookup_job("poisoned")
        with pytest.raises(UnreadableJobError):
            scheduler.get_job("poisoned")
        assert store.lookup_job("absent") is None
        assert scheduler.get_job("absent") is None
        assert scheduler.get_job("paused") is not None
        assert _ids(store) == {"paused", "poisoned"}


def test_one_job_lookup_propagates_a_database_error():
    """Only the restore is answered for: a read that fails is not a bad row."""
    with _store() as (store, _scheduler):
        real_engine = store.engine
        try:
            store.engine = _DeadEngine()

            with pytest.raises(OperationalError):
                store.lookup_job("poisoned")
        finally:
            # The teardown disposes what it opened; _DeadEngine cannot.
            store.engine = real_engine


class _DeadEngine:
    """An engine whose read fails, to tell a database error from a bad row."""

    def begin(self):
        raise OperationalError("SELECT job_state", {}, Exception("database is gone"))

    def connect(self):
        raise OperationalError("SELECT job_state", {}, Exception("database is gone"))

    def dispose(self):
        pass


def test_a_batch_read_answers_for_each_job_and_writes_nothing():
    """Home checks many schedules in one read: an absent id is left out, an
    unrestorable row maps to None and stays unparked, and a paused job
    stays paused."""
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="good")
        scheduler.add_job(noop, "interval", seconds=3600, id="paused")
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        scheduler.pause_job("paused")
        _poison(store, "poisoned")

        jobs = stored_jobs(store, ["good", "paused", "poisoned", "absent"])

        assert sorted(jobs) == ["good", "paused", "poisoned"]
        assert jobs["good"] is not None and jobs["good"].id == "good"
        assert jobs["paused"] is not None and jobs["paused"].next_run_time is None
        assert jobs["poisoned"] is None
        assert _next_run_time(store, "poisoned") is not None
        assert _next_run_time(store, "paused") is None
        assert stored_jobs(store, []) == {}


def test_a_bounded_read_waits_for_a_pooled_connection_no_longer_than_its_limit():
    """The database limits start once a connection is held; on a busy
    ``BoundedCheckoutPool`` the checkout of a read that bounds it gives up
    after ``READ_TIMEOUT`` with SQLAlchemy's pool timeout, not the pool's
    own."""
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    engine = create_engine(
        f"sqlite:///{path}",
        poolclass=BoundedCheckoutPool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=30,
    )
    store = ResilientSQLAlchemyJobStore(engine=engine)
    scheduler = BackgroundScheduler()
    scheduler.add_jobstore(store, "default")
    scheduler.start(paused=True)
    try:
        scheduler.add_job(noop, "interval", seconds=3600, id="job")
        with engine.connect():
            started = time.monotonic()
            with (
                limited_reads(0.2, bound_checkout=True),
                pytest.raises(PoolTimeoutError),
            ):
                stored_jobs(store, ["job"])
            assert time.monotonic() - started < 5
            # Only the limited read's checkout is bounded.
            assert engine.pool.timeout() == 30
        with limited_reads(0.2, bound_checkout=True):
            assert sorted(stored_jobs(store, ["job"])) == ["job"]
    finally:
        scheduler.shutdown(wait=False)
        engine.dispose()
        os.unlink(path)


def test_a_limited_read_that_does_not_bound_its_checkout_waits_as_configured():
    """A limited read that must finish, like the skipped-runs notice's, waits
    for a connection as long as the pool is configured to, not its own
    ``READ_TIMEOUT``, and a bounded read nested in it is unbounded again."""
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    engine = create_engine(
        f"sqlite:///{path}",
        poolclass=BoundedCheckoutPool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=1,
    )
    store = ResilientSQLAlchemyJobStore(engine=engine)
    scheduler = BackgroundScheduler()
    scheduler.add_jobstore(store, "default")
    scheduler.start(paused=True)
    try:
        scheduler.add_job(noop, "interval", seconds=3600, id="job")
        with engine.connect():
            for outer in (False, True):
                started = time.monotonic()
                with (
                    limited_reads(30, bound_checkout=outer),
                    limited_reads(0.05),
                    pytest.raises(PoolTimeoutError),
                ):
                    stored_job(store, "job")
                # The pool's 1 s, not the read's 0.05 s.
                assert time.monotonic() - started >= 0.9
    finally:
        scheduler.shutdown(wait=False)
        engine.dispose()
        os.unlink(path)


def test_a_bounded_pool_keeps_its_own_timeout_outside_limited_reads():
    """Writes, listings and a pool rebuilt by ``dispose`` keep the configured
    checkout wait; a limited read never shortens it for them."""
    pool = BoundedCheckoutPool(lambda: None, pool_size=1, max_overflow=0, timeout=30)

    assert pool.timeout() == 30
    with limited_reads(0.2):
        assert pool.timeout() == 30
    assert pool.recreate().timeout() == 30


def test_active_jobs_read_parks_the_row_then_stops_unpickling_it():
    """The ``next_run_time IS NOT NULL`` listing path meets a poisoned row
    first, because parking is what makes that column NULL."""
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="good")
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        _poison(store, "poisoned")
        active = store.jobs_t.c.next_run_time.isnot(None)

        assert [j.id for j in store._get_jobs(active)] == ["good"]
        assert _ids(store) == {"good", "poisoned"}
        assert _next_run_time(store, "poisoned") is None

        with patch.object(
            store, "_reconstitute_job", wraps=store._reconstitute_job
        ) as restore:
            assert [j.id for j in store._get_jobs(active)] == ["good"]
        # The filter now excludes the parked row in SQL, so the second read
        # never fetches it — one restore, for "good".
        assert restore.call_count == 1


def test_scheduler_listing_path_parks_an_unrestorable_schedule():
    """The seam between the two fixes: the listing read is filtered at the SQL
    level (#14439) and must still park rather than delete (#14218), so the
    jobstore behind it has to be the resilient one."""
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        _poison(store, "poisoned")

        with _scheduler_wired_to(store) as sched:
            assert (
                sched._execution_jobstore
                is sched._persistent_jobstores[Jobstores.EXECUTION.value]
            )
            assert sched.get_execution_schedules() == []

        assert _ids(store) == {"poisoned"}
        assert _next_run_time(store, "poisoned") is None
        # Parked by that very read, through this instance — not a second one
        # the operator surface would be reporting on separately.
        assert store._parked_ids == {"poisoned"}
        assert sched.get_parked_jobs()[Jobstores.EXECUTION.value] == ["poisoned"]


def test_manual_repair_can_pause_before_a_listing_resumes_the_job():
    """The explicit repair path can normalize both copies to paused before
    any automatic listing restores the serialized next run."""
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        healthy_state = _job_state(store, "poisoned")
        _poison(store, "poisoned")
        store._get_jobs()
        assert store.get_parked_job_ids() == ["poisoned"]

        # Repair rewrites job_state and leaves its next_run_time untouched,
        # which is exactly what jobstore_backfill does.
        _set_job_state(store, "poisoned", healthy_state)
        assert store.get_parked_job_ids() == []
        assert _next_run_time(store, "poisoned") is None

        assert store.reconcile_repaired_jobs() == ["poisoned"]

        # Now an ordinary paused job: both copies agree, so resume revives it.
        assert store._get_jobs()[0].next_run_time is None
        scheduler.resume_job("poisoned")
        assert _next_run_time(store, "poisoned") is not None
        assert [j.id for j in store.get_due_jobs(_utc(2**31 - 1))] == ["poisoned"]


def test_reconcile_leaves_a_user_paused_job_alone():
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="paused")
        scheduler.pause_job("paused")

        assert store.reconcile_repaired_jobs() == []
        assert _next_run_time(store, "paused") is None


@pytest.mark.parametrize("prefix", [None, "ordinary_"])
def test_listing_unparks_a_restorable_job_once(caplog, prefix):
    with _store() as (store, scheduler):
        job_id = "ordinary_job"
        job = scheduler.add_job(
            noop,
            "interval",
            seconds=60,
            id=job_id,
            next_run_time=datetime.now(timezone.utc) - timedelta(minutes=2),
        )
        healthy = _job_state(store, job_id)
        _poison(store, job_id)
        store.get_all_jobs()
        _set_job_state(store, job_id, healthy)
        caplog.clear()
        conditions = (store.jobs_t.c.id.startswith(prefix),) if prefix else ()

        with caplog.at_level(logging.INFO):
            assert [j.id for j in store._get_jobs(*conditions)] == [job_id]
            store._get_jobs(*conditions)

        assert _next_run_time(store, job_id) == datetime_to_utc_timestamp(
            job.next_run_time
        )
        assert _job_state(store, job_id) == healthy
        assert store._parked_ids == set()
        assert caplog.text.count('Resuming restored job "ordinary_job"') == 1
        assert [j.id for j in store.get_due_jobs(datetime.now(timezone.utc))] == [
            job_id
        ]


def test_listing_does_not_unpark_a_user_paused_job():
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=60, id="paused")
        scheduler.pause_job("paused")
        healthy = _job_state(store, "paused")

        [job] = store.get_all_jobs()

        assert job.next_run_time is None
        assert _next_run_time(store, "paused") is None
        assert _job_state(store, "paused") == healthy


@pytest.mark.parametrize("changed", ["job_state", "next_run_time"])
def test_listing_does_not_unpark_a_row_changed_since_the_scan(changed):
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=60, id="parked")
        healthy = _job_state(store, "parked")
        _poison(store, "parked")
        store.get_all_jobs()
        _set_job_state(store, "parked", healthy)
        restore = store._reconstitute_job
        state = pickle.loads(healthy)
        state["next_run_time"] = None
        paused_state = pickle.dumps(state, store.pickle_protocol)

        def change_midway(job_state):
            values = (
                {"job_state": paused_state}
                if changed == "job_state"
                else {"next_run_time": 1.0}
            )
            with store.engine.begin() as connection:
                connection.execute(
                    store.jobs_t.update()
                    .where(store.jobs_t.c.id == "parked")
                    .values(**values)
                )
            return restore(job_state)

        with patch.object(store, "_reconstitute_job", side_effect=change_midway):
            store.get_all_jobs()

        assert _next_run_time(store, "parked") == (
            None if changed == "job_state" else 1.0
        )
        assert _job_state(store, "parked") == (
            paused_state if changed == "job_state" else healthy
        )


def test_reconcile_leaves_a_still_broken_job_parked():
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        _poison(store, "poisoned")
        store._get_jobs()

        assert store.reconcile_repaired_jobs() == []
        assert store.get_parked_job_ids() == ["poisoned"]


def test_reconcile_walks_past_its_batch_size():
    """Batching bounds the transaction, not the work: every stranded row must
    still be reached, which a plain cap would not do."""
    with _store() as (store, scheduler):
        healthy = {}
        for i in range(7):
            scheduler.add_job(noop, "interval", seconds=3600, id=f"j{i}")
            healthy[f"j{i}"] = _job_state(store, f"j{i}")
            _poison(store, f"j{i}")
        store._get_jobs()
        for job_id, state in healthy.items():
            _set_job_state(store, job_id, state)

        healed = store.reconcile_repaired_jobs(batch_size=2)

        assert sorted(healed) == [f"j{i}" for i in range(7)]
        assert all(_next_run_time(store, f"j{i}") is None for i in range(7))
        assert store.reconcile_repaired_jobs(batch_size=2) == []


def test_a_row_repaired_under_the_scan_is_not_parked():
    """Parking must not undo a repair that landed after the row was read."""
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        healthy_state = _job_state(store, "poisoned")
        _poison(store, "poisoned")

        def _repair_midway(job_state):
            _set_job_state(store, "poisoned", healthy_state)
            raise ValueError("still poisoned as far as this scan knows")

        with patch.object(store, "_reconstitute_job", side_effect=_repair_midway):
            store._get_jobs()

        # The repair survives: the row is runnable, not re-parked.
        assert _next_run_time(store, "poisoned") is not None
        assert store.get_parked_job_ids() == []


def test_reconcile_leaves_a_row_that_changed_under_the_scan_alone():
    """A resume landing mid-reconcile must not be reverted to paused."""
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        healthy_state = _job_state(store, "poisoned")
        _poison(store, "poisoned")
        store._get_jobs()
        _set_job_state(store, "poisoned", healthy_state)

        real = store._reconstitute_job

        def _resume_midway(job_state):
            with store.engine.begin() as conn:
                conn.execute(
                    store.jobs_t.update()
                    .where(store.jobs_t.c.id == "poisoned")
                    .values(next_run_time=1.0)
                )
            return real(job_state)

        with patch.object(store, "_reconstitute_job", side_effect=_resume_midway):
            assert store.reconcile_repaired_jobs() == []

        assert _next_run_time(store, "poisoned") == 1.0


def test_parked_scan_limit_bounds_the_rows_read():
    with _store() as (store, scheduler):
        for i in range(5):
            scheduler.add_job(noop, "interval", seconds=3600, id=f"j{i}")
            _poison(store, f"j{i}")
        store._get_jobs()

        assert len(store.get_parked_job_ids()) == 5
        assert len(store.get_parked_job_ids(limit=2)) == 2


@pytest.mark.parametrize("filtered", [False, True], ids=["all", "active_only"])
def test_upstream_jobstore_would_have_deleted_the_row(filtered: bool):
    """Control: pins the upstream behaviour this subclass exists to prevent, on
    both reads — including the active-only one the listing path now issues."""
    from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore

    with _store(cls=SQLAlchemyJobStore) as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        _poison(store, "poisoned")

        conditions = (store.jobs_t.c.next_run_time.isnot(None),) if filtered else ()
        store._get_jobs(*conditions)

        assert _ids(store) == set()


def test_parked_job_is_never_returned_as_due():
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=1, id="poisoned")
        _poison(store, "poisoned")
        store._get_jobs()

        far_future = _utc(2**31 - 1)
        assert store.get_due_jobs(far_future) == []
        assert _ids(store) == {"poisoned"}


def test_get_parked_job_ids_ignores_a_healthy_paused_job():
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="paused")
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        scheduler.pause_job("paused")
        _poison(store, "poisoned")
        store._get_jobs()

        # A paused job also has next_run_time NULL, so only the restore
        # attempt separates it from a parked one.
        assert store.get_parked_job_ids() == ["poisoned"]


def test_repeated_loads_report_each_bad_job_once():
    with _store() as (store, scheduler):
        scheduler.add_job(noop, "interval", seconds=3600, id="poisoned")
        _poison(store, "poisoned")

        store._get_jobs()
        store._get_jobs()

        assert store._parked_ids == {"poisoned"}


def test_strip_enums_recurses_through_containers():
    class Provider(str, Enum):
        GITHUB = "github"

    stripped = _strip_enums(
        {"creds": {"a": {"provider": Provider.GITHUB}}, "list": [Provider.GITHUB]}
    )

    assert stripped == {"creds": {"a": {"provider": "github"}}, "list": ["github"]}
    assert not isinstance(stripped["list"][0], Enum)


def test_strip_enums_leaves_plain_values_alone():
    payload = {"user_id": "u1", "graph_version": 3, "cron": "0 * * * *"}
    assert _strip_enums(payload) == payload


def test_a_held_wake_is_one_job_per_chat_and_runs_after_its_scheduler_is_lost():
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    url = f"sqlite:///{path}"
    wake = MagicMock()
    ran = threading.Event()
    try:
        lost = _production_like(url)
        lost.start(paused=True)
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.scheduler = lost
        scheduler.schedule_held_wake("user-1", "chat-1", 0.05)
        scheduler.schedule_held_wake("user-1", "chat-1", 0.05)
        assert [job.id for job in lost.get_jobs()] == ["held_wake_chat-1"]
        lost.shutdown(wait=False)
        time.sleep(0.3)

        with (
            patch("backend.copilot.gate.held.wake", wake),
            patch(f"{_SCHEDULER_PATH}.run_async", side_effect=lambda _: ran.set()),
        ):
            restarted = _production_like(url)
            restarted.start()
            try:
                assert ran.wait(5)
            finally:
                restarted.shutdown(wait=False)
        wake.assert_called_once_with("user-1", "chat-1")
    finally:
        os.unlink(path)


def _postgres_url() -> str | None:
    """The test database's SQLAlchemy URL, as the scheduler builds it, when
    the run has a PostgreSQL one."""
    direct = os.getenv("DIRECT_URL") or ""
    if not direct.startswith("postgresql"):
        return None
    return _extract_schema_from_url(direct)[1]


@pytest.mark.skipif(_postgres_url() is None, reason="needs the PostgreSQL test DB")
def test_a_compare_and_set_write_gives_up_on_a_row_another_transaction_holds():
    """Its caller holds the process's jobstore lock, which every pause,
    resume, edit and tick there waits on: on PostgreSQL the write fails once
    it has waited its timeout for a row another transaction keeps, instead
    of keeping that lock for as long as the other does."""
    name = f"apscheduler_jobs_cas_{os.getpid()}"
    store = ResilientSQLAlchemyJobStore(url=_postgres_url(), tablename=name)
    apscheduler = BackgroundScheduler()
    apscheduler.add_jobstore(store, "cas")
    apscheduler.start(paused=True)
    locker = store.engine.connect()
    try:
        apscheduler.add_job(noop, "interval", hours=1, id="a", jobstore="cas")
        found = stored_job(store, "a")
        assert found is not None
        job, read = found
        hold = locker.begin()
        locker.execute(text(f"SELECT id FROM {name} WHERE id = 'a' FOR UPDATE")).all()
        raised: list[BaseException] = []

        def write() -> None:
            try:
                write_job_if_unchanged(store, job, read, timeout=0.2)
            except BaseException as exc:
                raised.append(exc)

        writer = threading.Thread(target=write)
        writer.start()
        writer.join(timeout=10)
        assert not writer.is_alive(), "the write waited on the row"
        [error] = raised
        assert isinstance(error, OperationalError)
        assert re.search("(lock|statement) timeout", str(error))
        hold.rollback()
    finally:
        locker.close()
        apscheduler.remove_jobstore("cas", shutdown=False)
        apscheduler.shutdown(wait=False)
        store.jobs_t.drop(store.engine, checkfirst=True)
        store.engine.dispose()


@pytest.mark.skipif(_postgres_url() is None, reason="needs the PostgreSQL test DB")
def test_a_limited_read_gives_up_on_a_table_another_transaction_locks():
    """A skipped-runs notice's write reads the job twice while it holds the
    process's jobstore lock, which every pause, resume, edit and tick there
    waits on. Within ``limited_reads`` each read fails once it has waited
    its timeout on PostgreSQL, instead of keeping that lock for as long as
    the other transaction does."""
    name = f"apscheduler_jobs_read_{os.getpid()}"
    store = ResilientSQLAlchemyJobStore(url=_postgres_url(), tablename=name)
    apscheduler = BackgroundScheduler()
    apscheduler.add_jobstore(store, "reads")
    apscheduler.start(paused=True)
    locker = store.engine.connect()
    try:
        apscheduler.add_job(noop, "interval", hours=1, id="a", jobstore="reads")
        hold = locker.begin()
        locker.execute(text(f"LOCK TABLE {name} IN ACCESS EXCLUSIVE MODE"))
        raised: dict[str, BaseException] = {}

        def read(what: str, call: Callable[[], object]) -> None:
            try:
                with limited_reads(0.2):
                    call()
            except BaseException as exc:
                raised[what] = exc

        readers = [
            threading.Thread(target=read, args=(what, call))
            for what, call in (
                ("lookup_job", lambda: store.lookup_job("a")),
                ("stored_job", lambda: stored_job(store, "a")),
            )
        ]
        for reader in readers:
            reader.start()
        for reader in readers:
            reader.join(timeout=10)
        assert not any(reader.is_alive() for reader in readers), "a read waited"
        assert sorted(raised) == ["lookup_job", "stored_job"]
        for error in raised.values():
            assert isinstance(error, OperationalError)
            assert re.search("(lock|statement) timeout", str(error))
        hold.rollback()
    finally:
        locker.close()
        apscheduler.remove_jobstore("reads", shutdown=False)
        apscheduler.shutdown(wait=False)
        store.jobs_t.drop(store.engine, checkfirst=True)
        store.engine.dispose()


def _production_like(url: str) -> BackgroundScheduler:
    return BackgroundScheduler(
        jobstores={
            Jobstores.EXECUTION.value: ResilientSQLAlchemyJobStore(url=url),
            Jobstores.WEEKLY_NOTIFICATIONS.value: MemoryJobStore(),
        },
        job_defaults={"coalesce": True, "misfire_grace_time": None},
    )


@contextmanager
def _store(cls=ResilientSQLAlchemyJobStore):
    fd, path = tempfile.mkstemp(suffix=".sqlite")
    os.close(fd)
    store = cls(url=f"sqlite:///{path}")
    scheduler = BackgroundScheduler()
    scheduler.add_jobstore(store, "default")
    scheduler.start(paused=True)
    try:
        yield store, scheduler
    finally:
        scheduler.shutdown(wait=False)
        os.unlink(path)


@contextmanager
def _scheduler_wired_to(store):
    """Run ``Scheduler.run_service`` far enough to wire *store* in as the
    EXECUTION jobstore, with every other dependency stubbed out."""
    spare = MagicMock(get_parked_job_ids=MagicMock(return_value=[]))
    with (
        patch(
            f"{_SCHEDULER_PATH}.StopSafeBackgroundScheduler", return_value=MagicMock()
        ),
        patch(f"{_SCHEDULER_PATH}.load_dotenv"),
        patch(f"{_SCHEDULER_PATH}.asyncio.new_event_loop", return_value=MagicMock()),
        patch(f"{_SCHEDULER_PATH}.threading.Thread", return_value=MagicMock()),
        patch(f"{_SCHEDULER_PATH}.create_engine", return_value=MagicMock()),
        patch(
            f"{_SCHEDULER_PATH}.ResilientSQLAlchemyJobStore",
            side_effect=[store, spare],
        ),
        patch(f"{_SCHEDULER_PATH}.MemoryJobStore", return_value=MagicMock()),
        patch(
            f"{_SCHEDULER_PATH}._extract_schema_from_url",
            return_value=("public", "sqlite://"),
        ),
        patch(f"{_SCHEDULER_PATH}.ensure_embeddings_coverage"),
        patch("backend.util.service.AppService.run_service"),
    ):
        sched = Scheduler(register_system_tasks=False)
        sched.run_service()
        sched._invalidate_jobs_cache()
        yield sched


def _job_state(store, job_id: str):
    with store.engine.begin() as conn:
        return conn.execute(
            select(store.jobs_t.c.job_state).where(store.jobs_t.c.id == job_id)
        ).scalar()


def _set_job_state(store, job_id: str, job_state) -> None:
    with store.engine.begin() as conn:
        conn.execute(
            store.jobs_t.update()
            .where(store.jobs_t.c.id == job_id)
            .values(job_state=job_state)
        )


def _poison(store, job_id: str) -> None:
    with store.engine.begin() as conn:
        conn.execute(
            store.jobs_t.update()
            .where(store.jobs_t.c.id == job_id)
            .values(job_state=POISONED_STATE)
        )


def _ids(store) -> set[str]:
    with store.engine.begin() as conn:
        return {r.id for r in conn.execute(select(store.jobs_t.c.id))}


def _next_run_time(store, job_id: str):
    with store.engine.begin() as conn:
        return conn.execute(
            select(store.jobs_t.c.next_run_time).where(store.jobs_t.c.id == job_id)
        ).scalar()


def _utc(timestamp: float):
    from datetime import datetime, timezone

    return datetime.fromtimestamp(timestamp, tz=timezone.utc)
