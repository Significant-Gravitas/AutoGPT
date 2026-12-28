import logging
import pickle
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar

from apscheduler.job import Job
from apscheduler.jobstores.base import ConflictingIdError, JobLookupError
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.util import datetime_to_utc_timestamp
from sqlalchemy import Connection, Engine, and_, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import QueuePool

logger = logging.getLogger(__name__)

# Seconds a job write in this context may wait for a row another transaction
# holds, or run, on PostgreSQL: set around its own writes by a caller that
# must not be held by one (the memory cron reconcile,
# ``executor/scheduler.py``). The scheduler's other writes leave it unset.
WRITE_TIMEOUT: ContextVar[float | None] = ContextVar(
    "jobstore_write_timeout", default=None
)
# Seconds a job read in this context may wait for a lock another transaction
# holds, or run, on PostgreSQL: set by a caller that reads while it holds the
# process's jobstore lock and must not keep it for as long as a stalled read
# takes (the skipped-runs notice's writes, ``executor/scheduler.py``). Other
# reads leave it unset.
READ_TIMEOUT: ContextVar[float | None] = ContextVar(
    "jobstore_read_timeout", default=None
)


# Whether the limited reads of this context also bound their wait for a
# pooled connection (``limited_reads(..., bound_checkout=True)``). Only Home's
# schedule check sets it: the skipped-runs notice's reads must still finish on
# a busy pool, as they did before, or a release they owe can be lost.
_BOUNDED_CHECKOUT: ContextVar[bool] = ContextVar(
    "jobstore_bounded_checkout", default=False
)
# Seconds the connection checkout of a read that bounds it may wait for a free
# connection; set by ``_read`` around its checkout alone, and honored only by a
# ``BoundedCheckoutPool``.
_CHECKOUT_TIMEOUT: ContextVar[float | None] = ContextVar(
    "jobstore_checkout_timeout", default=None
)


class BoundedCheckoutPool(QueuePool):
    """A ``QueuePool`` whose checkout for a limited read that bounds it
    (``limited_reads(..., bound_checkout=True)``) waits at most
    ``READ_TIMEOUT`` for a free connection, then raises SQLAlchemy's
    ``TimeoutError``. The database limits of such a read only start once it
    holds a connection, and the scheduler's small pool would otherwise keep
    the reader waiting for the pool's own timeout, 30 seconds by default.
    Every other checkout waits as the pool is configured."""

    @property
    def _timeout(self) -> float:  # pyright: ignore[reportIncompatibleVariableOverride]
        limit = _CHECKOUT_TIMEOUT.get()
        if limit is None:
            return self._configured_timeout
        return min(limit, self._configured_timeout)

    @_timeout.setter
    def _timeout(self, value: float) -> None:
        self._configured_timeout = value

    def recreate(self) -> QueuePool:
        # The new pool copies ``_timeout``: give it the configured one.
        token = _CHECKOUT_TIMEOUT.set(None)
        try:
            return super().recreate()
        finally:
            _CHECKOUT_TIMEOUT.reset(token)


@contextmanager
def limited_reads(seconds: float, *, bound_checkout: bool = False) -> Iterator[None]:
    """Limit the job reads of this context to *seconds* (``READ_TIMEOUT``).
    With *bound_checkout*, a read's wait for a connection from a
    ``BoundedCheckoutPool`` is limited to *seconds* too; without it the read
    waits for one as the pool is configured, so a read that must finish, like
    the skipped-runs notice's, is not failed by a busy pool."""
    token = READ_TIMEOUT.set(seconds)
    bounded = _BOUNDED_CHECKOUT.set(bound_checkout)
    try:
        yield
    finally:
        _BOUNDED_CHECKOUT.reset(bounded)
        READ_TIMEOUT.reset(token)


class UnreadableJobError(Exception):
    """A job's row exists but its payload cannot be restored. Deliberately not
    a ``JobLookupError``: ``get_job`` answers None for those, which a caller
    removing or reconciling a schedule reads as "already gone"."""


class ResilientSQLAlchemyJobStore(SQLAlchemyJobStore):
    """Parks jobs it cannot restore instead of deleting them.

    Upstream ``_get_jobs`` DELETEs any row whose ``job_state`` fails to load,
    so a deploy that renames or removes a symbol a persisted job references
    destroys the user's schedule with no recovery path — the table carries no
    audit trail. Parking clears ``next_run_time`` (APScheduler's own "paused"
    marker), which keeps ``job_state`` intact for repair and stops
    ``get_due_jobs`` returning the row, so one bad job cannot spin the
    scheduler.

    A listing that can restore a parked job resumes its serialized schedule.
    Explicitly paused jobs have no serialized next run and stay paused.
    ``get_parked_job_ids`` reports jobs that still cannot be restored.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._parked_ids: set[str] = set()

    def _get_jobs(self, *conditions, statement_timeout: float | None = None):
        """Upstream's read, parking what it cannot restore. On PostgreSQL a
        ``statement_timeout`` (seconds) bounds this read alone, in its own
        transaction, for a caller that must not wait on a stalled query: the
        engine's other queries keep their limits."""
        jobs = []
        selectable = select(
            self.jobs_t.c.id, self.jobs_t.c.job_state, self.jobs_t.c.next_run_time
        ).order_by(self.jobs_t.c.next_run_time)
        selectable = selectable.where(and_(*conditions)) if conditions else selectable
        unrestorable: list = []
        restored: list = []

        with self.engine.begin() as connection:
            if statement_timeout is not None:
                _limit(connection, statement_timeout, "statement_timeout")
            for row in connection.execute(selectable):
                try:
                    job = self._reconstitute_job(row.job_state)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException as e:
                    unrestorable.append((row, e))
                else:
                    jobs.append(job)
                    if row.next_run_time is None and job.next_run_time is not None:
                        restored.append((row, job.next_run_time))

            for row, next_run_time in restored:
                if self._unpark(connection, row, next_run_time):
                    self._parked_ids.discard(row.id)
                    self._logger.info('Resuming restored job "%s"', row.id)

            for row, error in unrestorable:
                if not self._park(connection, row):
                    continue
                # Unconditioned _get_jobs still returns parked rows, so
                # without this every get_jobs() call re-reports them.
                if row.id not in self._parked_ids:
                    self._parked_ids.add(row.id)
                    self._logger.error(
                        'Unable to restore job "%s" -- parking it. The row is '
                        "kept; repair it and set next_run_time to resume.",
                        row.id,
                        exc_info=error,
                    )

        return jobs

    def add_job(self, job):
        """Upstream's insert, bounded by ``WRITE_TIMEOUT`` when set."""
        insert = self.jobs_t.insert().values(
            id=job.id,
            next_run_time=datetime_to_utc_timestamp(job.next_run_time),
            job_state=pickle.dumps(job.__getstate__(), self.pickle_protocol),
        )
        with self._write() as connection:
            try:
                connection.execute(insert)
            except IntegrityError:
                raise ConflictingIdError(job.id) from None

    def update_job(self, job):
        """Upstream's update, bounded by ``WRITE_TIMEOUT`` when set."""
        update = (
            self.jobs_t.update()
            .values(
                next_run_time=datetime_to_utc_timestamp(job.next_run_time),
                job_state=pickle.dumps(job.__getstate__(), self.pickle_protocol),
            )
            .where(self.jobs_t.c.id == job.id)
        )
        with self._write() as connection:
            if connection.execute(update).rowcount == 0:
                raise JobLookupError(job.id)

    def remove_job(self, job_id):
        """Upstream's delete, bounded by ``WRITE_TIMEOUT`` when set."""
        delete = self.jobs_t.delete().where(self.jobs_t.c.id == job_id)
        with self._write() as connection:
            if connection.execute(delete).rowcount == 0:
                raise JobLookupError(job_id)

    def lookup_job(self, job_id):
        """Upstream's read of one job, bounded by ``READ_TIMEOUT`` when set,
        raising ``UnreadableJobError`` for a row it cannot restore, which a
        caller that answers for one schedule turns into "no such schedule".
        The restore runs outside the read's transaction, which it does not
        need."""
        selectable = select(self.jobs_t.c.job_state).where(self.jobs_t.c.id == job_id)
        with _read(self.engine) as connection:
            job_state = connection.execute(selectable).scalar()
        if not job_state:
            return None
        try:
            return self._reconstitute_job(job_state)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            raise UnreadableJobError(job_id) from exc

    @contextmanager
    def _write(self) -> Iterator[Connection]:
        """A write's transaction, its lock waits and statements limited to
        ``WRITE_TIMEOUT`` when this context sets it: the write then fails
        instead of holding its thread, and APScheduler's lock, on a row
        another transaction keeps."""
        with self.engine.begin() as connection:
            timeout = WRITE_TIMEOUT.get()
            if timeout is not None:
                _limit(connection, timeout, "lock_timeout", "statement_timeout")
            yield connection

    def _park(self, connection, row) -> bool:
        """Clear ``next_run_time`` for the row we read, and say whether we did.

        Matching the scanned ``job_state`` too keeps a repair or resume that
        landed since the scan from being silently undone.
        """
        result = connection.execute(
            self.jobs_t.update()
            .where(
                and_(
                    self.jobs_t.c.id == row.id,
                    self.jobs_t.c.job_state == row.job_state,
                    self.jobs_t.c.next_run_time.is_not(None),
                )
            )
            .values(next_run_time=None)
        )
        return result.rowcount == 1

    def _unpark(self, connection, row, next_run_time) -> bool:
        result = connection.execute(
            self.jobs_t.update()
            .where(
                and_(
                    self.jobs_t.c.id == row.id,
                    self.jobs_t.c.job_state == row.job_state,
                    self.jobs_t.c.next_run_time.is_(None),
                )
            )
            .values(next_run_time=datetime_to_utc_timestamp(next_run_time))
        )
        return result.rowcount == 1

    def get_parked_job_ids(self, limit: int | None = None) -> list[str]:
        """Ids of rows that are paused *and* still unrestorable.

        A user-paused job also has ``next_run_time = NULL`` but restores
        fine, so attempting the restore is what separates the two. *limit*
        caps the rows scanned: paused and fired-once rows accumulate
        forever, and startup must not pay for the whole backlog.
        """
        selectable = select(self.jobs_t.c.id, self.jobs_t.c.job_state).where(
            self.jobs_t.c.next_run_time.is_(None)
        )
        if limit is not None:
            selectable = selectable.limit(limit)
        parked = []
        with self.engine.begin() as connection:
            for row in connection.execute(selectable):
                try:
                    self._reconstitute_job(row.job_state)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException:
                    parked.append(row.id)
        return parked

    def reconcile_repaired_jobs(self, batch_size: int = 500) -> list[str]:
        """Finish parking rows whose payload has since been repaired.

        Parking can only clear the ``next_run_time`` COLUMN: the row is by
        definition one we could not deserialize, so the copy inside
        ``job_state`` keeps its old value. Once the payload is repaired the
        two disagree, and the row is stranded — it deserializes, so it is no
        longer reported as parked; the column still reads paused, so
        ``get_due_jobs`` skips it; and ``resume`` reads the stale non-None
        copy and refuses. Writing that copy back to None makes it an
        ordinary paused job, which resume revives.

        Listings automatically resume restorable jobs. This explicit operator
        path instead normalizes them to paused before a listing resumes them;
        ``jobstore_backfill`` also pauses rows it rewrites. It is not run at
        startup. It walks the whole paused set in id order, a batch per
        transaction: a cap alone would keep re-reading the first page and
        never reach a repaired row behind a backlog nothing deletes, while one
        transaction over the lot would hold locks across every row it writes.
        """
        healed: list[str] = []
        after = ""
        while True:
            selectable = (
                select(self.jobs_t.c.id, self.jobs_t.c.job_state)
                .where(
                    and_(
                        self.jobs_t.c.next_run_time.is_(None),
                        self.jobs_t.c.id > after,
                    )
                )
                .order_by(self.jobs_t.c.id)
                .limit(batch_size)
            )
            rows = self._reconcile_batch(selectable, healed)
            if len(rows) < batch_size:
                return healed
            after = rows[-1]

    def _reconcile_batch(self, selectable, healed: list[str]) -> list[str]:
        """One batch in one transaction; returns the ids it read, in order."""
        seen = []
        with self.engine.begin() as connection:
            for row in connection.execute(selectable):
                seen.append(row.id)
                try:
                    job = self._reconstitute_job(row.job_state)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException:
                    continue  # still unrestorable: genuinely parked
                if job.next_run_time is None:
                    continue  # an ordinary paused job; nothing to reconcile
                job.next_run_time = None
                result = connection.execute(
                    self.jobs_t.update()
                    .where(
                        and_(
                            self.jobs_t.c.id == row.id,
                            self.jobs_t.c.job_state == row.job_state,
                            self.jobs_t.c.next_run_time.is_(None),
                        )
                    )
                    .values(
                        job_state=pickle.dumps(job.__getstate__(), self.pickle_protocol)
                    )
                )
                if result.rowcount != 1:
                    continue  # resumed or repaired under the scan; leave it be
                self._parked_ids.discard(row.id)
                healed.append(row.id)
        return seen


def stored_job(store: SQLAlchemyJobStore, job_id: str) -> tuple[Job, bytes] | None:
    """A job and the stored row it was read from, for a write that must land
    on that row alone (``write_job_if_unchanged``). Bounded by
    ``READ_TIMEOUT`` when this context sets it."""
    with _read(store.engine) as connection:
        state = connection.execute(
            select(store.jobs_t.c.job_state).where(store.jobs_t.c.id == job_id)
        ).scalar()
    if state is None:
        return None
    return store._reconstitute_job(state), state


def stored_jobs(
    store: SQLAlchemyJobStore, job_ids: Sequence[str]
) -> dict[str, Job | None]:
    """The jobs stored under *job_ids*, read in one statement and bounded by
    ``READ_TIMEOUT`` when this context sets it. An id with no row is left
    out; a row that can't be restored maps to None. Unlike a listing, an
    unrestorable row is neither parked nor reported, and a parked one is not
    resumed: the read writes nothing."""
    if not job_ids:
        return {}
    selectable = select(store.jobs_t.c.id, store.jobs_t.c.job_state).where(
        store.jobs_t.c.id.in_(list(job_ids))
    )
    with _read(store.engine) as connection:
        rows = connection.execute(selectable).all()
    jobs: dict[str, Job | None] = {}
    for row in rows:
        try:
            jobs[row.id] = store._reconstitute_job(row.job_state)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException:
            jobs[row.id] = None
    return jobs


def write_job_if_unchanged(
    store: SQLAlchemyJobStore, job: Job, read: bytes, timeout: float
) -> bool:
    """``update_job``, but only while the row still holds *read*, as ``_park``
    writes. APScheduler's jobstore lock is per process, and a pod and its
    replacement can overlap: a write another process made since the read
    wins, and this one answers False instead of writing back what it read.

    On PostgreSQL it waits at most *timeout* seconds for a row another
    transaction holds, or to run, and then fails: its caller holds the
    process's jobstore lock meanwhile."""
    update = (
        store.jobs_t.update()
        .where(and_(store.jobs_t.c.id == job.id, store.jobs_t.c.job_state == read))
        .values(
            next_run_time=datetime_to_utc_timestamp(job.next_run_time),
            job_state=pickle.dumps(job.__getstate__(), store.pickle_protocol),
        )
    )
    with store.engine.begin() as connection:
        _limit(connection, timeout, "lock_timeout", "statement_timeout")
        return connection.execute(update).rowcount == 1


@contextmanager
def _read(engine: Engine) -> Iterator[Connection]:
    """A read's transaction, its lock waits and statements limited to
    ``READ_TIMEOUT`` when this context sets it: the read then fails instead
    of holding its thread, and the jobstore lock its caller holds. On a
    ``BoundedCheckoutPool`` the wait for a connection is limited too, when
    this context asked for it (``bound_checkout``)."""
    timeout = READ_TIMEOUT.get()
    token = _CHECKOUT_TIMEOUT.set(timeout if _BOUNDED_CHECKOUT.get() else None)
    try:
        connection = engine.connect()
    finally:
        _CHECKOUT_TIMEOUT.reset(token)
    with connection, connection.begin():
        if timeout is not None:
            _limit(connection, timeout, "lock_timeout", "statement_timeout")
        yield connection


def _limit(connection: Connection, seconds: float, *settings: str) -> None:
    """Limit ``settings`` for the rest of ``connection``'s transaction, on
    PostgreSQL; other databases have no such settings."""
    if connection.dialect.name != "postgresql":
        return
    for setting in settings:
        connection.execute(
            text("SELECT set_config(:setting, :ms, true)"),
            {"setting": setting, "ms": str(int(seconds * 1000))},
        )
