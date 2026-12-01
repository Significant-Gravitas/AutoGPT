import pickle
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest
from apscheduler.job import Job
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.util import obj_to_ref
from sqlalchemy import MetaData, select

from backend.executor import cron_weekday_backfill
from backend.executor.cron_weekday_backfill import (
    USER_SCHEDULE_FUNCS,
    RepairReport,
    _may_2026_normalize,
    main,
    repair_table,
)
from backend.executor.jobstore import ResilientSQLAlchemyJobStore
from backend.executor.scheduler import (
    CopilotTurnJobArgs,
    GraphExecutionJobArgs,
    _build_trigger,
    cleanup_expired_files,
    execute_community_rebuild,
    execute_copilot_turn,
    execute_graph,
)

_BACKFILL = "backend.executor.cron_weekday_backfill"
TABLE = "apscheduler_jobs"
LA = ZoneInfo("America/Los_Angeles")
# Monday 2026-09-28, 10:00 in Los Angeles: when every row is written and read.
NOW = datetime(2026, 9, 28, 10, 0, tzinfo=LA)
# Only lends Job its timezone; never started.
_SCHEDULER = BackgroundScheduler(timezone=timezone.utc)


def _before_may(cron: str) -> CronTrigger:
    """How the scheduler built a trigger before #13190."""
    return CronTrigger.from_crontab(cron, timezone=LA)


def _may_to_november(cron: str) -> CronTrigger:
    """How it built one from #13190 until #15321."""
    return CronTrigger.from_crontab(_may_2026_normalize(cron), timezone=LA)


def _today(cron: str) -> CronTrigger:
    trigger = _build_trigger(cron=cron, run_at=None, user_timezone=str(LA))
    assert isinstance(trigger, CronTrigger)
    return trigger


def test_the_function_names_are_the_ones_user_schedules_store():
    assert USER_SCHEDULE_FUNCS == {
        obj_to_ref(execute_graph),
        obj_to_ref(execute_copilot_turn),
    }


@pytest.mark.parametrize(
    "cron,weekday",
    [
        ("0 8 * * 2", "Tuesday"),
        ("0 8 * * 5", "Friday"),
        ("0 8 * * 1", "Monday"),
        ("0 12 * * 0", "Sunday"),
        ("0 12 * * 6", "Saturday"),
    ],
)
def test_a_trigger_from_before_may_moves_to_the_weekday_its_cron_names(
    tmp_path, cron, weekday
):
    with _store(tmp_path) as store:
        job_id = _add_graph(store, cron, _before_may(cron))
        late = store.lookup_job(job_id).trigger.get_next_fire_time(None, NOW)
        assert late.strftime("%A") != weekday  # the bug being repaired

        assert _run(store) == RepairReport(repaired=1)

        trigger = store.lookup_job(job_id).trigger
        fire = trigger.get_next_fire_time(None, NOW)
        assert fire.strftime("%A") == weekday
        assert (fire.hour, fire.minute) == (late.hour, late.minute)
        assert str(trigger.timezone) == "America/Los_Angeles"


@pytest.mark.parametrize("cron", ["0 9 * * */2", "0 9 * * 0-7", "0 9 * * 1/2"])
def test_a_trigger_from_may_to_november_fires_on_the_days_its_cron_names(
    tmp_path, cron
):
    with _store(tmp_path) as store:
        job_id = _add_graph(store, cron, _may_to_november(cron))
        assert _fires(store.lookup_job(job_id).trigger) != _fires(_today(cron))

        assert _run(store) == RepairReport(repaired=1)

        assert _fires(store.lookup_job(job_id).trigger) == _fires(_today(cron))


@pytest.mark.parametrize(
    "cron,build",
    [
        # Renumbered right in May: plain days, lists and ranges.
        ("0 8 * * 2", _may_to_november),
        ("0 8 * * 1,3,5", _may_to_november),
        ("0 8 * * 1-5", _may_to_november),
        # Names fired on their days even before May, though written differently.
        ("0 8 * * mon-fri", _before_may),
        ("0 8 * * *", _before_may),
        ("0 8 * * 2", _today),
    ],
)
def test_a_trigger_already_on_the_right_days_is_left_alone(tmp_path, cron, build):
    with _store(tmp_path) as store:
        job_id = _add_graph(store, cron, build(cron))
        before = _job_state(store, job_id)

        assert _run(store) == RepairReport()
        assert _job_state(store, job_id) == before


def test_a_repeating_follow_up_is_repaired_too(tmp_path):
    cron = "0 8 * * 2"
    kwargs = CopilotTurnJobArgs(
        schedule_id="turn-1", user_id="user-1", message="m", cron=cron
    ).model_dump(mode="json")
    with _store(tmp_path) as store:
        _add(store, _before_may(cron), kwargs, "turn-1", func=execute_copilot_turn)

        assert _run(store) == RepairReport(repaired=1)

        fire = store.lookup_job("turn-1").trigger.get_next_fire_time(None, NOW)
        assert fire.strftime("%A") == "Tuesday"


def test_a_tuesday_report_repaired_on_monday_runs_tomorrow_not_wednesday(tmp_path):
    with _store(tmp_path) as store:
        job_id = _add_graph(store, "0 8 * * 2", _before_may("0 8 * * 2"))
        assert store.lookup_job(job_id).next_run_time == _at(30, 8)

        _run(store)

        job = store.lookup_job(job_id)
        assert job.next_run_time == _at(29, 8)
        assert _column(store, job_id) == job.next_run_time.timestamp()


def test_a_run_already_queued_before_the_first_corrected_one_is_kept(tmp_path):
    """Repaired on Tuesday after 08:00, the first Tuesday run is a week out:
    the Wednesday run already queued still happens, then Tuesdays take over."""
    with _store(tmp_path) as store:
        job_id = _add_graph(store, "0 8 * * 2", _before_may("0 8 * * 2"))

        _run(store, now=_at(29, 9))

        job = store.lookup_job(job_id)
        assert job.next_run_time == _at(30, 8)
        after = job.trigger.get_next_fire_time(job.next_run_time, job.next_run_time)
        assert after == datetime(2026, 10, 6, 8, tzinfo=LA)


def test_one_shot_interval_and_system_jobs_are_left_alone(tmp_path):
    run_at = NOW + timedelta(days=1)
    one_shot = CopilotTurnJobArgs(
        schedule_id="one-shot", user_id="user-1", message="m", run_at=run_at
    ).model_dump(mode="json")
    with _store(tmp_path) as store:
        ids = [
            _add(
                store,
                DateTrigger(run_date=run_at),
                one_shot,
                "one-shot",
                func=execute_copilot_turn,
            ),
            _add(
                store,
                IntervalTrigger(hours=1, timezone=timezone.utc),
                {},
                "cleanup_expired_files",
                func=cleanup_expired_files,
            ),
            # Runs on Mondays on purpose (#14960).
            _add(
                store,
                _before_may("0 4 * * 0"),
                {"user_id": "user-1"},
                "community_rebuild_user-1",
                func=execute_community_rebuild,
            ),
            # Has a cron in its kwargs, but is not a user schedule.
            _add(
                store,
                _before_may("0 8 * * 2"),
                {"cron": "0 8 * * 2"},
                "not-a-user-schedule",
                func=_some_other_job,
            ),
        ]
        before = {job_id: _job_state(store, job_id) for job_id in ids}

        assert _run(store) == RepairReport()
        assert {job_id: _job_state(store, job_id) for job_id in ids} == before


def _some_other_job(**kwargs) -> None:
    pass


def test_a_trigger_matching_no_build_of_its_cron_is_left_alone(tmp_path):
    """Only a trigger an older build demonstrably made from this cron is
    rebuilt; anything else is not this bug."""
    with _store(tmp_path) as store:
        job_id = _add_graph(store, "0 8 * * 2", _before_may("0 9 * * 3"))
        before = _job_state(store, job_id)

        assert _run(store) == RepairReport()
        assert _job_state(store, job_id) == before


def test_a_cron_todays_code_refuses_is_left_alone(tmp_path):
    """``sun-`` reads as Sunday to APScheduler alone; today a create refuses it,
    so there is no trigger to rebuild it into."""
    with _store(tmp_path) as store:
        job_id = _add_graph(store, "0 8 * * sun-", _before_may("0 8 * * sun-"))
        before = _job_state(store, job_id)

        assert _run(store) == RepairReport()
        assert _job_state(store, job_id) == before


def test_a_paused_job_is_repaired_but_stays_paused(tmp_path):
    with _store(tmp_path) as store:
        job_id = _add_graph(
            store, "0 8 * * 2", _before_may("0 8 * * 2"), next_run_time=None
        )

        assert _run(store) == RepairReport(repaired=1)

        job = store.lookup_job(job_id)
        assert job.next_run_time is None
        assert _column(store, job_id) is None
        resumed = job.trigger.get_next_fire_time(None, NOW)
        assert resumed.strftime("%A") == "Tuesday"


def test_a_parked_job_stays_parked_with_its_run_on_the_right_day(tmp_path):
    """The jobstore parks a row it once could not read by emptying the column
    alone; its next listing resumes the run kept in the pickle."""
    with _store(tmp_path) as store:
        job_id = _add_graph(store, "0 8 * * 2", _before_may("0 8 * * 2"))
        _set_column(store, job_id, None)

        assert _run(store) == RepairReport(repaired=1)

        assert _column(store, job_id) is None
        assert store.lookup_job(job_id).next_run_time == _at(29, 8)


def test_a_second_run_changes_nothing(tmp_path):
    with _store(tmp_path) as store:
        ids = [
            _add_graph(store, "0 8 * * 2", _before_may("0 8 * * 2")),
            _add_graph(store, "0 9 * * 0-7", _may_to_november("0 9 * * 0-7")),
            _add_graph(
                store, "0 12 * * 0", _before_may("0 12 * * 0"), next_run_time=None
            ),
        ]
        first = _run(store)
        after_first = {job_id: _job_state(store, job_id) for job_id in ids}

        second = _run(store, now=NOW + timedelta(hours=1))

        assert first == RepairReport(repaired=3)
        assert second == RepairReport()
        assert {job_id: _job_state(store, job_id) for job_id in ids} == after_first


def test_a_dry_run_reports_without_writing(tmp_path):
    with _store(tmp_path) as store:
        job_id = _add_graph(store, "0 8 * * 2", _before_may("0 8 * * 2"))
        before = _job_state(store, job_id)

        assert _run(store, apply=False) == RepairReport(repaired=1)
        assert _job_state(store, job_id) == before


def test_a_row_the_scheduler_rewrote_under_the_scan_is_left_alone(tmp_path):
    """The live scheduler rewrites job_state whenever a job fires."""
    newer = pickle.dumps({"written": "by the scheduler"})
    with _store(tmp_path) as store:
        job_id = _add_graph(store, "0 8 * * 2", _before_may("0 8 * * 2"))

        with _meanwhile(lambda: _set_state(store, job_id, newer)):
            assert _run(store) == RepairReport(skipped=1)

        assert _job_state(store, job_id) == newer


def test_a_row_paused_under_the_scan_is_left_alone(tmp_path):
    """Pausing changes only the column; the repair must not resume the job."""
    with _store(tmp_path) as store:
        job_id = _add_graph(store, "0 8 * * 2", _before_may("0 8 * * 2"))
        before = _job_state(store, job_id)

        with _meanwhile(lambda: _set_column(store, job_id, None)):
            assert _run(store) == RepairReport(skipped=1)

        assert _job_state(store, job_id) == before
        assert _column(store, job_id) is None


def test_a_legacy_job_the_scheduler_saves_after_the_repair_is_not_reported_repaired(
    tmp_path,
):
    """The scheduler loads a due legacy job, the repair commits, then the
    scheduler saves the job it loaded, matched by id alone: the legacy trigger
    is back, so the row must not count as repaired."""
    cron = "0 8 * * 2"
    with _store(tmp_path) as store:
        job_id = _add_graph(store, cron, _before_may(cron))
        due = store.lookup_job(job_id).next_run_time
        (loaded,) = store.get_due_jobs(due)

        def _scheduler_saves_what_it_loaded():
            loaded._modify(
                next_run_time=loaded.trigger.get_next_fire_time(due, due)
            )
            store.update_job(loaded)

        with _after_the_write(_scheduler_saves_what_it_loaded):
            assert _run(store) == RepairReport(reverted=1)

        fire = store.lookup_job(job_id).trigger.get_next_fire_time(None, NOW)
        assert fire.strftime("%A") != "Tuesday"  # what the report now owns up to


def test_a_job_the_scheduler_saves_with_its_repaired_trigger_stays_repaired(
    tmp_path,
):
    """A save of a job loaded after the repair keeps the new trigger."""
    cron = "0 8 * * 2"
    with _store(tmp_path) as store:
        job_id = _add_graph(store, cron, _before_may(cron))

        def _scheduler_runs_the_repaired_job():
            job = store.lookup_job(job_id)
            job._modify(
                next_run_time=job.trigger.get_next_fire_time(
                    job.next_run_time, job.next_run_time
                )
            )
            store.update_job(job)

        with _after_the_write(_scheduler_runs_the_repaired_job):
            assert _run(store) == RepairReport(repaired=1)

        fire = store.lookup_job(job_id).trigger.get_next_fire_time(None, NOW)
        assert fire.strftime("%A") == "Tuesday"


def test_a_repaired_row_is_read_again_only_after_the_settle(tmp_path):
    cron = "0 8 * * 2"
    with _store(tmp_path) as store:
        job_id = _add_graph(store, cron, _before_may(cron))
        legacy = _job_state(store, job_id)

        report = repair_table(
            store.engine,
            MetaData(),
            TABLE,
            apply=True,
            now=NOW,
            settle=lambda: _set_state(store, job_id, legacy),
        )

        assert report == RepairReport(reverted=1)


def test_a_dry_run_does_not_wait_to_read_again(tmp_path):
    with _store(tmp_path) as store:
        _add_graph(store, "0 8 * * 2", _before_may("0 8 * * 2"))

        def _settle():
            raise AssertionError("a dry run writes nothing to read again")

        report = repair_table(
            store.engine, MetaData(), TABLE, apply=False, now=NOW, settle=_settle
        )

        assert report == RepairReport(repaired=1)


def test_an_unreadable_row_is_counted_and_left_untouched(tmp_path):
    with _store(tmp_path) as store:
        with store.engine.begin() as conn:
            conn.execute(
                store.jobs_t.insert().values(
                    id="broken", next_run_time=1.0, job_state=b"not a pickle"
                )
            )

        assert _run(store) == RepairReport(unreadable=1)
        assert _job_state(store, "broken") == b"not a pickle"


def test_main_needs_a_database_url(monkeypatch):
    monkeypatch.delenv("DIRECT_URL", raising=False)
    with patch("sys.argv", ["cron_weekday_backfill"]):
        assert main() == 2


# ---- helpers ----


@contextmanager
def _store(tmp_path: Path) -> Iterator[ResilientSQLAlchemyJobStore]:
    store = ResilientSQLAlchemyJobStore(
        url=f"sqlite:///{tmp_path}/jobs.sqlite", tablename=TABLE
    )
    store.start(_SCHEDULER, "execution")
    try:
        yield store
    finally:
        store.shutdown()


def _run(store, *, apply: bool = True, now: datetime = NOW) -> RepairReport:
    return repair_table(store.engine, MetaData(), TABLE, apply=apply, now=now)


@contextmanager
def _meanwhile(interfere) -> Iterator[None]:
    """Runs *interfere* after the scan has read the rows, before any write."""
    real = cron_weekday_backfill.repaired_state

    def _after_the_read(*args, **kwargs):
        interfere()
        return real(*args, **kwargs)

    with patch(f"{_BACKFILL}.repaired_state", side_effect=_after_the_read):
        yield


@contextmanager
def _after_the_write(interfere) -> Iterator[None]:
    """Runs *interfere* right after each row's repair has committed."""
    real = cron_weekday_backfill._write

    def _then(*args, **kwargs):
        written = real(*args, **kwargs)
        interfere()
        return written

    with patch(f"{_BACKFILL}._write", side_effect=_then):
        yield


_UNSET = object()


def _add_graph(store, cron: str, trigger: CronTrigger, next_run_time=_UNSET) -> str:
    job_id = str(uuid.uuid4())
    kwargs = GraphExecutionJobArgs(
        schedule_id=job_id,
        user_id="user-1",
        graph_id="graph-1",
        graph_version=1,
        cron=cron,
        input_data={},
    ).model_dump(mode="json")
    return _add(store, trigger, kwargs, job_id, next_run_time=next_run_time)


def _add(
    store,
    trigger,
    kwargs: dict,
    job_id: str,
    *,
    func=execute_graph,
    next_run_time=_UNSET,
) -> str:
    if next_run_time is _UNSET:
        next_run_time = trigger.get_next_fire_time(None, NOW)
    store.add_job(
        Job(
            _SCHEDULER,
            id=job_id,
            func=func,
            trigger=trigger,
            executor="default",
            args=(),
            kwargs=kwargs,
            name="Weekly report",
            misfire_grace_time=None,
            coalesce=True,
            max_instances=1000,
            next_run_time=next_run_time,
        )
    )
    return job_id


def _fires(trigger: CronTrigger, count: int = 14) -> list[datetime]:
    fires, previous = [], None
    for _ in range(count):
        previous = trigger.get_next_fire_time(previous, previous or NOW)
        fires.append(previous)
    return fires


def _at(day: int, hour: int) -> datetime:
    return datetime(2026, 9, day, hour, tzinfo=LA)


def _job_state(store, job_id: str) -> bytes:
    with store.engine.begin() as conn:
        return conn.execute(
            select(store.jobs_t.c.job_state).where(store.jobs_t.c.id == job_id)
        ).scalar()


def _column(store, job_id: str) -> float | None:
    with store.engine.begin() as conn:
        return conn.execute(
            select(store.jobs_t.c.next_run_time).where(store.jobs_t.c.id == job_id)
        ).scalar()


def _set_column(store, job_id: str, value: float | None) -> None:
    with store.engine.begin() as conn:
        conn.execute(
            store.jobs_t.update()
            .where(store.jobs_t.c.id == job_id)
            .values(next_run_time=value)
        )


def _set_state(store, job_id: str, state: bytes) -> None:
    with store.engine.begin() as conn:
        conn.execute(
            store.jobs_t.update()
            .where(store.jobs_t.c.id == job_id)
            .values(job_state=state)
        )
