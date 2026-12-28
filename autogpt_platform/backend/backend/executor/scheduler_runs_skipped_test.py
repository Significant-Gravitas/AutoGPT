"""A graph schedule's skipped-runs notice (#17245), against a real APScheduler.

The notice lives in the job's own kwargs. A run that fails the workflow's
checks writes it before raising its alert, only while the schedule (notice
included) is as that run read it, and marks it ``told`` once the alert is
raised. A run that starts drops it, as an edit of the inputs or keys does.
Every write names the notice's generation, so none takes over a newer run's
notice, and the alert engine asks here whether an alert is still current
before it tells anyone. The fire path is in ``schedule_skips_test.py``, and
the whole of it, on the database, in ``schedule_skips_db_test.py``.
"""

import asyncio
from collections.abc import Iterator
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from apscheduler.schedulers.background import BackgroundScheduler
from pytest_mock import MockerFixture
from sqlalchemy import create_engine

from backend.data.model import CredentialsMetaInput
from backend.executor import schedule_skips
from backend.executor import scheduler as scheduler_module
from backend.executor.jobstore import (
    READ_TIMEOUT,
    BoundedCheckoutPool,
    ResilientSQLAlchemyJobStore,
)
from backend.executor.schedule_skip_notice import NoticeState, RunsSkipped
from backend.executor.scheduler import (
    GraphExecutionJobArgs,
    Scheduler,
    _build_trigger,
    config,
)
from backend.executor.scheduler_jobstore_test_helpers import (
    CRON,
    STORE,
    USER,
    add_follow_up,
    add_graph_job,
    graph_args,
    pause,
    sqlite_scheduler,
    stored,
)
from backend.executor.scheduler_write_race_test import _race
from backend.notifications.alert_causes import ScheduleSkippedAlertRef
from backend.util.exceptions import ConflictError


def _notice(state: NoticeState = "raising", generation: str = "g1") -> RunsSkipped:
    return RunsSkipped(
        problem="key_removed",
        fingerprint="f1",
        since=datetime(2026, 11, 28, 9, tzinfo=timezone.utc),
        generation=generation,
        state=state,
    )


def _key(key_id: str) -> dict[str, CredentialsMetaInput]:
    return {
        "unreal_speech_credentials": CredentialsMetaInput.model_validate(
            {
                "id": key_id,
                "provider": "unreal_speech",
                "type": "api_key",
                "title": "Work",
            }
        )
    }


@pytest.fixture
def service_loop(mocker: MockerFixture) -> Iterator[None]:
    """The scheduler's requests to the database manager, reached the way the
    service sends them: through ``run_async`` onto an event loop."""
    loop = asyncio.new_event_loop()
    mocker.patch.object(
        scheduler_module,
        "run_async",
        side_effect=lambda coro, **_: loop.run_until_complete(coro),
    )
    yield
    loop.close()


def _with_notice(scheduler, notice: RunsSkipped) -> None:
    assert scheduler.mark_runs_skipped(USER, graph_args(), notice) is True


def test_a_run_writes_its_notice_on_the_schedule_it_read(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)

        assert scheduler.mark_runs_skipped(USER, graph_args(), _notice()) is True

        assert stored(scheduler).runs_skipped == _notice()


def test_a_run_writes_no_notice_on_a_schedule_edited_since_it_read_it(tmp_path):
    """Its notice would be about inputs the schedule no longer has."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        read_before_the_edit = graph_args().model_copy(
            update={"input_data": {"topic": "before the edit"}}
        )

        assert (
            scheduler.mark_runs_skipped(USER, read_before_the_edit, _notice()) is False
        )

        assert stored(scheduler).runs_skipped is None


def test_a_run_leaves_the_notice_a_newer_run_wrote(tmp_path):
    """Both read the schedule with no notice; the second is too late."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice(generation="first"))

        assert (
            scheduler.mark_runs_skipped(USER, graph_args(), _notice(generation="late"))
            is False
        )

        assert stored(scheduler).runs_skipped == _notice(generation="first")


def test_a_notice_is_written_on_a_schedule_paused_since_its_run(tmp_path):
    """A pause changes when it runs, not what a run of it is made of."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert pause(scheduler, for_expert_archive=True)

        assert scheduler.mark_runs_skipped(USER, graph_args(), _notice()) is True

        after = stored(scheduler)
        assert after.runs_skipped == _notice() and after.paused_by_expert_archive


def test_a_notice_is_not_written_on_a_schedule_given_another_key_since_its_run(
    tmp_path,
):
    """The edit #17245 is about: the run read the removed key, and the
    schedule is on another one by the time its notice arrives."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        read_before_the_edit = graph_args().model_copy(
            update={
                "input_credentials": {
                    "unreal_speech_credentials": CredentialsMetaInput.model_validate(
                        {
                            "id": "removed-key",
                            "provider": "unreal_speech",
                            "type": "api_key",
                            "title": "Work",
                        }
                    )
                }
            }
        )

        assert (
            scheduler.mark_runs_skipped(USER, read_before_the_edit, _notice()) is False
        )

        assert stored(scheduler).runs_skipped is None


def test_a_run_writes_no_notice_once_a_run_started_on_the_one_it_read(tmp_path):
    """It read a notice, and a run started and released it since. Its notice
    would carry on the period that run ended."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told"))
        read_before_the_run = graph_args().model_copy(
            update={"runs_skipped": _notice("told")}
        )
        assert scheduler.release_runs_skipped("job-1", USER, "g1") is True

        written = scheduler.mark_runs_skipped(
            USER, read_before_the_run, _notice(generation="g2")
        )

        assert written is False
        assert stored(scheduler).runs_skipped == _notice("released")


def test_a_run_that_read_the_notice_raising_leaves_it_once_another_run_told(
    tmp_path,
):
    """Both read it raising, and the other raised its alert and marked it
    told. This one's write of the same notice is refused, so it raises the
    alert no second time."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("raising"))
        read_while_raising = graph_args().model_copy(
            update={"runs_skipped": _notice("raising")}
        )
        assert scheduler.confirm_runs_skipped("job-1", USER, "g1") is True

        assert (
            scheduler.mark_runs_skipped(USER, read_while_raising, _notice("raising"))
            is False
        )

        assert stored(scheduler).runs_skipped == _notice("told")


def test_a_notice_write_sent_again_after_its_answer_was_lost_is_accepted(tmp_path):
    """The run's client retries it, so a write that already landed answers
    True, and the run goes on to raise its alert. Another notice from the
    same read is still refused."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert scheduler.mark_runs_skipped(USER, graph_args(), _notice()) is True

        assert scheduler.mark_runs_skipped(USER, graph_args(), _notice()) is True
        assert (
            scheduler.mark_runs_skipped(USER, graph_args(), _notice(generation="g2"))
            is False
        )

        assert stored(scheduler).runs_skipped == _notice()


@pytest.mark.parametrize(
    "edit", [{"name": "Renamed"}, {"cron": "0 7 * * *"}], ids=["renamed", "retimed"]
)
def test_a_notice_is_written_on_a_schedule_renamed_or_retimed_since_its_run(
    tmp_path, edit
):
    """Neither changes what a run of it is made of, so the run's notice is
    still true: refused, its owner would be told a tick later."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        read_before_the_edit = graph_args()
        scheduler.update_graph_execution_schedule("job-1", USER, **edit)

        assert scheduler.mark_runs_skipped(USER, read_before_the_edit, _notice())

        assert stored(scheduler).runs_skipped == _notice()


def test_no_notice_is_written_on_a_deleted_schedule(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        assert scheduler.mark_runs_skipped(USER, graph_args(), _notice()) is False


def test_a_confirm_sent_again_after_its_answer_was_lost_answers_as_it_did(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice())

        for _ in range(2):
            assert scheduler.confirm_runs_skipped("job-1", USER, "g1") is True
            assert stored(scheduler).runs_skipped == _notice("told")


@pytest.mark.parametrize(
    "before, generation, confirmed, after",
    [
        ("raising", "g1", True, "told"),
        ("told", "g1", True, "told"),
        ("raising", "another", False, "raising"),
        # A run started while the alert was raised, or the inputs changed.
        ("released", "g1", False, "released"),
        (None, "g1", False, None),
    ],
)
def test_only_the_notice_of_the_alert_raised_is_marked_told(
    tmp_path, before, generation, confirmed, after
):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        if before is not None:
            _with_notice(scheduler, _notice(before))

        assert scheduler.confirm_runs_skipped("job-1", USER, generation) is confirmed

        stays = stored(scheduler).runs_skipped
        assert (stays.state if stays else None) == after


def test_a_run_that_starts_releases_only_its_own_notice(tmp_path):
    """Released, the notice is kept, so a write sent again from before the run
    finds it changed. Sent again after its answer was lost, the release
    answers as it did, and with no notice (an edit dropped it) there is
    nothing to release."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert scheduler.release_runs_skipped("job-1", USER, "g1") is True
        _with_notice(scheduler, _notice("told"))

        assert scheduler.release_runs_skipped("job-1", USER, "another") is False
        assert stored(scheduler).runs_skipped == _notice("told")
        assert scheduler.release_runs_skipped("job-1", USER, "g1") is True
        assert stored(scheduler).runs_skipped == _notice("released")
        assert scheduler.release_runs_skipped("job-1", USER, "g1") is True
        assert stored(scheduler).runs_skipped == _notice("released")


_RAISED = datetime(2026, 11, 28, 9, 30, tzinfo=timezone.utc)


def _ref(generation: str = "g1", schedule_id: str = "job-1") -> ScheduleSkippedAlertRef:
    return ScheduleSkippedAlertRef(
        schedule_id=schedule_id, generation=generation, raised_at=_RAISED
    )


@pytest.fixture
def runs(service_loop, mocker: MockerFixture) -> AsyncMock:
    """The runs the schedules started, as the database manager answers for
    them: none, unless a test says so. Reached through ``run_async``."""
    since = AsyncMock(side_effect=lambda user_id, pairs: [False] * len(pairs))
    mocker.patch.object(
        scheduler_module,
        "get_database_manager_async_client",
        return_value=SimpleNamespace(get_schedules_run_since=since),
    )
    return since


@pytest.mark.parametrize(
    "notice, current",
    [
        (_notice("raising"), True),
        (_notice("told"), True),
        (_notice("released"), False),
        (_notice("told", generation="g2"), False),
        (None, False),
    ],
    ids=["raising", "told", "released", "replaced", "no notice"],
)
def test_an_alert_is_current_while_its_notice_names_it(tmp_path, runs, notice, current):
    """What the alert engine asks right before it tells the owner about
    generation g1, with no run since it was raised."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        if notice is not None:
            _with_notice(scheduler, notice)

        assert scheduler.skipped_runs_alerts_current(USER, [_ref()]) == [current]


@pytest.mark.parametrize("schedule", ["deleted", "another user's", "a follow-up"])
def test_an_alert_about_a_schedule_its_owner_does_not_have_is_not_current(
    tmp_path, runs, schedule
):
    with sqlite_scheduler(tmp_path) as scheduler:
        if schedule == "a follow-up":
            add_follow_up(scheduler)
        else:
            add_graph_job(scheduler)
            _with_notice(scheduler, _notice("told"))
        if schedule == "deleted":
            scheduler.scheduler.remove_job("job-1", jobstore=STORE)
        asker = "someone-else" if schedule == "another user's" else USER

        assert scheduler.skipped_runs_alerts_current(asker, [_ref()]) == [False]


def test_an_alert_a_run_has_outlived_is_not_current_and_its_notice_is_released(
    tmp_path, runs
):
    """A run of the schedule started after the alert was raised, and its
    release of the notice never landed. The alert is no longer current, and
    the notice is released as that run would have, so a skip after it starts
    a new period."""
    runs.side_effect = lambda user_id, pairs: [True] * len(pairs)
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told"))

        assert scheduler.skipped_runs_alerts_current(USER, [_ref()]) == [False]

        assert stored(scheduler).runs_skipped == _notice("released")
    runs.assert_awaited_once_with(USER, [("job-1", _RAISED)])


def test_each_alert_is_answered_in_the_order_asked(tmp_path, runs):
    """One call for a send's alerts, each answered for itself: the current
    one, a generation the notice replaced, and one of another schedule."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told", generation="g2"))

        answers = scheduler.skipped_runs_alerts_current(
            USER, [_ref("g1"), _ref("g2"), _ref("g2", schedule_id="gone")]
        )

    assert answers == [False, True, False]


def test_an_alert_check_the_database_cannot_answer_raises(tmp_path, runs):
    """No alert is called current without asking: the engine leaves them all
    for the next pass. The notice reads come after it, so none is released."""
    runs.side_effect = ConnectionError("database manager out")
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told"))

        with pytest.raises(ConnectionError):
            scheduler.skipped_runs_alerts_current(USER, [_ref()])

        assert stored(scheduler).runs_skipped == _notice("told")


@pytest.mark.parametrize("answer", ["answered", "no answer"])
def test_the_run_lookup_is_timed_on_the_request(
    tmp_path, runs, mocker: MockerFixture, answer
):
    """Its time, answered or not, lands on the request's Sentry transaction,
    so a lookup nearing its limit shows there."""
    if answer == "no answer":
        runs.side_effect = ConnectionError("database manager out")
    timing = mocker.spy(scheduler_module.tracing, "set_timing")
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told"))

        try:
            scheduler.skipped_runs_alerts_current(USER, [_ref(), _ref("g2")])
        except ConnectionError:
            pass

    [(name, milliseconds)] = [call.args for call in timing.call_args_list]
    assert name == "schedule_skips.run_lookup_ms" and milliseconds >= 0


def test_a_release_after_a_run_that_fails_is_owed_to_the_next_skip(
    tmp_path, runs, mocker: MockerFixture
):
    runs.side_effect = lambda user_id, pairs: [True] * len(pairs)
    mocker.patch.dict(schedule_skips._unreleased, clear=True)
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told"))
        mocker.patch.object(
            scheduler, "release_runs_skipped", side_effect=ConflictError("lost")
        )

        assert scheduler.skipped_runs_alerts_current(USER, [_ref()]) == [False]

    assert schedule_skips._unreleased == {"job-1": "g1"}


@pytest.mark.parametrize("write", ["mark", "confirm"])
def test_a_notice_write_that_loses_every_race_has_no_answer(
    tmp_path, mocker: MockerFixture, write
):
    """Each attempt found the row changed since its read. That is no answer,
    not a refusal: it raises, and the run leaves its alert as it stands."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        if write == "confirm":
            _with_notice(scheduler, _notice("raising"))
        lost = mocker.patch.object(
            scheduler_module, "write_job_if_unchanged", return_value=False
        )

        with pytest.raises(ConflictError):
            if write == "mark":
                scheduler.mark_runs_skipped(USER, graph_args(), _notice())
            else:
                scheduler.confirm_runs_skipped("job-1", USER, "g1")

    assert lost.call_count == 3
    assert all(call.kwargs["timeout"] == 5 for call in lost.call_args_list)


@pytest.mark.parametrize(
    "write, reads",
    [("mark", 2), ("confirm", 2), ("release", 2), ("the send check", 1)],
)
def test_a_notice_writes_reads_take_the_writes_limit(
    tmp_path, mocker: MockerFixture, runs, write, reads
):
    """A write reads the job twice while it holds the jobstore lock, which
    every pause, resume, edit and tick here waits on, and both reads take the
    write's limit, as does the send check's read of each notice. So on
    PostgreSQL a stalled read fails instead of keeping that lock;
    ``jobstore_test`` checks the limit there."""
    seen: list[float | None] = []
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        if write != "mark":
            _with_notice(scheduler, _notice("raising"))
        get_job = scheduler.scheduler.get_job
        read = scheduler_module.stored_job

        def get_job_noting(*args, **kwargs):
            seen.append(READ_TIMEOUT.get())
            return get_job(*args, **kwargs)

        def read_noting(*args, **kwargs):
            seen.append(READ_TIMEOUT.get())
            return read(*args, **kwargs)

        mocker.patch.object(scheduler.scheduler, "get_job", side_effect=get_job_noting)
        mocker.patch.object(scheduler_module, "stored_job", side_effect=read_noting)
        if write == "mark":
            scheduler.mark_runs_skipped(USER, graph_args(), _notice())
        elif write == "confirm":
            scheduler.confirm_runs_skipped("job-1", USER, "g1")
        elif write == "release":
            scheduler.release_runs_skipped("job-1", USER, "g1")
        else:
            assert scheduler.skipped_runs_alerts_current(USER, [_ref()]) == [True]

    assert seen == [5] * reads
    assert READ_TIMEOUT.get() is None


@pytest.mark.parametrize("write", ["mark", "confirm", "release", "the send check"])
def test_a_notice_read_waits_for_a_connection_as_the_pool_is_configured(
    tmp_path, mocker: MockerFixture, monkeypatch: pytest.MonkeyPatch, runs, write
):
    """The scheduler's pool bounds the connection wait of Home's schedule
    check alone. A notice's reads are limited too, but must still finish on a
    busy pool, so the release a run owes isn't lost to it: each of their
    checkouts waits the pool's configured timeout, while the existence read
    on the same pool waits no longer than Home's read timeout."""
    engine = create_engine(
        f"sqlite:///{tmp_path}/jobs.sqlite",
        poolclass=BoundedCheckoutPool,
        pool_size=1,
        max_overflow=0,
        pool_timeout=30,
    )
    aps = BackgroundScheduler()
    aps.add_jobstore(ResilientSQLAlchemyJobStore(engine=engine), STORE)
    aps.start(paused=True)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.scheduler = aps
    monkeypatch.setattr(config, "schedule_read_timeout_seconds", 0.2)
    pool = engine.pool
    checkout = pool._do_get
    waits: list[float] = []

    def checkout_noting():
        waits.append(pool._timeout)
        return checkout()

    try:
        add_graph_job(scheduler)
        if write != "mark":
            _with_notice(scheduler, _notice("raising"))
        mocker.patch.object(pool, "_do_get", side_effect=checkout_noting)
        if write == "mark":
            scheduler.mark_runs_skipped(USER, graph_args(), _notice())
        elif write == "confirm":
            scheduler.confirm_runs_skipped("job-1", USER, "g1")
        elif write == "release":
            scheduler.release_runs_skipped("job-1", USER, "g1")
        else:
            assert scheduler.skipped_runs_alerts_current(USER, [_ref()]) == [True]
        notice_waits = list(waits)
        waits.clear()
        assert scheduler.execution_schedules_exist([("job-1", "graph-1")], USER) == [
            True
        ]

        assert notice_waits and set(notice_waits) == {30}
        assert waits == [0.2]
    finally:
        aps.shutdown(wait=False)
        engine.dispose()


@pytest.mark.parametrize("notice", ["none yet", "a notice"])
def test_the_notice_takes_none_of_the_schedule_size_budget(
    tmp_path, mocker: MockerFixture, notice
):
    """The notice is the scheduler's state, not the owner's: a schedule at
    the size limit, whether saved before the notice existed or carrying one,
    still takes the edit that fixes it."""
    full = graph_args().model_dump(mode="json")
    full.pop("runs_skipped")
    mocker.patch.object(
        scheduler_module.config,
        "max_schedule_payload_values",
        scheduler_module._json_value_count(full),
    )
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler, full)
        if notice == "a notice":
            _with_notice(scheduler, _notice("told"))
        mocker.patch.object(scheduler, "_validate_schedule_inputs")

        edited = scheduler.update_graph_execution_schedule("job-1", USER, input_data={})

        assert edited.schedule_id == "job-1"
    with pytest.raises(ValueError, match="too many items"):
        scheduler_module._check_schedule_size({**full, "one value more": 1})


def test_the_notice_takes_none_of_the_account_storage_budget(
    tmp_path, mocker: MockerFixture
):
    """An owner exactly at the storage limit can still move a schedule saved
    before the notice existed to another timezone: the edit writes an empty
    notice, and that isn't theirs to store."""
    legacy = graph_args().model_dump(mode="json")
    legacy.pop("runs_skipped")
    mocker.patch.object(
        scheduler_module.config,
        "max_schedule_storage_bytes",
        scheduler_module._stored_size(legacy),
    )
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler, legacy)

        moved = scheduler.update_graph_execution_schedule(
            "job-1", USER, user_timezone="Europe/Berlin"
        )

        assert moved.schedule_id == "job-1"


@pytest.mark.parametrize("edit", ["new inputs", "another key"])
def test_new_inputs_or_keys_drop_the_notice(tmp_path, mocker, edit):
    """They may fix what the notice is about, so its alert is out of date and
    a run of the edited schedule that fails tells the owner again. The edit
    sends nothing more: the alert engine finds no notice naming the alert."""
    run_async = mocker.patch.object(scheduler_module, "run_async")
    on_the_old_key = graph_args().model_copy(
        update={"input_credentials": _key("old-key")}
    )
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler, on_the_old_key.model_dump(mode="json"))
        assert scheduler.mark_runs_skipped(USER, on_the_old_key, _notice("told"))
        mocker.patch.object(scheduler, "_validate_schedule_inputs")

        if edit == "new inputs":
            scheduler.update_graph_execution_schedule(
                "job-1", USER, input_data={"topic": "new"}
            )
        else:
            scheduler.update_graph_execution_schedule(
                "job-1", USER, input_credentials=_key("new-key")
            )

        after = stored(scheduler)
        assert after.runs_skipped is None
        assert after.input_credentials == (
            _key("new-key") if edit == "another key" else _key("old-key")
        )
    run_async.assert_not_called()


@pytest.mark.parametrize("edit", [{"name": "Renamed"}, {"cron": "0 7 * * *"}])
def test_a_new_name_or_time_leaves_the_notice_and_its_alert(tmp_path, edit):
    """Neither fixes what the notice is about, so skipping still began when it
    said, and the owner isn't told again."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told"))

        scheduler.update_graph_execution_schedule("job-1", USER, **edit)

        assert stored(scheduler).runs_skipped == _notice("told")


@pytest.mark.parametrize(
    "field, value",
    [("problem", "a_problem_named_later"), ("state", "a_state_named_later")],
)
def test_a_schedule_whose_notice_a_newer_build_wrote_still_reads(
    tmp_path, field, value
):
    """The backend's pods are replaced one at a time, and a release can be
    rolled back, so this build can meet a notice a newer one wrote, with a
    problem or a state it has no name for. A problem is kept, and the page
    shows it as nothing; a state reads as no notice, so it never stops a
    retell, and its alert is out of date. A pause keeps the notice for the
    build that can read it, and the schedule still deletes."""
    notice = {**_notice("told").model_dump(mode="json"), field: value}
    kwargs = {**graph_args().model_dump(mode="json"), "runs_skipped": notice}
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler, kwargs)

        read = stored(scheduler)
        if field == "state":
            assert read.runs_skipped is None
        else:
            assert read.runs_skipped is not None
            assert read.runs_skipped.problem == value
        assert read.skipped_runs is None
        assert pause(scheduler) is True
        job = scheduler.scheduler.get_job("job-1", jobstore=STORE)
        assert job is not None and job.kwargs["runs_skipped"] == notice
        scheduler.delete_graph_execution_schedule("job-1", USER)

        assert scheduler.scheduler.get_job("job-1", jobstore=STORE) is None


def test_a_notice_this_build_cannot_read_at_all_reads_as_none(tmp_path):
    """One with no generation names no alert either: the schedule lists,
    pauses and deletes as one with no notice."""
    kwargs = {
        **graph_args().model_dump(mode="json"),
        "runs_skipped": {"problem": "key_removed"},
    }
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler, kwargs)

        assert stored(scheduler).runs_skipped is None
        assert GraphExecutionJobArgs(**kwargs).runs_skipped is None
        assert pause(scheduler) is True
        scheduler.delete_graph_execution_schedule("job-1", USER)

        assert scheduler.scheduler.get_job("job-1", jobstore=STORE) is None


def test_a_retried_create_after_a_skipped_run_still_returns_its_schedule(tmp_path):
    """The notice is state the scheduler set, like the next run time: a
    create sent again still matches the schedule it made."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told"))
        trigger = _build_trigger(cron=CRON, run_at=None, user_timezone="UTC")

        replayed = scheduler._replayed_graph_schedule(graph_args(), trigger)

        assert replayed is not None and replayed.id == "job-1"


# Forced-order races, as in ``scheduler_write_race_test.py``: the notice's
# writer is stopped just after its read, the other writer is let in, and the
# test checks it waited for the jobstore lock and both changes are on the job.
_NEW_INPUTS = {"topic": "new"}


def test_an_edit_during_a_notice_write_is_not_undone(tmp_path):
    """A run is writing its notice when the owner's edit arrives. The edit
    waits, then lands on the job the notice is on: its inputs stay, and the
    notice is dropped."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)

        waited = _race(
            scheduler,
            lambda: scheduler.mark_runs_skipped(USER, graph_args(), _notice()),
            lambda: scheduler.update_graph_execution_schedule(
                "job-1", USER, input_data=_NEW_INPUTS
            ),
            seam="read",
        )

        after = stored(scheduler)
    assert waited, "the edit did not wait for the notice's write"
    assert after.input_data == _NEW_INPUTS
    assert after.runs_skipped is None


def test_an_archive_pause_during_a_notice_write_keeps_its_mark(tmp_path):
    """Written back from the stale read, the kwargs would drop the archive's
    mark, and re-hiring the expert would leave the schedule paused."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)

        waited = _race(
            scheduler,
            lambda: scheduler.mark_runs_skipped(USER, graph_args(), _notice()),
            lambda: pause(scheduler, for_expert_archive=True),
            seam="read",
        )

        after = stored(scheduler)
    assert waited, "the pause did not wait for the notice's write"
    assert after.paused_by_expert_archive
    assert after.runs_skipped == _notice()


@pytest.mark.parametrize(
    "move, before, after",
    [
        ("confirm", "raising", _notice("told")),
        ("release", "told", _notice("released")),
    ],
)
def test_an_archive_pause_while_a_run_moves_the_notice_keeps_its_mark(
    tmp_path, move, before, after
):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice(before))
        moves = {
            "confirm": scheduler.confirm_runs_skipped,
            "release": scheduler.release_runs_skipped,
        }

        waited = _race(
            scheduler,
            lambda: moves[move]("job-1", USER, "g1"),
            lambda: pause(scheduler, for_expert_archive=True),
            seam="read",
        )

        moved = stored(scheduler)
    assert waited, f"the pause did not wait for the notice's {move}"
    assert moved.paused_by_expert_archive
    assert moved.runs_skipped == after


# Two scheduler processes on one jobstore: the lock is per process, and a pod
# and its replacement can overlap. ``there`` is the other process, on the same
# SQLite file with a lock of its own, and saves between this one's read for its
# notice and its write.


def _the_other_process_saves_on_first_read(mocker, there, **saves) -> None:
    read = scheduler_module.stored_job
    saved: list[bool] = []

    def read_then_the_other_saves(store, job_id):
        found = read(store, job_id)
        if not saved:
            saved.append(True)
            there.update_graph_execution_schedule("job-1", USER, **saves)
        return found

    mocker.patch.object(there, "_validate_schedule_inputs")
    mocker.patch.object(
        scheduler_module, "stored_job", side_effect=read_then_the_other_saves
    )


@pytest.mark.parametrize(
    "saves, written",
    [({"name": "Renamed"}, True), ({"input_data": {"topic": "new"}}, False)],
    ids=["a rename", "new inputs"],
)
def test_a_notice_write_never_reverts_what_another_scheduler_process_saved(
    tmp_path, mocker, saves, written
):
    """The write loses its compare-and-set, reads again and decides again, so
    the other process's save stays. After a rename the notice is written;
    after new inputs it isn't, being about inputs the schedule no longer
    has."""
    with sqlite_scheduler(tmp_path) as here, sqlite_scheduler(tmp_path) as there:
        add_graph_job(here)
        _the_other_process_saves_on_first_read(mocker, there, **saves)

        assert here.mark_runs_skipped(USER, graph_args(), _notice()) is written

        after = stored(here)
    if written:
        assert (after.agent_name, after.runs_skipped) == ("Renamed", _notice())
    else:
        assert (after.input_data, after.runs_skipped) == ({"topic": "new"}, None)


def test_a_notice_move_never_reverts_what_another_scheduler_process_saved(
    tmp_path, mocker
):
    with sqlite_scheduler(tmp_path) as here, sqlite_scheduler(tmp_path) as there:
        add_graph_job(here)
        _with_notice(here, _notice("raising"))
        _the_other_process_saves_on_first_read(mocker, there, name="Renamed")

        assert here.confirm_runs_skipped("job-1", USER, "g1") is True

        after = stored(here)
    assert (after.agent_name, after.runs_skipped) == ("Renamed", _notice("told"))
