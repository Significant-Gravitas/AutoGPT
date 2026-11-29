"""A graph schedule's skipped-runs notice (#17245), against a real APScheduler.

The notice lives in the job's own kwargs. A run that fails the workflow's
checks writes it before raising its alert, only while the schedule (notice
included) is as that run read it, and marks it ``told`` once the alert is
raised. A run that starts marks it ``withdrawing``, then drops it. An edit of
the inputs or keys marks it ``withdrawing`` and withdraws its alert; a delete
withdraws its alert. Every write names the notice's generation, so none takes
over a newer run's notice. The fire path is in ``schedule_skips_test.py``, and
the whole of it, on the database, in ``schedule_skips_db_test.py``.
"""

import asyncio
import threading
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from pytest_mock import MockerFixture

from backend.data.model import CredentialsMetaInput
from backend.executor import schedule_skips
from backend.executor import scheduler as scheduler_module
from backend.executor.schedule_skip_notice import NoticeState, RunsSkipped
from backend.executor.scheduler import GraphExecutionJobArgs, _build_trigger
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


def _notice(
    state: NoticeState = "raising",
    generation: str = "g1",
    replaced: Sequence[str] = (),
    run_started: bool = False,
) -> RunsSkipped:
    return RunsSkipped(
        problem="key_removed",
        fingerprint="f1",
        since=datetime(2026, 11, 28, 9, tzinfo=timezone.utc),
        generation=generation,
        state=state,
        replaced=list(replaced),
        run_started=run_started,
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
def alerts(mocker: MockerFixture) -> Iterator[AsyncMock]:
    """The alert store the scheduler withdraws from, reached the way the
    service does: through ``run_async`` onto an event loop."""
    loop = asyncio.new_event_loop()
    resolve = AsyncMock(return_value=True)
    mocker.patch(
        "backend.executor.schedule_skips.get_database_manager_async_client",
        return_value=SimpleNamespace(resolve_alert_condition=resolve),
    )
    mocker.patch.object(
        scheduler_module,
        "run_async",
        side_effect=lambda coro, **_: loop.run_until_complete(coro),
    )
    yield resolve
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
    """It read a notice an edit had marked ``withdrawing``, and a run started
    on it since. Its notice would carry on the period that run ended."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("withdrawing"))
        read_before_the_run = graph_args().model_copy(
            update={"runs_skipped": _notice("withdrawing")}
        )
        assert scheduler.release_runs_skipped("job-1", USER, "g1") is True

        written = scheduler.mark_runs_skipped(
            USER, read_before_the_run, _notice(generation="g2", replaced=["g1"])
        )

        assert written is False
        assert stored(scheduler).runs_skipped == _notice(
            "withdrawing", run_started=True
        )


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


def test_a_confirm_forgets_the_replaced_generations_whose_alerts_were_withdrawn(
    tmp_path,
):
    """One whose withdrawal failed stays, for a later run to withdraw. Sent
    again after its answer was lost, the confirm answers as it did."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice(replaced=["g0", "gx"]))

        for _ in range(2):
            assert scheduler.confirm_runs_skipped("job-1", USER, "g1", withdrawn=["g0"])
            assert stored(scheduler).runs_skipped == _notice("told", replaced=["gx"])


@pytest.mark.parametrize(
    "before, generation, confirmed, after",
    [
        ("raising", "g1", True, "told"),
        ("told", "g1", True, "told"),
        # A run started, or the inputs changed, while the alert was raised.
        ("withdrawing", "g1", False, "withdrawing"),
        ("raising", "another", False, "raising"),
    ],
)
def test_only_the_notice_of_the_alert_raised_is_marked_told(
    tmp_path, before, generation, confirmed, after
):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice(before))

        assert scheduler.confirm_runs_skipped("job-1", USER, generation) is confirmed

        stays = stored(scheduler).runs_skipped
        assert stays is not None and stays.state == after


def test_a_run_that_starts_withdraws_then_drops_only_its_own_notice(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told"))

        assert scheduler.release_runs_skipped("job-1", USER, "another") is False
        assert scheduler.clear_runs_skipped("job-1", USER, "another") is False
        assert scheduler.release_runs_skipped("job-1", USER, "g1") is True
        assert stored(scheduler).runs_skipped == _notice(
            "withdrawing", run_started=True
        )
        assert scheduler.clear_runs_skipped("job-1", USER, "g1") is True

        assert stored(scheduler).runs_skipped is None
        assert scheduler.clear_runs_skipped("job-1", USER, "g1") is False


def test_a_release_notes_the_run_on_a_notice_already_withdrawing(tmp_path):
    """An edit marked it ``withdrawing``; the run that starts after it still
    notes itself, so a skip after that run starts a new period. Sent again,
    the release answers as it did."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("withdrawing"))

        assert scheduler.release_runs_skipped("job-1", USER, "g1") is True
        assert scheduler.release_runs_skipped("job-1", USER, "g1") is True

        assert stored(scheduler).runs_skipped == _notice(
            "withdrawing", run_started=True
        )


_RAISED = datetime(2026, 11, 28, 9, 30, tzinfo=timezone.utc)


def _ref(generation: str = "g1", schedule_id: str = "job-1") -> ScheduleSkippedAlertRef:
    return ScheduleSkippedAlertRef(
        schedule_id=schedule_id, generation=generation, raised_at=_RAISED
    )


@pytest.fixture
def runs(alerts, mocker: MockerFixture) -> AsyncMock:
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
        (_notice("withdrawing"), False),
        (_notice("told", generation="g2", replaced=["g1"]), False),
        (None, False),
    ],
    ids=["raising", "told", "withdrawing", "replaced", "no notice"],
)
def test_an_alert_is_current_while_its_notice_names_it_raising_or_told(
    tmp_path, runs, notice, current
):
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

        assert stored(scheduler).runs_skipped == _notice(
            "withdrawing", run_started=True
        )
    runs.assert_awaited_once_with(USER, [("job-1", _RAISED)])


def test_each_alert_is_answered_in_the_order_asked(tmp_path, runs):
    """One call for a send's alerts, each answered for itself: the current
    one, a generation the notice replaced, and one of another schedule."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told", generation="g2", replaced=["g1"]))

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


@pytest.mark.parametrize("notice", ["none yet", "a notice"])
def test_the_notice_takes_none_of_the_schedule_size_budget(
    tmp_path, alerts, mocker: MockerFixture, notice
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
            _with_notice(scheduler, _notice("told", replaced=["g0"]))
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
def test_new_inputs_or_keys_withdraw_the_notice_and_its_alert(
    tmp_path, alerts, mocker, edit
):
    """They may fix what the notice is about. It stays, withdrawing, so the
    next run finishes the withdrawal if this one fails."""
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
        assert after.runs_skipped == _notice("withdrawing")
        assert after.input_credentials == (
            _key("new-key") if edit == "another key" else _key("old-key")
        )
    alerts.assert_awaited_once_with(USER, "schedule_skipped:job-1:g1")


@pytest.mark.parametrize("edit", [{"name": "Renamed"}, {"cron": "0 7 * * *"}])
def test_a_new_name_or_time_leaves_the_notice_and_its_alert(tmp_path, alerts, edit):
    """Neither fixes what the notice is about, so skipping still began when it
    said, and the owner isn't told again."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told"))

        scheduler.update_graph_execution_schedule("job-1", USER, **edit)

        assert stored(scheduler).runs_skipped == _notice("told")
    alerts.assert_not_awaited()


def test_deleting_a_schedule_withdraws_the_alert_of_its_notice(tmp_path, alerts):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("raising"))

        scheduler.delete_graph_execution_schedule("job-1", USER)

    alerts.assert_awaited_once_with(USER, "schedule_skipped:job-1:g1")


@pytest.mark.parametrize("change", ["inputs edited", "deleted"])
def test_an_edit_or_delete_withdraws_every_alert_its_notice_names(
    tmp_path, alerts, mocker, change
):
    """Its own, and the one it replaced whose withdrawal failed."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told", replaced=["g0"]))
        mocker.patch.object(scheduler, "_validate_schedule_inputs")

        if change == "deleted":
            scheduler.delete_graph_execution_schedule("job-1", USER)
        else:
            scheduler.update_graph_execution_schedule(
                "job-1", USER, input_data={"topic": "new"}
            )

    assert [call.args for call in alerts.await_args_list] == [
        (USER, "schedule_skipped:job-1:g1"),
        (USER, "schedule_skipped:job-1:g0"),
    ]


def test_a_delete_whose_first_withdrawal_fails_still_withdraws_the_rest(
    tmp_path, alerts
):
    """Each alert is withdrawn on its own: one that fails doesn't leave the
    others live about a schedule that is gone."""
    alerts.side_effect = [ConnectionError("database manager out"), True]
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _with_notice(scheduler, _notice("told", replaced=["g0"]))

        scheduler.delete_graph_execution_schedule("job-1", USER)

    assert [call.args for call in alerts.await_args_list] == [
        (USER, "schedule_skipped:job-1:g1"),
        (USER, "schedule_skipped:job-1:g0"),
    ]


@pytest.mark.parametrize("change", ["inputs edited", "deleted"])
def test_an_edit_or_delete_answers_though_the_withdrawal_hangs(
    tmp_path, mocker: MockerFixture, change
):
    """The withdrawal waits on the database manager. Past its time limit the
    edit or delete answers while the withdrawal is still held: the job is
    already written, and the next run finishes the withdrawal from the
    notice. Checked by what happened, not in what order, so a slow runner
    can't fail it."""
    loop = asyncio.new_event_loop()
    serving = threading.Thread(target=loop.run_forever, daemon=True)
    serving.start()
    release, started, ended = threading.Event(), threading.Event(), threading.Event()
    # Every start, end and answer, in the order they happened, from both
    # threads (``list.append`` is atomic).
    events: list[str] = []

    async def hangs(user_id: str, cause_key: str) -> bool:
        events.append("withdrawal started")
        started.set()
        try:
            await asyncio.to_thread(release.wait, 30)
        finally:
            events.append("withdrawal ended")  # Cancelled counts as ended too.
            ended.set()
        return True

    async def settle() -> None:
        """Every task left on the loop, the held withdrawal included."""
        here = asyncio.current_task()
        await asyncio.gather(
            *(task for task in asyncio.all_tasks() if task is not here),
            return_exceptions=True,
        )

    mocker.patch(
        "backend.executor.schedule_skips.get_database_manager_async_client",
        return_value=SimpleNamespace(resolve_alert_condition=hangs),
    )
    mocker.patch.object(scheduler_module, "get_event_loop", return_value=loop)
    mocker.patch.object(scheduler_module, "_SKIP_ALERT_TIMEOUT_SECONDS", 0.2)
    answered: list[object] = []
    left_running: list[str] = []
    failure: BaseException | None = None
    try:
        with sqlite_scheduler(tmp_path) as scheduler:
            add_graph_job(scheduler)
            _with_notice(scheduler, _notice("told"))
            mocker.patch.object(scheduler, "_validate_schedule_inputs")

            def act() -> None:
                try:
                    if change == "deleted":
                        scheduler.delete_graph_execution_schedule("job-1", USER)
                    else:
                        scheduler.update_graph_execution_schedule(
                            "job-1", USER, input_data={"topic": "new"}
                        )
                    answered.append("answered")
                    events.append("answered")
                except BaseException as e:
                    answered.append(e)

            request = threading.Thread(target=act, daemon=True)
            request.start()
            try:
                # A request held for the withdrawal would wait out its 30 s.
                request.join(10)
                assert answered == ["answered"], "it waited on the withdrawal"
                assert started.wait(10), "it never started withdrawing the alert"
                assert not ended.is_set(), "the withdrawal ended though held"
                if change == "inputs edited":
                    # The notice still leads to the alert it could not withdraw.
                    assert stored(scheduler).runs_skipped == _notice("withdrawing")
            except BaseException as e:
                failure = e
            finally:
                # The request stops before the scheduler it calls closes.
                release.set()
                request.join(30)
                if request.is_alive():
                    left_running.append("the edit or delete")
    finally:
        # Each step runs whether or not the one before it timed out.
        release.set()
        try:
            asyncio.run_coroutine_threadsafe(settle(), loop).result(30)
        except TimeoutError:
            left_running.append("the withdrawal")
        finally:
            loop.call_soon_threadsafe(loop.stop)
            serving.join(30)
            if serving.is_alive():
                left_running.append("the event loop")
            else:
                loop.close()
    # Reported even when an assertion failed, with that failure as its cause.
    if left_running:
        raise AssertionError(
            f"still running after the test: {left_running}"
        ) from failure
    if failure is not None:
        raise failure
    # The request answered before the withdrawal ended: it never waited for
    # it. Whether the withdrawal had started by then is up to the runner.
    assert events.index("answered") < events.index("withdrawal ended"), events
    assert "withdrawal started" in events, events


@pytest.mark.parametrize(
    "field, value",
    [("problem", "a_problem_named_later"), ("state", "a_state_named_later")],
)
def test_a_schedule_whose_notice_a_newer_build_wrote_still_reads(
    tmp_path, alerts, field, value
):
    """The backend's pods are replaced one at a time, and a release can be
    rolled back, so this build can meet a notice a newer one wrote, with a
    problem or a state it has no name for. The notice keeps its generations,
    so a delete still withdraws its alerts: a state read as ``withdrawing``,
    which never stops a retell, and a problem the page shows as nothing. A
    pause keeps the notice for the build that can read it."""
    notice = {**_notice("told", replaced=["g0"]).model_dump(mode="json"), field: value}
    kwargs = {**graph_args().model_dump(mode="json"), "runs_skipped": notice}
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler, kwargs)

        read = stored(scheduler)
        assert read.runs_skipped is not None
        assert (read.runs_skipped.generation, read.runs_skipped.replaced) == (
            "g1",
            ["g0"],
        )
        assert read.runs_skipped.state == (
            "withdrawing" if field == "state" else "told"
        )
        assert read.skipped_runs is None
        assert pause(scheduler) is True
        job = scheduler.scheduler.get_job("job-1", jobstore=STORE)
        assert job is not None and job.kwargs["runs_skipped"] == notice
        scheduler.delete_graph_execution_schedule("job-1", USER)

        assert scheduler.scheduler.get_job("job-1", jobstore=STORE) is None
    assert [call.args for call in alerts.await_args_list] == [
        (USER, "schedule_skipped:job-1:g1"),
        (USER, "schedule_skipped:job-1:g0"),
    ]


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


def test_a_schedule_without_a_notice_withdraws_nothing(tmp_path, mocker):
    """It can't have an alert, and an edit or delete waits on no extra call."""
    run_async = mocker.patch.object(scheduler_module, "run_async", MagicMock())
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        mocker.patch.object(scheduler, "_validate_schedule_inputs")

        scheduler.update_graph_execution_schedule(
            "job-1", USER, input_data={"topic": "new"}
        )
        scheduler.delete_graph_execution_schedule("job-1", USER)

    run_async.assert_not_called()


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


def test_an_edit_during_a_notice_write_is_not_undone(tmp_path, mocker):
    """A run is writing its notice when the owner's edit arrives. The edit
    waits, then lands on the job the notice is on: its inputs stay, the
    notice starts withdrawing, and the edit withdraws that notice's alert."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        withdrawn = mocker.patch.object(scheduler, "_withdraw_skip_alert")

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
    assert after.runs_skipped == _notice("withdrawing")
    [edited] = [call.args[0] for call in withdrawn.call_args_list]
    assert edited.runs_skipped == _notice()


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
        ("release", "told", _notice("withdrawing", run_started=True)),
        ("clear", "withdrawing", None),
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
            "clear": scheduler.clear_runs_skipped,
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


def test_a_run_cannot_write_its_notice_on_a_schedule_being_deleted(tmp_path):
    """Read outside the lock, the job could gain the notice between the
    delete's read and its removal: the run would raise its alert on a notice
    the delete never saw, and the alert would outlive the schedule."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        written: list[bool] = []

        waited = _race(
            scheduler,
            lambda: scheduler.delete_graph_execution_schedule("job-1", USER),
            lambda: written.append(
                scheduler.mark_runs_skipped(USER, graph_args(), _notice())
            ),
            seam="read",
        )

    assert waited, "the notice's write did not wait for the delete"
    # Refused, so the run never raises an alert about the deleted schedule.
    assert written == [False]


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
