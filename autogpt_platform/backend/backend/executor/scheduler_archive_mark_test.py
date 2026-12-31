"""The archive's mark on a graph schedule (#14577), against a real APScheduler.

Re-hiring an expert resumes the schedules its archive paused and no others, so
the scheduler has to tell those pauses apart from every other kind. The mark
lives in the job's own kwargs. These check who sets it, who clears it, and that
a job stored without it reads as unmarked. Races between the writers are in
``scheduler_write_race_test.py``; the archive and re-hire flows run end to end
in ``api/features/experts/rehire_schedules_test.py``.
"""

import asyncio
import pickle
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from apscheduler.triggers.base import BaseTrigger
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger

from backend.data import expert_workflow_lock
from backend.executor import scheduler as scheduler_module
from backend.executor.scheduler import (
    GraphExecutionJobArgs,
    _ExpertSelection,
    _installed_workflows,
    _platform_database,
    execute_graph,
)
from backend.executor.scheduler_jobstore_test_helpers import (
    CRON,
    STORE,
    USER,
    add_graph_job,
    graph_args,
    pause,
    resume,
    sqlite_scheduler,
    stored,
)
from backend.executor.scheduler_models import WorkflowRemovalReceipt
from backend.util.exceptions import ConflictError, NotFoundError
from backend.util.json import dumps as json_dumps
from backend.util.testing import cancel_left_running


def _selection(info, workflow_id: str = "install"):
    assert info.expert_id and info.fingerprint
    return _ExpertSelection(info.expert_id, workflow_id, info.fingerprint)


def _expected(info) -> tuple[str, str, str]:
    return (info.expert_id, info.graph_id, info.fingerprint)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "state",
    [
        "active",
        "removed",
        "reinstalled",
        "paused",
        "expired",
        "lease_lost_at_write",
        "paused_at_write",
        "sibling_removed_during_write",
        "wrong_workflow",
        "cancelled",
    ],
)
async def test_delayed_resume_checks_the_current_installation(
    tmp_path, mocker, monkeypatch, state
):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert pause(scheduler)
        selected = stored(scheduler)
        # The platform rows are separate from this real SQLite jobstore.
        monkeypatch.setenv("DIRECT_URL", "postgresql://db/platform?schema=tenant")
        engine = mocker.patch("backend.data.expert_workflow_lock._engine")
        connection = engine.return_value.begin.return_value.__enter__.return_value
        connection.execute.return_value.scalars.return_value = (
            [] if state == "paused_at_write" else ["install"]
        )
        guard = mocker.MagicMock()
        guard.__aenter__.return_value.refresh = mocker.AsyncMock(
            return_value=state != "expired"
        )
        trigger_lock = mocker.patch(
            "backend.executor.scheduler.workflow_trigger_lock", return_value=guard
        )
        held = mocker.patch(
            "backend.executor.scheduler.lease_held",
            return_value=state != "lease_lost_at_write",
        )
        workflow = mocker.Mock(
            id="new" if state == "reinstalled" else "install",
            graph_id=selected.graph_id,
        )
        if state == "wrong_workflow":
            workflow.graph_id = "other-graph"
        expert = mocker.Mock(
            is_archived=False,
            schedules_paused_at=1 if state == "paused" else None,
            workflows=[] if state == "removed" else [workflow],
        )
        if state == "sibling_removed_during_write":
            # Removal holds the other installation's row lock. After it
            # commits, the shared-lock query returns only this installation.
            expert.workflows.append(mocker.Mock(id="other", graph_id=selected.graph_id))
        db = mocker.patch("backend.executor.scheduler.experts_db")
        db.return_value.get_expert = mocker.AsyncMock(return_value=expert)
        resume = scheduler._resume_expert_schedule(
            USER, selected.id, _selection(selected)
        )
        if state == "cancelled":
            started = asyncio.Event()
            release = asyncio.Event()

            async def delayed(write):
                started.set()
                await release.wait()
                return write()

            # The module's own handle: asyncio.to_thread itself is shared by
            # every test running on this loop.
            mocker.patch("backend.executor.scheduler._to_thread", delayed)
            task = asyncio.create_task(resume)
            try:
                await asyncio.wait_for(started.wait(), timeout=5)
                task.cancel()
                await asyncio.sleep(0)
                guard.__aexit__.assert_not_awaited()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                # Never leave the resume writing to a jobstore that is shut.
                release.set()
                await cancel_left_running(task)
            guard.__aexit__.assert_awaited_once()
            assert stored(scheduler).next_run_time
        elif state == "wrong_workflow":
            with pytest.raises(NotFoundError):
                await resume
            assert not stored(scheduler).next_run_time
        elif state == "active":
            assert await resume
            assert stored(scheduler).next_run_time
            assert engine.call_args.args[0] == "postgresql://db/platform"
            assert "tenant." in str(connection.execute.call_args.args[0])
            held.assert_called_once_with(guard.__aenter__.return_value)
            # It waits on a Scheduler RPC thread: only as long as a create,
            # and not at all for a removal.
            trigger_lock.assert_called_once_with(
                USER,
                selected.expert_id,
                expert_workflow_lock.CREATE_LEASE_WAIT_SECONDS,
                yield_to_removal=True,
            )
        else:
            with pytest.raises(ConflictError):
                await resume
            assert not stored(scheduler).next_run_time


@pytest.mark.parametrize(
    "change",
    [
        {"expert_id": "other"},
        {"generation": "new"},
        {"input_data": {"count": 2}},
        {"input_credentials": {}, "graph_version": 2},
    ],
)
def test_an_expert_resume_never_changes_a_replacement(tmp_path, change):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert pause(scheduler)
        selected = stored(scheduler)
        scheduler.scheduler.remove_job(selected.id, jobstore=STORE)
        replacement = graph_args().model_copy(update=change)
        add_graph_job(scheduler, kwargs=replacement.model_dump(mode="json"))

        assert pause(scheduler)
        assert stored(scheduler).fingerprint != selected.fingerprint
        with pytest.raises(NotFoundError):
            scheduler._resume_schedule(selected.id, USER, expected=_expected(selected))
        assert not stored(scheduler).next_run_time


def test_an_expert_resume_never_restarts_a_schedule_edited_in_place(tmp_path):
    """The owner was shown the paused schedule, then its cadence was edited
    under the same id and generation. Resuming what they were shown is
    refused, and the edited schedule stays paused."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert pause(scheduler)
        shown = stored(scheduler)

        scheduler.update_graph_execution_schedule("job-1", USER, cron="0 18 * * *")

        edited = stored(scheduler)
        assert (edited.id, edited.generation) == (shown.id, shown.generation)
        assert edited.cron == "0 18 * * *"
        assert not edited.next_run_time
        assert edited.fingerprint != shown.fingerprint
        with pytest.raises(NotFoundError):
            scheduler._resume_schedule(shown.id, USER, expected=_expected(shown))
        assert not stored(scheduler).next_run_time


@pytest.mark.parametrize(
    "before", ["running", "archive", "owner", "later-pause", "rename"]
)
def test_undo_a_workflow_removal_requires_its_own_receipt(tmp_path, before):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        if before in ("owner", "archive"):
            scheduler.pause_execution_schedule(
                "job-1", USER, for_expert_archive=before == "archive"
            )
        # The caller never receives the answer to this RPC.
        scheduler.pause_execution_schedule("job-1", USER, removal_id="first")
        assert not stored(scheduler).next_run_time
        assert not stored(scheduler).paused_by_expert_archive
        if before == "rename":
            scheduler.update_graph_execution_schedule("job-1", USER, name="Other name")
        if before == "later-pause":
            scheduler.pause_execution_schedule("job-1", USER)
        assert not scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="different"
        )
        scheduler.resume_execution_schedule("job-1", USER, undo_removal="first")
        job = stored(scheduler)
        assert bool(job.next_run_time) is (before in ("running", "rename"))
        assert job.paused_by_expert_archive is (before == "archive")
        assert not scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="first"
        )


def test_a_pause_that_lands_after_its_undo_is_a_no_op(tmp_path):
    """The removal stopped waiting for a pause and undid it before the
    Scheduler wrote it. The pause arriving afterwards must not stop the
    workflow, which is still installed."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)

        assert not scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="late"
        )
        assert not scheduler.pause_execution_schedule("job-1", USER, removal_id="late")
        assert stored(scheduler).next_run_time
        # An edit keeps the record, and only that removal's pause is refused.
        scheduler.update_graph_execution_schedule("job-1", USER, name="Other name")
        assert not scheduler.pause_execution_schedule("job-1", USER, removal_id="late")
        assert stored(scheduler).next_run_time
        assert scheduler.pause_execution_schedule("job-1", USER, removal_id="next")
        assert not stored(scheduler).next_run_time


def test_a_removal_retry_takes_over_the_failed_attempts_receipt(tmp_path):
    """A failed attempt's undo can still be on its way when a retry finds the
    job paused. Once the retry commits, that late undo must not restart it;
    had the retry failed, its own undo restarts it."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="first", removal_workflow="wf-1"
        )

        assert scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="retry", removal_workflow="wf-1"
        )

        assert not scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="first"
        )
        assert not stored(scheduler).next_run_time
        assert scheduler.resume_execution_schedule("job-1", USER, undo_removal="retry")
        assert stored(scheduler).next_run_time


@pytest.mark.parametrize("install", [False, True])
def test_a_removal_never_takes_over_another_installations_receipt(tmp_path, install):
    """A committed removal of one installation left its receipt on a job it
    paused, and on its install-time job a marker, as when the delete never
    landed. A removal of another installation of the same graph that then
    fails must not restart the job or clear the marker on undo."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert scheduler.pause_execution_schedule(
            "job-1",
            USER,
            removal_id="committed",
            removing_install=install,
            removal_workflow="wf-a",
        )

        assert not scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="failed", removal_workflow="wf-b"
        )
        assert not scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="failed"
        )

        assert not stored(scheduler).next_run_time
        kwargs = scheduler.scheduler.get_job("job-1", jobstore=STORE).kwargs
        assert kwargs["_workflow_removal"][0] == "committed"
        if install:
            with pytest.raises(ConflictError):
                resume(scheduler)
            assert not stored(scheduler).next_run_time


@pytest.mark.parametrize("install", [False, True])
def test_a_removal_keeps_another_installations_receipt_for_its_undo(tmp_path, install):
    """A removal of one installation failed, and its undo arrives only after
    a removal of another installation of the graph swept the job. The sweep
    leaves the first removal's receipt, and on its install-time job its
    marker, so that late undo still restarts the job; the second removal's
    undo does not."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert scheduler.pause_execution_schedule(
            "job-1",
            USER,
            removal_id="first",
            removing_install=install,
            removal_workflow="wf-a",
        )
        receipt = scheduler.scheduler.get_job("job-1", jobstore=STORE).kwargs[
            "_workflow_removal"
        ]

        assert not scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="second", removal_workflow="wf-b"
        )

        kwargs = scheduler.scheduler.get_job("job-1", jobstore=STORE).kwargs
        assert not stored(scheduler).next_run_time
        assert kwargs["_workflow_removal"] == receipt
        assert stored(scheduler).removal_pending is install
        assert not scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="second"
        )
        assert not stored(scheduler).next_run_time
        assert stored(scheduler).removal_pending is install
        assert scheduler.resume_execution_schedule("job-1", USER, undo_removal="first")
        assert stored(scheduler).next_run_time
        assert not stored(scheduler).removal_pending


@pytest.mark.parametrize("outcome", ["committed", "undone"])
def test_another_installations_late_undo_leaves_an_install_job_mid_removal(
    tmp_path, outcome
):
    """A failed removal of one installation paused the install-time job of
    another, whose own removal then marks it. That removal decides the job:
    the late undo hands it the receipt, so the job is deleted once the unlink
    commits and restarted if its undo comes instead."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="other", removal_workflow="wf-a"
        )
        assert not scheduler.pause_execution_schedule(
            "job-1",
            USER,
            removal_id="own",
            removing_install=True,
            removal_workflow="wf-b",
        )

        assert not scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="other"
        )
        assert not stored(scheduler).next_run_time
        assert stored(scheduler).removal_pending
        if outcome == "committed":
            scheduler.delete_graph_execution_schedule(
                "job-1",
                USER,
                paused_by_removal="own",
                generation=stored(scheduler).generation,
            )
            assert scheduler.scheduler.get_job("job-1", jobstore=STORE) is None
        else:
            assert scheduler.resume_execution_schedule(
                "job-1", USER, undo_removal="own"
            )
            assert stored(scheduler).next_run_time
            assert not stored(scheduler).removal_pending


def test_a_committed_removal_deletes_its_install_job_under_another_receipt(
    tmp_path,
):
    """Another installation's removal paused the install-time job first, and
    its undo has not come. Once this removal's unlink commits, its delete
    still removes the job it marked."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="other", removal_workflow="wf-a"
        )
        scheduler.pause_execution_schedule(
            "job-1",
            USER,
            removal_id="own",
            removing_install=True,
            removal_workflow="wf-b",
        )

        scheduler.delete_graph_execution_schedule(
            "job-1",
            USER,
            paused_by_removal="own",
            generation=stored(scheduler).generation,
        )

        assert scheduler.scheduler.get_job("job-1", jobstore=STORE) is None


def test_a_removal_retry_leaves_a_job_someone_else_paused(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert pause(scheduler)

        assert not scheduler.pause_execution_schedule("job-1", USER, removal_id="r")

        assert not scheduler.resume_execution_schedule("job-1", USER, undo_removal="r")
        assert not stored(scheduler).next_run_time


@pytest.mark.parametrize(
    "case",
    [
        "paused",
        "owner-paused-first",
        "replaced-running",
        "replaced-other-graph",
        "replaced-other-removal",
        "replaced-owner-paused",
    ],
)
def test_post_unlink_cleanup_deletes_only_the_job_removal_paused(tmp_path, case):
    """Cleanup runs after the unlink commits, by when the id can name a newer
    job. Only the job removal paused is deleted."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(
            scheduler, {**graph_args().model_dump(mode="json"), "generation": "g1"}
        )
        if case == "owner-paused-first":
            pause(scheduler)
        scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="mine", generation="g1", removing_install=True
        )
        if case.startswith("replaced"):
            scheduler.scheduler.remove_job("job-1", jobstore=STORE)
            kwargs = graph_args().model_dump(mode="json")
            kwargs["generation"] = "g2"
            if case == "replaced-other-graph":
                kwargs["graph_id"] = "another-graph"
            add_graph_job(scheduler, kwargs)
            if case == "replaced-other-graph":
                pause(scheduler)
            elif case == "replaced-other-removal":
                scheduler.pause_execution_schedule(
                    "job-1", USER, removal_id="theirs", generation="g2"
                )
            elif case == "replaced-owner-paused":
                # Same owner and graph, paused, no receipt: only its
                # generation tells it apart.
                pause(scheduler)

        def cleanup():
            return scheduler.delete_graph_execution_schedule(
                "job-1",
                USER,
                paused_by_removal="mine",
                graph_id="graph-1",
                generation="g1",
            )

        if case.startswith("replaced"):
            with pytest.raises(NotFoundError):
                cleanup()
            assert stored(scheduler).id == "job-1"
        else:
            cleanup()
            assert scheduler.scheduler.get_job("job-1", jobstore=STORE) is None


def test_a_removal_pause_leaves_a_newer_job_under_the_id_alone(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(
            scheduler, {**graph_args().model_dump(mode="json"), "generation": "g2"}
        )

        with pytest.raises(NotFoundError):
            scheduler.pause_execution_schedule(
                "job-1", USER, removal_id="r", generation="g1"
            )

        assert stored(scheduler).next_run_time


def test_a_delayed_legacy_removal_pause_leaves_a_newer_job_alone(tmp_path):
    """A removal listed a legacy job, which has no generation. By the time its
    pause lands the id names a newer job, which has one."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(
            scheduler, {**graph_args().model_dump(mode="json"), "generation": "g2"}
        )

        with pytest.raises(NotFoundError):
            scheduler.pause_execution_schedule(
                "job-1", USER, removal_id="r", generation=None
            )

        assert stored(scheduler).next_run_time
        # A pause that is not a removal's is unchanged.
        assert pause(scheduler)


def test_a_removal_pause_still_stops_the_legacy_job_it_listed(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert stored(scheduler).generation is None

        assert scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="r", generation=None
        )

        assert not stored(scheduler).next_run_time


@pytest.mark.asyncio
@pytest.mark.parametrize("through", ["its-installation", "another-installation"])
async def test_a_selected_resume_restarts_a_removed_install_job_only_through_its_owner(
    tmp_path, mocker, monkeypatch, through
):
    """A removal marked the install-time job. If it failed, the workflow still
    records the job and the Team page may resume it. If it committed, a second
    installation of the same graph must not restart the leftover job."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert pause(scheduler)
        scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="r", removing_install=True
        )
        selected = stored(scheduler)
        monkeypatch.setenv("DIRECT_URL", "postgresql://db/platform?schema=tenant")
        engine = mocker.patch("backend.data.expert_workflow_lock._engine")
        connection = engine.return_value.begin.return_value.__enter__.return_value
        connection.execute.return_value.scalars.return_value = ["install"]
        guard = mocker.MagicMock()
        guard.__aenter__.return_value.refresh = mocker.AsyncMock(return_value=True)
        mocker.patch(
            "backend.executor.scheduler.workflow_trigger_lock", return_value=guard
        )
        mocker.patch("backend.executor.scheduler.lease_held", return_value=True)
        workflow = mocker.Mock(
            id="install",
            graph_id=selected.graph_id,
            schedule_id="job-1" if through == "its-installation" else "job-2",
        )
        expert = mocker.Mock(
            is_archived=False, schedules_paused_at=None, workflows=[workflow]
        )
        db = mocker.patch("backend.executor.scheduler.experts_db")
        db.return_value.get_expert = mocker.AsyncMock(return_value=expert)

        resume_it = scheduler._resume_expert_schedule(
            USER, selected.id, _selection(selected)
        )

        if through == "its-installation":
            assert await resume_it
            assert stored(scheduler).next_run_time
        else:
            with pytest.raises(ConflictError):
                await resume_it
            assert not stored(scheduler).next_run_time


@pytest.mark.parametrize("outcome", ["committed", "undone"])
def test_only_the_removal_restarts_the_install_job_it_paused(tmp_path, outcome):
    """Once the unlink commits the install-time job must stay stopped, even
    if its delete never lands: a generic resume, as Copilot's, refuses it.
    Undoing the removal hands it back to the owner."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert pause(scheduler)
        scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="r", removing_install=True
        )
        # The Team page reads the mark to offer resume only through its owner.
        assert stored(scheduler).removal_pending
        if outcome == "undone":
            assert not scheduler.resume_execution_schedule(
                "job-1", USER, undo_removal="r"
            )
            assert not stored(scheduler).removal_pending
            assert resume(scheduler)
            assert stored(scheduler).next_run_time
        else:
            with pytest.raises(ConflictError):
                resume(scheduler)
            assert not stored(scheduler).next_run_time


def test_the_archive_marks_a_running_schedule_it_pauses(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)

        assert pause(scheduler, for_expert_archive=True) is True

        after = stored(scheduler)
        assert after.next_run_time == "" and after.paused_by_expert_archive


def test_the_archive_never_marks_a_schedule_someone_else_paused(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert pause(scheduler) is True

        assert pause(scheduler, for_expert_archive=True) is False

        after = stored(scheduler)
        assert after.next_run_time == "" and not after.paused_by_expert_archive


def test_a_users_pause_takes_a_schedule_over_from_the_archive(tmp_path):
    """Already paused, so the pause stops nothing, but the schedule is the
    user's to keep paused now: re-hiring leaves it."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        pause(scheduler, for_expert_archive=True)

        assert pause(scheduler) is False

        after = stored(scheduler)
        assert after.next_run_time == "" and not after.paused_by_expert_archive
        assert resume(scheduler, only_if_paused_by_expert_archive=True) is False
        assert stored(scheduler).next_run_time == ""


def test_rehire_resumes_a_schedule_the_archive_paused_and_clears_the_mark(
    tmp_path,
):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        pause(scheduler, for_expert_archive=True)

        assert resume(scheduler, only_if_paused_by_expert_archive=True) is True

        after = stored(scheduler)
        assert after.next_run_time and not after.paused_by_expert_archive


def test_rehire_leaves_a_schedule_the_user_paused(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        pause(scheduler)

        assert resume(scheduler, only_if_paused_by_expert_archive=True) is False

        assert stored(scheduler).next_run_time == ""


def test_any_resume_clears_the_mark(tmp_path):
    """A user resuming a schedule the archive paused has taken it over too: a
    later pause of theirs must not leave it marked for the next re-hire."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        pause(scheduler, for_expert_archive=True)

        assert resume(scheduler) is True

        after = stored(scheduler)
        assert after.next_run_time and not after.paused_by_expert_archive


# Midnight, a month from now: a trigger starting then fires at a time that
# doesn't depend on when the test runs.
_LATER = (datetime.now(timezone.utc) + timedelta(days=30)).replace(
    hour=0, minute=0, second=0, microsecond=0
)
_ENDED = datetime.now(timezone.utc) - timedelta(days=1)


@pytest.mark.parametrize(
    "make_trigger",
    [
        pytest.param(lambda: DateTrigger(run_date=_LATER), id="date"),
        pytest.param(
            lambda: CronTrigger(hour=9, minute=0, start_date=_LATER, timezone="UTC"),
            id="cron",
        ),
        pytest.param(
            lambda: CronTrigger(hour=9, minute=0, end_date=_ENDED, timezone="UTC"),
            id="cron-ended",
        ),
        pytest.param(
            lambda: IntervalTrigger(
                hours=1, start_date=_ENDED - timedelta(days=1), end_date=_ENDED
            ),
            id="interval-ended",
        ),
    ],
)
def test_a_resume_lands_where_apschedulers_resume_job_would(
    tmp_path, make_trigger: Callable[[], BaseTrigger]
):
    """Resume repeats ``resume_job``'s steps, to clear the mark in the same
    write, so it has to end where ``resume_job`` does: at the same next run
    time, or with the job removed when its trigger has no next fire time.
    An APScheduler upgrade that changes ``resume_job`` fails here."""
    with sqlite_scheduler(tmp_path) as scheduler:
        aps = scheduler.scheduler
        for job_id in ("ours", "apschedulers"):
            aps.add_job(
                execute_graph,
                kwargs=graph_args(job_id).model_dump(mode="json"),
                trigger=make_trigger(),
                jobstore=STORE,
                id=job_id,
                next_run_time=None,
            )

        assert scheduler.resume_execution_schedule("ours", USER) is True
        aps.resume_job("apschedulers", jobstore=STORE)

        ours = aps.get_job("ours", jobstore=STORE)
        theirs = aps.get_job("apschedulers", jobstore=STORE)
        assert (ours is None) == (theirs is None)
        if ours is not None and theirs is not None:
            assert ours.next_run_time == theirs.next_run_time


def test_a_job_stored_without_the_mark_reads_as_unmarked(tmp_path):
    """A job whose kwargs have no ``paused_by_expert_archive``, paused the
    plain way, reads as unmarked: its pause can't be told apart from the
    user's, so re-hiring leaves it paused."""
    with sqlite_scheduler(tmp_path) as scheduler:
        old_kwargs = graph_args().model_dump(mode="json")
        del old_kwargs["paused_by_expert_archive"]
        add_graph_job(scheduler, kwargs=old_kwargs)
        scheduler.scheduler.pause_job("job-1", jobstore=STORE)

        assert not stored(scheduler).paused_by_expert_archive
        assert resume(scheduler, only_if_paused_by_expert_archive=True) is False
        assert stored(scheduler).next_run_time == ""
        # The fire path reads the same kwargs.
        job = scheduler.scheduler.get_job("job-1", jobstore=STORE)
        assert GraphExecutionJobArgs(**job.kwargs).graph_id == "graph-1"


def test_an_edit_keeps_the_mark_and_rehire_resumes_the_edited_schedule(tmp_path):
    """Changing a schedule's timing says nothing about whether it should run,
    so the archive's pause still stands, and re-hiring brings the schedule
    back as the user left it: at the new time."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        pause(scheduler, for_expert_archive=True)

        scheduler.update_graph_execution_schedule("job-1", USER, cron="0 7 * * *")

        edited = stored(scheduler)
        assert edited.next_run_time == "" and edited.paused_by_expert_archive
        assert resume(scheduler, only_if_paused_by_expert_archive=True) is True
        resumed = stored(scheduler)
        assert resumed.cron == "0 7 * * *" and resumed.next_run_time
        job = scheduler.scheduler.get_job("job-1", jobstore=STORE)
        assert (job.next_run_time.hour, job.next_run_time.minute) == (7, 0)


def test_removal_bookkeeping_does_not_count_against_an_edits_size_limit(
    tmp_path, monkeypatch
):
    """A paused schedule carries a removal's receipt and the removals whose
    undo came first. That is the scheduler's state, not the owner's, so a
    rename of a schedule near the limit still lands, and keeps it; an edit
    whose own payload is over the limit is still refused."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="removal-1", removal_workflow="wf-a"
        )
        job = scheduler.scheduler.get_job("job-1", jobstore=STORE)
        cancelled = [str(uuid.uuid4()) for _ in range(8)]
        scheduler.scheduler.modify_job(
            "job-1",
            jobstore=STORE,
            kwargs={**job.kwargs, "_cancelled_removals": cancelled},
        )
        receipt = job.kwargs["_workflow_removal"]
        renamed = {
            key: value
            for key, value in job.kwargs.items()
            if key not in ("_workflow_removal", "_cancelled_removals")
        } | {"agent_name": "Evening report"}
        # Measured as the limit measures it, without the skipped-runs notice.
        public = len(
            json_dumps(
                {k: v for k, v in renamed.items() if k != "runs_skipped"}
            ).encode()
        )
        monkeypatch.setattr(
            scheduler_module.config, "max_schedule_payload_bytes", public
        )

        scheduler.update_graph_execution_schedule("job-1", USER, name="Evening report")

        kwargs = scheduler.scheduler.get_job("job-1", jobstore=STORE).kwargs
        assert len(json_dumps(kwargs).encode()) > public
        assert {
            key: value for key, value in kwargs.items() if not key.startswith("_")
        } == renamed
        assert kwargs["agent_name"] == "Evening report"
        assert kwargs["_workflow_removal"] == receipt
        assert kwargs["_cancelled_removals"] == cancelled
        assert not stored(scheduler).next_run_time

        with pytest.raises(ValueError, match="too large to save"):
            scheduler.update_graph_execution_schedule(
                "job-1", USER, name="Evening report, longer"
            )
        assert stored(scheduler).name == "Evening report"


def test_a_create_sent_again_after_the_archive_paused_it_gets_that_schedule(
    tmp_path,
):
    """The mark is pause state, like the next run time, not part of what the
    create asked for: a retry whose first answer was lost is answered with the
    schedule, not refused as a different one under its key."""
    schedule_id = str(uuid.uuid4())
    # Made in an organization's team, as every create is.
    args = graph_args(schedule_id).model_copy(
        update={"expert_id": None, "organization_id": "org-1", "team_id": "team-1"}
    )
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(
            scheduler, kwargs=args.model_dump(mode="json"), job_id=schedule_id
        )
        scheduler.pause_execution_schedule(schedule_id, USER, for_expert_archive=True)

        replayed = scheduler.add_graph_execution_schedule(
            user_id=USER,
            graph_id=args.graph_id,
            graph_version=args.graph_version,
            cron=CRON,
            input_data={},
            input_credentials={},
            name=args.agent_name,
            user_timezone="UTC",
            organization_id=args.organization_id,
            team_id=args.team_id,
            schedule_id=schedule_id,
        )

        assert replayed.id == schedule_id and replayed.paused_by_expert_archive


def test_the_fingerprint_survives_inputs_a_browser_cannot_echo(tmp_path):
    """The Team page sends back only the fingerprint, so inputs a browser
    would round (above 2**53, 1.0) never make an unchanged schedule look
    edited, and an edit that such rounding would hide is still caught."""
    with sqlite_scheduler(tmp_path) as scheduler:
        args = graph_args().model_copy(
            update={"input_data": {"n": 9007199254740993, "ratio": 1.0}}
        )
        add_graph_job(scheduler, kwargs=args.model_dump(mode="json"))
        assert pause(scheduler)
        selected = stored(scheduler)
        assert scheduler._resume_schedule(
            selected.id, USER, expected=_expected(selected)
        )
        assert stored(scheduler).input_data == args.input_data

        scheduler.scheduler.remove_job(selected.id, jobstore=STORE)
        edited = args.model_copy(
            update={"input_data": {"n": 9007199254740992, "ratio": 1.0}}
        )
        add_graph_job(scheduler, kwargs=edited.model_dump(mode="json"))
        assert pause(scheduler)
        with pytest.raises(NotFoundError):
            scheduler._resume_schedule(selected.id, USER, expected=_expected(selected))
        assert not stored(scheduler).next_run_time


@pytest.mark.parametrize("mismatch", ["schedule", "graph"])
def test_a_fingerprint_resumes_only_the_schedule_it_was_issued_for(tmp_path, mismatch):
    """The schedule in the URL must be the one whose fingerprint the request
    carries, and on the workflow's graph."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler, job_id="job-1")
        add_graph_job(
            scheduler,
            kwargs=graph_args("job-2").model_dump(mode="json"),
            job_id="job-2",
        )
        for job_id in ("job-1", "job-2"):
            assert scheduler.pause_execution_schedule(job_id, USER)
        first, second = stored(scheduler, "job-1"), stored(scheduler, "job-2")
        expected = (
            _expected(second)
            if mismatch == "schedule"
            else (first.expert_id, "another-graph", first.fingerprint)
        )
        with pytest.raises(NotFoundError):
            scheduler._resume_schedule(first.id, USER, expected=expected)
        assert not stored(scheduler, "job-1").next_run_time


@pytest.mark.parametrize("removed", ["validation", "writing", "sweeping"])
def test_expert_cannot_add_a_job_while_removal_is_sweeping(
    tmp_path, mocker, monkeypatch, removed
):
    # Removal keeps the lease for the whole test: don't wait it out.
    monkeypatch.setattr(expert_workflow_lock, "LEASE_WAIT_SECONDS", 0)
    owner = mocker.patch.object(expert_workflow_lock, "get_redis").return_value
    owner.set.return_value = False
    owner.get.return_value = "removing"
    with sqlite_scheduler(tmp_path) as scheduler:
        mocker.patch("backend.executor.scheduler.experts_db")

        if removed != "sweeping":
            owner.set.return_value = True
        snapshots = iter(
            [{"workflow"}, set() if removed == "validation" else {"workflow"}]
        )
        monkeypatch.setenv("DIRECT_URL", "postgresql://db/platform?schema=tenant")
        engine = mocker.patch("backend.data.expert_workflow_lock._engine")
        connection = engine.return_value.begin.return_value.__enter__.return_value
        connection.execute.return_value.scalars.return_value = []

        def immediate(coro):
            coro.close()
            if getattr(coro, "__name__", None) == "_installed_workflows":
                return next(snapshots)
            return ("owner-org", None)

        mocker.patch("backend.executor.scheduler.run_async", side_effect=immediate)
        persist = mocker.patch.object(scheduler, "_persist_schedule")
        expected = {
            "validation": "workflows changed",
            "writing": "no longer active",
            "sweeping": "schedules are changing",
        }[removed]
        with pytest.raises(ConflictError, match=expected):
            scheduler.add_graph_execution_schedule(
                user_id=USER,
                graph_id="graph",
                graph_version=1,
                cron=CRON,
                input_data={},
                input_credentials={},
                user_timezone="UTC",
                expert_id="expert",
            )
        persist.assert_not_called()
        assert owner.set.call_args.args[0] == f"expert:workflow-triggers:{USER}:expert"


@pytest.mark.asyncio
@pytest.mark.parametrize("reachable", [True, False])
async def test_a_create_reads_only_its_graphs_installation_ids(mocker, reachable):
    """A create checks the installations twice; neither loads the expert."""
    store = MagicMock(
        installed_workflow_ids=AsyncMock(
            return_value={"workflow"} if reachable else None
        ),
        get_expert=AsyncMock(),
    )
    mocker.patch("backend.executor.scheduler.experts_db", return_value=store)

    if reachable:
        assert await _installed_workflows(USER, "expert", "graph") == {"workflow"}
    else:
        with pytest.raises(ConflictError, match="no longer active"):
            await _installed_workflows(USER, "expert", "graph")

    store.installed_workflow_ids.assert_awaited_once_with(USER, "expert", "graph")
    store.get_expert.assert_not_awaited()


def test_the_installation_check_names_a_missing_direct_url(monkeypatch):
    monkeypatch.delenv("DIRECT_URL", raising=False)

    with pytest.raises(RuntimeError, match="DIRECT_URL is not set"):
        _platform_database()

    monkeypatch.setenv("DIRECT_URL", "postgresql://db/platform?schema=tenant")
    assert _platform_database() == ("tenant", "postgresql://db/platform")


def _store_receipt(scheduler, receipt: tuple) -> None:
    """A paused job carrying *receipt* exactly as a running Scheduler pickled
    it into the job's kwargs."""
    job = scheduler.scheduler.get_job("job-1", jobstore=STORE)
    kwargs = {
        **job.kwargs,
        "_workflow_removal": receipt,
        "paused_by_expert_archive": False,
    }
    scheduler.scheduler.modify_job(
        "job-1", jobstore=STORE, kwargs=kwargs, next_run_time=None
    )


@pytest.mark.parametrize(
    "stored_receipt",
    [("old", False), ["old", False], ("old", False, "wf-a"), ("old", False, None)],
    ids=["two-entry", "two-entry-list", "three-entry", "three-entry-no-install"],
)
def test_a_receipt_a_running_scheduler_stored_is_read(stored_receipt):
    receipt = WorkflowRemovalReceipt.read({"_workflow_removal": stored_receipt})

    assert receipt is not None
    assert receipt.removal_id == "old"
    assert receipt.paused_by_expert_archive is False
    assert receipt.removal_workflow == (
        stored_receipt[2] if len(stored_receipt) > 2 else None
    )


@pytest.mark.parametrize("kwargs", [{}, {"_workflow_removal": None}])
def test_a_job_without_a_receipt_reads_none(kwargs):
    assert WorkflowRemovalReceipt.read(kwargs) is None


@pytest.mark.parametrize(
    "stored_receipt", [("old",), ("old", True, "wf", "extra"), "old", {"id": "old"}]
)
def test_an_unreadable_receipt_is_refused_not_ignored(stored_receipt):
    """Reading it as no receipt would let a removal's delete or a generic
    resume act on a job another removal holds."""
    with pytest.raises(ValueError):
        WorkflowRemovalReceipt.read({"_workflow_removal": stored_receipt})


def test_a_receipt_is_stored_as_a_plain_tuple():
    """The job is pickled with its kwargs. A plain tuple stays readable by a
    Scheduler that indexes it and by one with no receipt class at all."""
    receipt = WorkflowRemovalReceipt(
        removal_id="r1", paused_by_expert_archive=True, removal_workflow="wf-a"
    )

    value = receipt.stored()

    assert type(value) is tuple
    assert value == ("r1", True, "wf-a")
    assert b"WorkflowRemovalReceipt" not in pickle.dumps(value)
    assert WorkflowRemovalReceipt.read({"_workflow_removal": value}) == receipt


def test_a_removal_pause_stores_the_three_entry_tuple(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        assert scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="r1", removal_workflow="wf-a"
        )

        kwargs = scheduler.scheduler.get_job("job-1", jobstore=STORE).kwargs
        assert kwargs["_workflow_removal"] == ("r1", False, "wf-a")
        assert type(kwargs["_workflow_removal"]) is tuple


@pytest.mark.parametrize("archive_mark", [False, True])
@pytest.mark.parametrize(
    "stored_receipt",
    [("old", "MARK"), ("old", "MARK", "wf-a")],
    ids=["two-entry", "three-entry"],
)
def test_an_older_receipt_still_lets_its_own_undo_restart_the_job(
    tmp_path, stored_receipt, archive_mark
):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        # The second entry is the re-hire mark the removal took off, which
        # its undo gives back.
        _store_receipt(
            scheduler, tuple(archive_mark if v == "MARK" else v for v in stored_receipt)
        )

        assert not scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="other"
        )
        assert not stored(scheduler).next_run_time
        restarted = scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="old"
        )

        job = stored(scheduler)
        kwargs = scheduler.scheduler.get_job("job-1", jobstore=STORE).kwargs
        assert "_workflow_removal" not in kwargs
        # An archive-marked job gets its mark back for the re-hire instead.
        assert bool(job.next_run_time) is (not archive_mark) is bool(restarted)
        assert job.paused_by_expert_archive is archive_mark


@pytest.mark.parametrize(
    "stored_receipt", [("old", False), ("old", False, "wf-a")], ids=["two", "three"]
)
def test_an_older_receipt_still_lets_its_removal_delete_the_job(
    tmp_path, stored_receipt
):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _store_receipt(scheduler, stored_receipt)

        with pytest.raises(NotFoundError):
            scheduler.delete_graph_execution_schedule(
                "job-1", USER, paused_by_removal="other", graph_id="graph-1"
            )
        scheduler.delete_graph_execution_schedule(
            "job-1", USER, paused_by_removal="old", graph_id="graph-1"
        )

        assert scheduler.scheduler.get_job("job-1", jobstore=STORE) is None


def test_a_retry_never_takes_over_a_two_entry_receipt(tmp_path):
    """A two-entry receipt names no installation, so a retry on wf-a can't
    tell it was its own attempt: the receipt stays for its own undo."""
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _store_receipt(scheduler, ("old", False))

        assert not scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="retry", removal_workflow="wf-a"
        )

        kwargs = scheduler.scheduler.get_job("job-1", jobstore=STORE).kwargs
        assert kwargs["_workflow_removal"] == ("old", False)
        assert not scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="retry"
        )
        assert scheduler.resume_execution_schedule("job-1", USER, undo_removal="old")
        assert stored(scheduler).next_run_time


def test_a_retry_takes_over_a_three_entry_receipt_of_its_installation(tmp_path):
    with sqlite_scheduler(tmp_path) as scheduler:
        add_graph_job(scheduler)
        _store_receipt(scheduler, ("old", False, "wf-a"))

        assert scheduler.pause_execution_schedule(
            "job-1", USER, removal_id="retry", removal_workflow="wf-a"
        )

        kwargs = scheduler.scheduler.get_job("job-1", jobstore=STORE).kwargs
        assert kwargs["_workflow_removal"] == ("retry", False, "wf-a")
        assert not scheduler.resume_execution_schedule(
            "job-1", USER, undo_removal="old"
        )
        assert not stored(scheduler).next_run_time
