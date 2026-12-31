"""A member removed from an org has the runs they started there stopped."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth.models import RequestContext

from backend.api.features.orgs import member_runs, routes
from backend.data.execution import ExecutionStatus
from backend.executor.utils import CHILD_STOP_WAIT_SECONDS, CancelExecutionEvent

ORG_ID = "org-1"
MEMBER_ID = "member-1"


def _admin_ctx() -> RequestContext:
    return RequestContext(
        user_id="admin-1",
        org_id=ORG_ID,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


@pytest.fixture
def steps(mocker):
    """Patches the removal's other steps, the run lookups and stopping a run,
    recording the order they happen in. The member has two runs going in the
    org, and a third they deleted from their history."""
    order: list[str] = []

    def step(name: str) -> AsyncMock:
        return AsyncMock(side_effect=lambda *_, **__: order.append(name))

    removal = "backend.api.features.orgs.member_removal"
    org_db = mocker.patch(f"{removal}.org_db")
    org_db.start_org_member_removal = step("suspended")
    org_db.finalize_org_member_removal = step("removed")
    org_db.member_team_ids = AsyncMock(return_value=[])
    org_db.assert_no_owned_schedules = AsyncMock()
    org_db.restore_org_member = AsyncMock()
    mocker.patch(f"{removal}.stop_member_work_in_org", new=AsyncMock())
    mocker.patch(f"{removal}.count_left_without_an_heir", new=AsyncMock(return_value=0))
    mocker.patch(f"{removal}.hand_over_in_org", new=AsyncMock())
    mocker.patch(f"{removal}.delete_org_segment", new=step("deleted"))
    runs = {False: ["run-1", "run-2"], True: ["deleted-run"]}
    execution_db = mocker.patch("backend.api.features.orgs.member_runs.execution_db")
    execution_db.get_graph_execution_ids = AsyncMock(
        side_effect=lambda **kwargs: order.append("looked up")
        or runs[kwargs["deleted"]]
    )
    execution_db.get_unfinished_child_graph_execution_ids = AsyncMock(return_value=[])
    queue = AsyncMock()
    mocker.patch("backend.executor.utils.get_async_execution_queue", return_value=queue)
    stop = mocker.patch(
        "backend.api.features.orgs.member_runs.stop_graph_execution",
        new=AsyncMock(),
    )
    return SimpleNamespace(
        order=order,
        remove=org_db.start_org_member_removal,
        lookup=execution_db.get_graph_execution_ids,
        children=execution_db.get_unfinished_child_graph_execution_ids,
        queue=queue,
        stop=stop,
    )


def _waits(stop: AsyncMock) -> dict[str, float]:
    """How long each stopped run's stop waited for it to end, by run id."""
    calls = stop.await_args_list
    assert {call.kwargs["user_id"] for call in calls} == {MEMBER_ID}
    return {call.kwargs["graph_exec_id"]: call.kwargs["wait_timeout"] for call in calls}


@pytest.mark.asyncio
async def test_removing_a_member_stops_their_runs_in_the_org_before_deleting_them(
    steps,
):
    await _remove()

    assert steps.order == ["suspended", "looked up", "looked up", "deleted", "removed"]
    for call in steps.lookup.await_args_list:
        lookup = call.kwargs
        assert (lookup["user_id"], lookup["organization_id"]) == (MEMBER_ID, ORG_ID)
        assert set(lookup["statuses"]) == {
            ExecutionStatus.QUEUED,
            ExecutionStatus.INCOMPLETE,
            ExecutionStatus.RUNNING,
            ExecutionStatus.REVIEW,
        }
    waits = _waits(steps.stop)
    assert (waits["run-1"], waits["run-2"]) == (15.0, 15.0)
    # A child run is in the list itself, so no stop reaches past its own run.
    assert {call.kwargs["cascade"] for call in steps.stop.await_args_list} == {False}


@pytest.mark.asyncio
async def test_a_broker_that_cant_be_reached_still_lets_every_run_be_stopped(
    steps, mocker
):
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        side_effect=ConnectionError("broker down"),
    )

    await _remove()

    assert set(_waits(steps.stop)) == {"run-1", "run-2"}


@pytest.mark.asyncio
async def test_a_child_run_started_while_its_parent_stops_is_stopped_once(steps):
    """A child run started while its parent was being stopped is in no lookup;
    it's found by its parent once the stops have ended. A listed child that its
    own stop ended isn't stopped again."""
    stopped: list[str] = []
    steps.stop.side_effect = lambda **kwargs: stopped.append(kwargs["graph_exec_id"])
    steps.lookup.side_effect = lambda **kwargs: (
        [] if kwargs["deleted"] else ["parent", "listed-child"]
    )
    steps.children.side_effect = lambda run_id, user_id: (
        [c for c in ["listed-child", "late-child"] if c not in stopped]
        if run_id == "parent"
        else []
    )

    await _remove()

    assert stopped == ["parent", "listed-child", "late-child"]
    assert {c.kwargs["user_id"] for c in steps.children.await_args_list} == {MEMBER_ID}
    cascades = {
        c.kwargs["graph_exec_id"]: c.kwargs["cascade"]
        for c in steps.stop.await_args_list
    }
    assert cascades == {"parent": False, "listed-child": False, "late-child": True}
    # Its cancel has gone out, so its stop only confirms it ended, as a child's does.
    assert _waits(steps.stop)["late-child"] == CHILD_STOP_WAIT_SECONDS


@pytest.mark.asyncio
async def test_a_deleted_runs_child_is_stopped_through_it(steps):
    steps.lookup.side_effect = lambda **kwargs: (
        ["deleted-parent"] if kwargs["deleted"] else []
    )
    steps.children.side_effect = lambda run_id, user_id: (
        ["child"] if run_id == "deleted-parent" else []
    )

    await _remove()

    stops = {
        c.kwargs["graph_exec_id"]: (c.kwargs["wait_timeout"], c.kwargs["cascade"])
        for c in steps.stop.await_args_list
    }
    assert stops == {"child": (CHILD_STOP_WAIT_SECONDS, True)}
    assert "deleted-parent" in _cancelled(steps.queue)


@pytest.mark.asyncio
async def test_a_listed_child_whose_stop_failed_is_stopped_again_by_its_parent(steps):
    """Its parent's lookup still finds it unfinished, so it gets a second stop."""
    attempts: list[str] = []
    ended: set[str] = set()

    async def stop(*, graph_exec_id: str, **_) -> None:
        attempts.append(graph_exec_id)
        if attempts.count(graph_exec_id) == 1 and graph_exec_id == "listed-child":
            raise ConnectionError("cancel not sent")
        ended.add(graph_exec_id)

    steps.stop.side_effect = stop
    steps.lookup.side_effect = lambda **kwargs: (
        [] if kwargs["deleted"] else ["parent", "listed-child"]
    )
    steps.children.side_effect = lambda run_id, user_id: (
        [c for c in ["listed-child"] if c not in ended] if run_id == "parent" else []
    )

    await _remove()

    assert attempts == ["parent", "listed-child", "listed-child"]
    assert ended == {"parent", "listed-child"}


@pytest.mark.asyncio
async def test_a_run_deleted_from_history_is_sent_its_cancel(steps):
    """Deleting a run hides it without stopping it. A stop can't read it, so
    the cancel that goes out with the others is all it gets, and all it needs:
    nothing resumes a deleted run."""
    await _remove()

    assert {call.kwargs["deleted"] for call in steps.lookup.await_args_list} == {
        False,
        True,
    }
    assert "deleted-run" in _cancelled(steps.queue)
    assert "deleted-run" not in _waits(steps.stop)


@pytest.mark.asyncio
async def test_the_runs_are_stopped_a_few_at_a_time(steps):
    runs = [f"run-{n}" for n in range(3 * member_runs.STOP_CONCURRENCY)]
    steps.lookup.side_effect = lambda **kwargs: [] if kwargs["deleted"] else runs
    stopping = 0
    most_at_once = 0

    async def stop(
        user_id: str, graph_exec_id: str, wait_timeout: float, cascade: bool
    ) -> None:
        nonlocal stopping, most_at_once
        stopping += 1
        most_at_once = max(most_at_once, stopping)
        await asyncio.sleep(0)
        stopping -= 1

    steps.stop.side_effect = stop

    await _remove()

    assert set(_waits(steps.stop)) == set(runs)
    assert most_at_once == member_runs.STOP_CONCURRENCY


@pytest.mark.asyncio
async def test_every_run_is_sent_its_cancel_before_any_stop_waits(steps):
    """A run waiting for one of the few stop slots has already been told to stop."""
    runs = [f"run-{n}" for n in range(3 * member_runs.STOP_CONCURRENCY)]
    steps.lookup.side_effect = lambda **kwargs: [] if kwargs["deleted"] else runs
    waits = asyncio.Event()

    async def stop(**_) -> None:
        await waits.wait()

    steps.stop.side_effect = stop
    removal = asyncio.create_task(_remove())
    try:
        await asyncio.wait_for(_stops_started(steps.stop), timeout=10)
        sent = _cancelled(steps.queue)
        assert sorted(sent) == sorted(runs)
    finally:
        waits.set()
        await removal


def _cancelled(queue: AsyncMock) -> list[str]:
    return [
        CancelExecutionEvent.model_validate_json(c.kwargs["message"]).graph_exec_id
        for c in queue.publish_message.await_args_list
    ]


async def _stops_started(stop: AsyncMock) -> None:
    while stop.await_count < member_runs.STOP_CONCURRENCY:
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_the_stops_are_logged_as_they_start_and_end(steps, caplog):
    """A start with no end in the logs means the stops were cut off."""
    with caplog.at_level(logging.INFO, logger=member_runs.__name__):
        await _remove()

    messages = [r.message for r in caplog.records if MEMBER_ID in r.message]
    assert [m.split()[0] for m in messages] == ["Stopping", "Finished"]


@pytest.mark.asyncio
async def test_a_run_that_wont_stop_doesnt_fail_the_removal(steps, caplog):
    """The removal goes on: the other runs are still stopped, and the one
    that wasn't is logged."""

    async def stop(
        user_id: str, graph_exec_id: str, wait_timeout: float, cascade: bool
    ) -> None:
        if graph_exec_id == "run-1":
            raise TimeoutError("still stopping")

    steps.stop.side_effect = stop

    with caplog.at_level(logging.WARNING, logger=member_runs.__name__):
        await _remove()

    assert steps.order[-1] == "removed"
    assert set(_waits(steps.stop)) == {"run-1", "run-2"}
    assert [
        record.levelno for record in caplog.records if "run-1" in record.message
    ] == [logging.WARNING]


@pytest.mark.parametrize(
    "failing, still_cancelled",
    [(False, {"deleted-run"}), (True, {"run-1", "run-2"})],
    ids=["visible-lookup-fails", "deleted-lookup-fails"],
)
@pytest.mark.asyncio
async def test_a_failed_lookup_doesnt_fail_the_removal(
    steps, caplog, failing: bool, still_cancelled: set[str]
):
    """The removal goes on, the failure is logged, and the runs the other
    lookup found are still sent their cancels."""
    find = steps.lookup.side_effect

    def lookup(**kwargs):
        if kwargs["deleted"] is failing:
            raise ConnectionError("database unavailable")
        return find(**kwargs)

    steps.lookup.side_effect = lookup

    with caplog.at_level(logging.WARNING, logger=member_runs.__name__):
        await _remove()

    assert steps.order[-1] == "removed"
    assert set(_cancelled(steps.queue)) == still_cancelled
    assert [
        record.levelno for record in caplog.records if MEMBER_ID in record.message
    ] == [logging.WARNING]


@pytest.mark.asyncio
async def test_a_member_who_isnt_removed_keeps_their_runs(steps):
    steps.remove.side_effect = ValueError("Cannot remove the org owner.")

    with pytest.raises(ValueError):
        await _remove()

    steps.lookup.assert_not_awaited()
    steps.stop.assert_not_awaited()


async def _remove() -> None:
    await routes.remove_member(org_id=ORG_ID, uid=MEMBER_ID, ctx=_admin_ctx())
