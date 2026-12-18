"""A member removed from an org has the runs they started there stopped."""

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth.models import RequestContext
from fastapi import BackgroundTasks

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
    """Patches removal, the run lookups and stopping a run, recording the order
    they happen in. The member has two runs going in the org, and a third they
    deleted from their history."""
    order: list[str] = []
    org_db = mocker.patch("backend.api.features.orgs.routes.org_db")
    org_db.remove_org_member = AsyncMock(
        side_effect=lambda *_, **__: order.append("removed")
    )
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
        remove=org_db.remove_org_member,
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
async def test_removing_a_member_stops_their_unfinished_runs_in_the_org(steps):
    await _remove()

    assert steps.order == ["removed", "looked up", "looked up"]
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

    assert set(_waits(steps.stop)) == {"run-1", "run-2", "deleted-run"}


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
    assert stops == {
        "deleted-parent": (0, False),
        "child": (CHILD_STOP_WAIT_SECONDS, True),
    }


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
async def test_the_runs_are_stopped_after_the_response(steps):
    background_tasks = BackgroundTasks()

    await routes.remove_member(
        org_id=ORG_ID,
        uid=MEMBER_ID,
        ctx=_admin_ctx(),
        background_tasks=background_tasks,
    )

    assert steps.order == ["removed"]
    steps.stop.assert_not_awaited()
    await background_tasks()
    assert set(_waits(steps.stop)) == {"run-1", "run-2", "deleted-run"}


@pytest.mark.asyncio
async def test_a_run_deleted_from_history_is_stopped_too(steps):
    """Deleting a run hides it without stopping it. Lookups can't see it, so
    its stop sends the cancel without waiting to see it end."""
    await _remove()

    assert {call.kwargs["deleted"] for call in steps.lookup.await_args_list} == {
        False,
        True,
    }
    assert _waits(steps.stop)["deleted-run"] == 0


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
    """Stops run after the response, so a log with no end means they were cut off."""
    with caplog.at_level(logging.INFO, logger=member_runs.__name__):
        await _remove()

    messages = [r.message for r in caplog.records if MEMBER_ID in r.message]
    assert [m.split()[0] for m in messages] == ["Stopping", "Finished"]


@pytest.mark.asyncio
async def test_a_run_that_wont_stop_doesnt_fail_the_removal(steps, caplog):
    """The member is already out of the org; the other runs are still stopped,
    and the one that wasn't is logged."""

    async def stop(
        user_id: str, graph_exec_id: str, wait_timeout: float, cascade: bool
    ) -> None:
        if graph_exec_id == "run-1":
            raise TimeoutError("still stopping")

    steps.stop.side_effect = stop

    with caplog.at_level(logging.WARNING, logger=member_runs.__name__):
        await _remove()

    assert set(_waits(steps.stop)) == {"run-1", "run-2", "deleted-run"}
    assert [
        record.levelno for record in caplog.records if "run-1" in record.message
    ] == [logging.WARNING]


@pytest.mark.parametrize(
    "failing, still_stopped",
    [(False, {"deleted-run"}), (True, {"run-1", "run-2"})],
    ids=["visible-lookup-fails", "deleted-lookup-fails"],
)
@pytest.mark.asyncio
async def test_a_failed_lookup_doesnt_fail_the_removal(
    steps, caplog, failing: bool, still_stopped: set[str]
):
    """The member is already out of the org, so the request succeeds, the
    failure is logged, and the runs the other lookup found are still stopped.
    Retrying the request would find no member to remove."""
    find = steps.lookup.side_effect

    def lookup(**kwargs):
        if kwargs["deleted"] is failing:
            raise ConnectionError("database unavailable")
        return find(**kwargs)

    steps.lookup.side_effect = lookup

    with caplog.at_level(logging.WARNING, logger=member_runs.__name__):
        await _remove()

    steps.remove.assert_awaited_once()
    assert set(_waits(steps.stop)) == still_stopped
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
    """Remove the member, then run what the route left for after its response."""
    background_tasks = BackgroundTasks()
    await routes.remove_member(
        org_id=ORG_ID,
        uid=MEMBER_ID,
        ctx=_admin_ctx(),
        background_tasks=background_tasks,
    )
    await background_tasks()
