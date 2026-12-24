"""A run is reported to the call that queued it as soon as it is on the queue."""

import asyncio

import pytest
from pytest_mock import MockerFixture

from backend.executor.run_started import report_started_run, reporting_started_runs
from backend.executor.utils import add_graph_execution
from backend.executor.utils_test import _mock_add_graph_execution_create_path


class _Listener:
    """The ids of the runs reported to it, in order."""

    def __init__(self) -> None:
        self.reported: list[str] = []

    async def __call__(self, run_id: str) -> None:
        self.reported.append(run_id)


@pytest.mark.asyncio
async def test_a_queued_run_is_reported_before_the_next_await(
    mocker: MockerFixture,
):
    """A call cancelled at the event bus has still queued its run."""
    _mock_add_graph_execution_create_path(mocker)
    event_bus = mocker.patch(
        "backend.executor.utils.get_async_execution_event_bus"
    ).return_value
    event_bus.publish = mocker.AsyncMock(side_effect=asyncio.CancelledError)
    listener = _Listener()

    with reporting_started_runs(listener), pytest.raises(asyncio.CancelledError):
        await add_graph_execution(graph_id="g", user_id="test-user-id")

    assert listener.reported == ["exec-id"]


@pytest.mark.asyncio
async def test_a_run_that_never_reached_the_queue_is_not_reported(
    mocker: MockerFixture,
):
    """Its key is freed, so the retry that fixes the cause can run."""
    _mock_add_graph_execution_create_path(mocker)
    queue = mocker.AsyncMock()
    queue.publish_message.side_effect = ConnectionError("broker down")
    mocker.patch(
        "backend.executor.utils.get_async_execution_queue",
        new=mocker.AsyncMock(return_value=queue),
    )
    listener = _Listener()

    with reporting_started_runs(listener), pytest.raises(ConnectionError):
        await add_graph_execution(graph_id="g", user_id="test-user-id")

    assert listener.reported == []


@pytest.mark.asyncio
async def test_a_run_is_reported_only_inside_the_listening_block():
    listener = _Listener()

    with reporting_started_runs(listener):
        await report_started_run("inside")
    await report_started_run("after")

    assert listener.reported == ["inside"]
