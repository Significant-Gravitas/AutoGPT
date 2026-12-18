"""Stopping a sub-run, end to end: the real block stops a run through the
database manager's real client, against the test session's real database
manager and RabbitMQ. It runs on a thread and event loop of its own, as the
executor runs a block: the test's own database connection belongs to the
test's thread (`backend.data.db._ThreadBoundPrisma`), so there every read
goes to the database manager.

A stop is tried again only when the broker refused its cancel, which is safe
to publish again. The database manager's client sends each of its calls again
as far as that is any use (`backend.util.service`); a retry around the stop
for any error would send every one of them, and the run's cancel, that many
times more. A stop that fails raises its failure to the block's caller."""

import asyncio
import contextlib
import logging
import re
import threading
from collections.abc import Callable, Coroutine
from typing import Any, cast
from uuid import uuid4

import pytest
from prometheus_client import REGISTRY

from backend.api.model import CreateGraph
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.basic import StoreValueBlock
from backend.data import graph, redis_client
from backend.data.execution import (
    ExecutionStatus,
    create_graph_execution,
    get_graph_execution_meta,
)
from backend.data.rabbitmq import SyncRabbitMQ, declare_broadcast_queue
from backend.executor.utils import (
    GRAPH_EXECUTION_CANCEL_EXCHANGE,
    CancelExecutionEvent,
    LogMetadata,
    create_execution_queue_config,
)
from backend.usecases.sample import create_test_user
from backend.util import retry as retry_module
from backend.util.clients import (
    get_async_execution_queue,
    get_database_manager_async_client,
)
from backend.util.service_e2e_test_support import HANG_SECONDS, until
from backend.util.test import SpinTestServer

_USER_ID = "3e53486c-cf57-477e-ba2a-cb02dc828e1a"


async def test_a_stop_that_fails_is_tried_once_and_raises_its_failure(server):
    """The stop of a run the database doesn't have: the run's cancel goes
    out once, the stop makes each of its reads once, and each is answered,
    and the stop raises `NotFoundError` to the block's caller. A read whose
    answer was lost is sent again by the client, as any call is: the
    database manager may still be starting, its connections refused. Tried
    again around its calls, a stop made every one of them five times."""
    run_id = f"gone-{uuid4()}"
    listener = SyncRabbitMQ(create_execution_queue_config())
    listener.connect()
    try:
        cancels = declare_broadcast_queue(
            listener.get_channel(), GRAPH_EXECUTION_CANCEL_EXCHANGE, "stop-test"
        )
        before = _database_manager_attempts()

        failure = await _on_a_worker_thread(lambda: _stopped(run_id))

        sent = {
            call: n - before.get(call, 0)
            for call, n in _database_manager_attempts().items()
            if n != before.get(call, 0)
        }
        cancelled = await _cancels_for(listener, cancels, run_id)
    finally:
        listener.disconnect()

    calls = _each_call(sent)
    assert {
        "the stop raised": type(failure).__name__,
        "its cancel went out": cancelled,
        "it reached the database manager": bool(calls),
        "each call": calls,
    } == {
        "the stop raised": "NotFoundError",
        "its cancel went out": 1,
        "it reached the database manager": True,
        "each call": {
            method: {"made": 1, "answered": 1, "ended otherwise": 0} for method in calls
        },
    }


async def test_a_stop_whose_cancel_the_broker_refuses_is_tried_again_once_it_takes_it(
    server: SpinTestServer, caplog: pytest.LogCaptureFixture
):
    """The broker refuses the cancel of a run no executor has started: a full
    queue bound to the cancel exchange makes it answer each publish with a
    nack, every try the broker's own client makes. Once the stop has raised
    that and is about to be tried again, the queue goes, the broker takes the
    cancel, and the run is stopped. Only a broker error is tried again: a stop
    that fails on a database read raises from its one try
    (`test_a_stop_that_fails_is_tried_once_and_raises_its_failure`)."""
    user_id, run_id = await _a_run_no_executor_started(server)
    listener = SyncRabbitMQ(create_execution_queue_config())
    listener.connect()
    refusing = f"stop-test-refusing-{uuid4()}"
    try:
        channel = listener.get_channel()
        channel.queue_declare(
            queue=refusing,
            arguments={"x-max-length": 0, "x-overflow": "reject-publish"},
        )
        channel.queue_bind(
            queue=refusing, exchange=GRAPH_EXECUTION_CANCEL_EXCHANGE.name
        )
        with caplog.at_level(logging.WARNING, logger=retry_module.logger.name):
            stop = asyncio.create_task(
                _on_a_worker_thread(lambda: _stopped(run_id, user_id))
            )

            async def tried_again() -> bool:
                return bool(_stop_retries(caplog.records))

            await until(tried_again, "the stop raising the broker's refusal")
            channel.queue_delete(queue=refusing)
            failure = await stop
        run = await get_graph_execution_meta(user_id, run_id)
    finally:
        listener.get_channel().queue_delete(queue=refusing)
        listener.disconnect()

    assert {
        "the stop raised": failure,
        "it was tried again, after": _stop_retries(caplog.records)[:1],
        "the run": run.status if run else None,
    } == {
        "the stop raised": None,
        "it was tried again, after": ["DeliveryError"],
        "the run": ExecutionStatus.TERMINATED,
    }


async def _a_run_no_executor_started(server: SpinTestServer) -> tuple[str, str]:
    """A run of one node, as no executor has started it yet: its user's id
    and its own."""
    user = await create_test_user()
    workflow = await server.agent_server.test_create_graph(
        CreateGraph(
            graph=graph.Graph(
                name="Stopped while the broker is out",
                description="One node, stopped before any executor starts it",
                nodes=[
                    graph.Node(
                        block_id=StoreValueBlock().id, input_default={"input": "x"}
                    )
                ],
                links=[],
            )
        ),
        user.id,
    )
    run = await create_graph_execution(
        graph_id=workflow.id,
        graph_version=workflow.version,
        starting_nodes_input=[(node.id, node.input_default) for node in workflow.nodes],
        inputs={},
        user_id=user.id,
    )
    return user.id, run.id


def _stop_retries(records: list[logging.LogRecord]) -> list[str]:
    """The errors *records* say a sub-run's stop was tried again after, by
    their class, one for each time."""
    retried = (
        re.search(r"Retry attempt \d+ for '_stop': (\w+)", record.getMessage())
        for record in records
    )
    return [found[1] for found in retried if found is not None]


def _each_call(
    sent: dict[tuple[str, str, str], float],
) -> dict[str, dict[str, float]]:
    """Each method the stop called, from its client's attempts: how many times
    the stop made the call (its first attempts), how many attempts were
    answered, and how many ended other than answered or lost."""
    calls: dict[str, dict[str, float]] = {}
    for (method, attempt, outcome), n in sent.items():
        call = calls.setdefault(
            method, {"made": 0, "answered": 0, "ended otherwise": 0}
        )
        if attempt == "first":
            call["made"] += n
        if outcome == "answered":
            call["answered"] += n
        elif outcome != "lost":
            call["ended otherwise"] += n
    return calls


async def _stopped(run_id: str, user_id: str = _USER_ID) -> BaseException | None:
    """Stop *run_id* as the block does when its sub-run fails; what the stop
    raised. The clients this thread opened are closed after."""
    log = LogMetadata(
        logging.getLogger(__name__),
        user_id=user_id,
        graph_eid=run_id,
        graph_id="graph-1",
        node_eid="node-exec-1",
        node_id="node-1",
        block_name=AgentExecutorBlock().name,
    )
    try:
        await AgentExecutorBlock()._stop(
            graph_exec_id=run_id, user_id=user_id, logger=log
        )
    except Exception as error:
        return error
    finally:
        await cast(Any, get_database_manager_async_client()).aclose()
        await (await get_async_execution_queue()).disconnect()
        # The event a stop publishes once the run is stopped goes out on Redis.
        await redis_client.disconnect_async()
    return None


async def _on_a_worker_thread(make: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
    """What the coroutine *make* returns comes to, run on a thread and event
    loop of its own; the thread's cached clients go with it. One that hasn't
    ended in time, or whose test is cancelled, is cancelled on its own loop,
    its cleanup runs, and its thread is joined, before the test goes on."""
    outcome: list[Any] = []
    loop = asyncio.new_event_loop()
    # Made before its thread starts the loop, so a cancel always finds it.
    task = loop.create_task(make())

    def work() -> None:
        try:
            outcome.append(loop.run_until_complete(task))
        except asyncio.CancelledError:
            pass
        finally:
            loop.close()

    worker = threading.Thread(target=work, name="block-worker", daemon=True)
    worker.start()
    try:
        await asyncio.to_thread(worker.join, HANG_SECONDS)
    finally:
        if worker.is_alive():
            with contextlib.suppress(RuntimeError):  # its loop closed meanwhile
                loop.call_soon_threadsafe(task.cancel)
            await asyncio.to_thread(worker.join, HANG_SECONDS)
        assert not worker.is_alive(), "the stop's thread never ended"
    assert outcome, "the stop never ended"
    return outcome[0]


def _database_manager_attempts() -> dict[tuple[str, str, str], float]:
    """This process's client attempts on the database manager so far, by
    method, first or retry, and how each ended."""
    counted: dict[tuple[str, str, str], float] = {}
    for family in REGISTRY.collect():
        for sample in family.samples:
            labels = sample.labels
            if (
                sample.name == "autogpt_rpc_client_attempts_total"
                and labels.get("service") == "DatabaseManager"
            ):
                counted[labels["method"], labels["attempt"], labels["outcome"]] = (
                    sample.value
                )
    return counted


async def _cancels_for(listener: SyncRabbitMQ, queue: str, run_id: str) -> int:
    """How many cancels of *run_id* reached *queue*. A marker cancel is
    published after them, so once it has come every earlier one has."""
    marker = f"marker-{uuid4()}"
    listener.publish_message(
        routing_key="",
        message=CancelExecutionEvent(graph_exec_id=marker).model_dump_json(),
        exchange=GRAPH_EXECUTION_CANCEL_EXCHANGE,
    )
    seen: list[str] = []
    channel = listener.get_channel()

    async def marker_came() -> bool:
        while True:
            method, _properties, body = channel.basic_get(queue=queue, auto_ack=True)
            if method is None:
                return marker in seen
            event = CancelExecutionEvent.model_validate_json(body.decode())
            seen.append(event.graph_exec_id)

    await until(marker_came, "the marker cancel")
    return seen.count(run_id)
