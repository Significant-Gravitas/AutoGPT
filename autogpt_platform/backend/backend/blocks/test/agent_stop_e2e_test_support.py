"""What the end-to-end tests of a sub-run's stop share: the real block's stop of
a run, on a thread and event loop of its own as the executor runs a block
(`stopped`, `on_a_worker_thread`), a run for it to stop, the cancels that
reach a queue bound to the cancel exchange, and the client's attempts on the
database manager."""

import asyncio
import contextlib
import logging
import threading
from collections.abc import Callable, Coroutine
from typing import Any, cast
from uuid import uuid4

from prometheus_client import REGISTRY

from backend.api.model import CreateGraph
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.basic import StoreValueBlock
from backend.data import graph, redis_client
from backend.data.execution import create_graph_execution
from backend.data.rabbitmq import SyncRabbitMQ
from backend.executor.utils import (
    GRAPH_EXECUTION_CANCEL_EXCHANGE,
    CancelExecutionEvent,
    LogMetadata,
)
from backend.usecases.sample import create_test_user
from backend.util.clients import (
    get_async_execution_queue,
    get_database_manager_async_client,
)
from backend.util.service_e2e_test_support import HANG_SECONDS, until
from backend.util.test import SpinTestServer

# A user of the test stack's, whose runs the stop looks up.
USER_ID = "3e53486c-cf57-477e-ba2a-cb02dc828e1a"


async def stopped(run_id: str, user_id: str = USER_ID) -> BaseException | None:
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


async def on_a_worker_thread(make: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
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


async def a_run_no_executor_started(server: SpinTestServer) -> tuple[str, str]:
    """A run of one node, as no executor has started it yet: its user's id
    and its own."""
    user = await create_test_user()
    workflow = await server.agent_server.test_create_graph(
        CreateGraph(
            graph=graph.Graph(
                name="Stopped before any executor starts it",
                description="One node, which no executor starts",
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


async def cancels_for(listener: SyncRabbitMQ, queue: str, run_id: str) -> int:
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
            if method is None or body is None:
                return marker in seen
            event = CancelExecutionEvent.model_validate_json(body.decode())
            seen.append(event.graph_exec_id)

    await until(marker_came, "the marker cancel")
    return seen.count(run_id)


def database_manager_attempts() -> dict[tuple[str, str, str], float]:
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
