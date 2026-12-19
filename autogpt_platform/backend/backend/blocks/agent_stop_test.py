"""Stopping a sub-run, end to end: the real block stops a run through the
database manager's real client, against the test session's real database
manager and RabbitMQ. It runs on a thread and event loop of its own, as the
executor runs a block: the test's own database connection belongs to the
test's thread (`backend.data.db._ThreadBoundPrisma`), so there every read
goes to the database manager.

A stop reads the run as its user sees it, then sends the run's own cancel:
nothing about the run's children, not even a failure to look them up, holds
it up. A run the user can't see gets no cancel. The stop is tried again only
when the broker refused that cancel, which is safe to publish again. The
database manager's client sends each of its calls again as far as that is any
use (`backend.util.service`); a retry around the stop for any error would send
every one of them, and the run's cancel, that many times more. A stop that
fails raises its failure to the block's caller."""

import asyncio
import logging
import re
import threading
from datetime import timedelta
from typing import Any
from uuid import uuid4

import pytest

from backend.blocks.test.agent_stop_e2e_test_support import (
    a_run_no_executor_started,
    cancels_for,
    database_manager_attempts,
    on_a_worker_thread,
    stopped,
)
from backend.data import db
from backend.data.execution import ExecutionStatus, get_graph_execution_meta
from backend.data.rabbitmq import SyncRabbitMQ, declare_broadcast_queue
from backend.executor import utils as execution_utils
from backend.executor.utils import (
    GRAPH_EXECUTION_CANCEL_EXCHANGE,
    create_execution_queue_config,
)
from backend.util import retry as retry_module
from backend.util.service_e2e_test_support import HANG_SECONDS, until
from backend.util.test import SpinTestServer

_EXECUTION_UTILS_LOGGER = "backend.executor.utils"
# The text of the query that looks up a run's unfinished child runs
# (`backend.data.execution.get_unfinished_child_graph_execution_ids`).
_CHILD_LOOKUP = '%"parentGraphExecutionId" = $1%'


async def test_a_stop_that_fails_is_tried_once_and_raises_its_failure(server):
    """The stop of a run the database doesn't have: reading the run as its
    user sees it finds none, so no cancel goes out; the stop makes its read
    once, answered, and raises `NotFoundError` to the block's caller. A read
    whose answer was lost is sent again by the client, as any call is: the
    database manager may still be starting, its connections refused. Tried
    again around its calls, a stop made every one of them five times."""
    run_id = f"gone-{uuid4()}"
    listener = SyncRabbitMQ(create_execution_queue_config())
    listener.connect()
    try:
        cancels = declare_broadcast_queue(
            listener.get_channel(), GRAPH_EXECUTION_CANCEL_EXCHANGE, "stop-test"
        )
        before = database_manager_attempts()

        failure = await on_a_worker_thread(lambda: stopped(run_id))

        sent = {
            call: n - before.get(call, 0)
            for call, n in database_manager_attempts().items()
            if n != before.get(call, 0)
        }
        cancelled = await cancels_for(listener, cancels, run_id)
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
        "its cancel went out": 0,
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
    user_id, run_id = await a_run_no_executor_started(server)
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
                on_a_worker_thread(lambda: stopped(run_id, user_id))
            )
            try:

                async def tried_again() -> bool:
                    return bool(_stop_retries(caplog.records))

                await until(tried_again, "the stop raising the broker's refusal")
                channel.queue_delete(queue=refusing)
                failure = await stop
            finally:
                # A wait that failed leaves the stop running: cancelled, it
                # ends its worker's run and joins it (`on_a_worker_thread`).
                stop.cancel()
                await asyncio.gather(stop, return_exceptions=True)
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


async def test_a_stop_cancels_its_run_before_it_looks_up_the_runs_children(
    server: SpinTestServer,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
):
    """The stop of a run no executor has started, whose child runs can't be
    looked up: the lookup waits on a lock of the runs' table the test holds,
    and the test then cancels it in the database, which fails it as a
    statement timeout does (SQLSTATE 57014). The run's own cancel went out
    while the lookup still waited, the lookup's failure is reported, not
    raised, and the run is stopped.

    The stop first reads the run as its user sees it, from the same table, so
    the test takes the table only once the stop's cancel has gone out, before
    the stop goes on (`_held_after_its_publish`). A stop that looked up the
    children first would have looked them up before the table was taken."""
    user_id, run_id = await a_run_no_executor_started(server)
    published, held = _held_after_its_publish(monkeypatch)
    listener = SyncRabbitMQ(create_execution_queue_config())
    listener.connect()
    stop: asyncio.Task[Any] | None = None
    try:
        cancels = declare_broadcast_queue(
            listener.get_channel(), GRAPH_EXECUTION_CANCEL_EXCHANGE, "stop-test-lookup"
        )
        with caplog.at_level(logging.WARNING, logger=_EXECUTION_UTILS_LOGGER):
            stop = asyncio.create_task(
                on_a_worker_thread(lambda: stopped(run_id, user_id))
            )
            assert await asyncio.to_thread(
                published.wait, HANG_SECONDS
            ), "the stop's cancel never went out"
            async with db.transaction(timeout=timedelta(seconds=HANG_SECONDS)) as tx:
                await db.execute_raw_with_schema(
                    'LOCK TABLE {schema_prefix}"AgentGraphExecution" '
                    "IN ACCESS EXCLUSIVE MODE",
                    client=tx,
                )
                held.set()
                await until(_child_lookup_waiting, "the child lookup on the lock")
                cancelled_while_looking = await cancels_for(listener, cancels, run_id)
                await db.query_raw_with_schema(
                    "SELECT pg_cancel_backend(pid) FROM pg_stat_activity "
                    "WHERE datname = current_database() AND query LIKE $1",
                    _CHILD_LOOKUP,
                )
            # The lock let go: the stop reads the run and writes it stopped.
            failure = await stop
        run = await get_graph_execution_meta(user_id, run_id)
    finally:
        held.set()
        if stop is not None:
            stop.cancel()
            await asyncio.gather(stop, return_exceptions=True)
        listener.disconnect()

    assert {
        "its cancel had gone out while its children were looked up": (
            cancelled_while_looking
        ),
        "the stop raised": failure,
        "the failed lookup reported": any(
            f"Could not look up the unfinished child runs of run #{run_id}"
            in record.getMessage()
            for record in caplog.records
        ),
        "the run": run.status if run else None,
    } == {
        "its cancel had gone out while its children were looked up": 1,
        "the stop raised": None,
        "the failed lookup reported": True,
        "the run": ExecutionStatus.TERMINATED,
    }


async def _child_lookup_waiting() -> bool:
    """Whether a query for a run's unfinished child runs waits on a lock."""
    rows = await db.query_raw_with_schema(
        "SELECT count(*)::int AS waiting FROM pg_stat_activity "
        "WHERE datname = current_database() AND wait_event_type = 'Lock' "
        "AND query LIKE $1",
        _CHILD_LOOKUP,
    )
    return rows[0]["waiting"] == 1


def _held_after_its_publish(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[threading.Event, threading.Event]:
    """Each run's cancel the stop publishes, published as ever, then held
    until the test lets it go: *published* is set once a cancel has gone
    out, and the stop goes on once *held* is set. The stop runs on a thread
    of its own (`on_a_worker_thread`), hence threading's events."""
    published = threading.Event()
    held = threading.Event()
    publish = execution_utils._publish_cancel

    async def published_then_held(queue_client: Any, graph_exec_id: str) -> None:
        await publish(queue_client, graph_exec_id)
        published.set()
        await asyncio.to_thread(held.wait, HANG_SECONDS)

    monkeypatch.setattr(execution_utils, "_publish_cancel", published_then_held)
    return published, held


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
