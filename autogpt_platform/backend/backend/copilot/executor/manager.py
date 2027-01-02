"""CoPilot Executor Manager - main service for CoPilot task execution.

This module contains the CoPilotExecutor class that consumes chat tasks from
RabbitMQ and processes them using a thread pool, following the graph executor pattern.
"""

import asyncio
import logging
import os
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from time import sleep
from typing import cast

from pika.adapters.blocking_connection import BlockingChannel, BlockingConnection
from pika.exceptions import AMQPChannelError, AMQPConnectionError
from pika.spec import Basic, BasicProperties
from prometheus_client import Gauge, start_http_server
from pydantic import BaseModel, ValidationError

import backend.data.llm_registry
from backend.blocks import get_blocks
from backend.copilot import after_turn, engine_switch, stream_registry
from backend.copilot.constants import STREAM_LOCK_PREFIX
from backend.copilot.executor.utils import schedule_turn
from backend.copilot.graphiti.health import log_startup_problem
from backend.copilot.turn_metrics import turns_counter
from backend.data import redis_client as redis
from backend.data.rabbitmq import (
    SyncRabbitMQ,
    declare_broadcast_queue,
    start_shared_queue_reaper,
)
from backend.data.redis_helpers import as_str
from backend.executor.cluster_lock import ClusterLock
from backend.integrations.codex.transport import get_codex_transport
from backend.util.decorator import error_logged
from backend.util.logging import TruncatedLogger
from backend.util.process import AppProcess, freeze_startup_heap, trim_glibc_heap
from backend.util.retry import continuous_retry
from backend.util.settings import Settings

from .chat_folder_sweep import start_chat_folder_sweep
from .cli_warmup import start_cli_warmup
from .lock_wait import turn_has_ended, wait_for_lock
from .processor import execute_copilot_turn, halt_turn, init_worker
from .utils import (
    COPILOT_CANCEL_EXCHANGE,
    COPILOT_EXECUTION_QUEUE_NAME,
    GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS,
    LEGACY_COPILOT_CANCEL_QUEUE_NAME,
    SESSION_RELEASED_TTL_SECONDS,
    CancelCoPilotEvent,
    CoPilotExecutionEntry,
    create_copilot_queue_config,
    get_session_lock_key,
    get_session_released_key,
)

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[CoPilotExecutor]")
settings = Settings()


def _load_catalog() -> None:
    """Load the LLM catalog into THIS process's registry cache.

    Copilot turns run in this executor, not the rest API process — without
    this, routing cells and serve-time gating silently no-op (an empty
    registry gates nothing by design). Fail-hard: the catalog is
    load-bearing (blocks and billing already built from it at import), so
    a failure here is a bug that should stop the process, not silently
    disable gating.
    """
    backend.data.llm_registry.load_catalog()


# Prometheus metrics
active_tasks_gauge = Gauge(
    "copilot_executor_active_tasks",
    "Number of active CoPilot tasks",
)
pool_size_gauge = Gauge(
    "copilot_executor_pool_size",
    "Maximum number of CoPilot executor workers",
)
utilization_gauge = Gauge(
    "copilot_executor_utilization_ratio",
    "Ratio of active tasks to pool size",
)
# People's turns on the platform's engines, exported at 0 from the start.
# Prometheus's increase() can't count a series' first sample, so a series
# that first appears at 1 would hide the first turn of its kind after every
# restart, and alerts that need a handful of failures would see one fewer.
for _outcome in ("completed", "cancelled", "failed"):
    for _engine in ("sdk", "baseline", "none"):
        for _origin in ("chat", "scheduled", "spawned", "automation", "system"):
            turns_counter.labels(
                outcome=_outcome, engine=_engine, origin=_origin, load_test=""
            )


class CoPilotExecutor(AppProcess):
    """CoPilot Executor service for processing chat generation tasks.

    This service consumes tasks from RabbitMQ, processes them using a thread pool,
    and publishes results to Redis Streams. It follows the graph executor pattern
    for reliable message handling and graceful shutdown.

    Key features:
    - RabbitMQ-based task distribution with manual acknowledgment
    - Thread pool executor for concurrent task processing
    - Cluster lock for duplicate prevention across pods
    - Graceful shutdown with timeout for in-flight tasks
    - FANOUT exchange for cancellation broadcast
    """

    def __init__(self):
        super().__init__()
        self.pool_size = settings.config.num_copilot_workers
        self.active_tasks: dict[str, tuple[Future, threading.Event]] = {}
        self._active_turn_ids: dict[str, str] = {}
        self.executor_id = str(uuid.uuid4())

        self._executor = None
        self._stop_consuming = None

        self._cancel_thread = None
        self._cancel_client = None
        self._run_thread = None
        self._run_client = None

        self._task_locks: dict[str, ClusterLock] = {}
        # Set when shutdown stops waiting for turns that outlast its timeout.
        self._turns_abandoned = False
        self._active_tasks_lock_obj: threading.Lock | None = None
        self._codex_runtime_pool_closed = False

    # ============ Main Entry Points (AppProcess interface) ============ #

    def run(self):
        """Main service loop - consume from RabbitMQ."""
        logger.info(f"Pod assigned executor_id: {self.executor_id}")
        logger.info(f"Spawn max-{self.pool_size} workers...")

        # First: the liveness probe connects here and the loads below take seconds.
        # Work comes only through RabbitMQ, so an early open routes nothing to us.
        # Deliberate reuse of pyro_host: despite the legacy name it is the
        # bind address for every service's internal listener (see
        # backend.util.service). Metrics follow the same interface as the RPC
        # server — 0.0.0.0 under docker-compose (PYRO_HOST is set there for
        # cross-container scraping), loopback in the single-container runtime.
        start_http_server(
            settings.config.copilot_executor_port,
            addr=settings.config.pyro_host,
        )

        _load_catalog()
        start_cli_warmup()
        # A missing memory key is otherwise found by the first user to ask.
        log_startup_problem()
        # Load the block registry before taking turns. A turn's first tool call
        # loads it otherwise, and the collections over the grown heap stall every turn.
        load_started = time.monotonic()
        block_count = len(get_blocks())
        logger.info(
            f"Loaded {block_count} blocks in {time.monotonic() - load_started:.1f}s"
        )
        freeze_startup_heap()

        # Materialise the active-tasks lock NOW, before any worker threads
        # exist, so subsequent multi-threaded reads of the lazy property
        # never race on its check-then-init pattern.  ``__init__`` can't
        # do this because ``_thread.lock`` is not picklable and the
        # forkserver start method serialises the process object.
        self._active_tasks_lock  # noqa: B018 — touch to materialise

        pool_size_gauge.set(self.pool_size)
        self._update_metrics()

        self.cancel_thread.start()
        self.run_thread.start()
        start_chat_folder_sweep(self._running_chats)

        while True:
            sleep(1e5)

    def cleanup(self):
        """Graceful shutdown — mirrors ``backend.executor.manager`` pattern.

        1. Stop consumer immediately (both the Python flag that gates
           ``_handle_run_message`` and ``channel.stop_consuming()`` at
           the broker), so no new work enters.
        2. Passively wait for ``active_tasks`` to drain — each turn's
           own ``finally`` publishes its terminal state via
           ``mark_session_completed``. When a turn exits, ``on_run_done``
           acks it on the run connection, which ``_consume_run`` keeps
           serving, removes it from ``active_tasks`` and releases its
           cluster lock.
        3. Halt the turns that outlasted the wait and release their cluster
           locks.
        4. Stop message consumer threads and disconnect their clients.
           RabbitMQ then delivers those turns again.
        5. Close the process-local Codex runtime pool after turns and
           consumers have stopped, checkpointing credentials before worker
           teardown.
        6. Shut down the thread-pool executor (cancels pending, leaves
           running threads alone — process exit handles them).

        The zombie-session bug this PR targets is handled inside each
        turn's own lifecycle by :func:`sync_fail_close_session`, NOT by
        cleanup — so cleanup can stay as a simple "wait, then teardown"
        and matches agent-executor's proven pattern.
        """
        pid = os.getpid()
        prefix = f"[cleanup {pid}]"
        logger.info(f"{prefix} Starting graceful shutdown...")

        # 1. Stop consumer — flag AND broker-side
        try:
            self.stop_consuming.set()
            run_channel = self.run_client.get_channel()
            run_channel.connection.add_callback_threadsafe(
                lambda: run_channel.stop_consuming()
            )
            logger.info(f"{prefix} Consumer has been signaled to stop")
        except Exception as e:
            logger.error(f"{prefix} Error stopping consumer: {e}")

        # 2. Wait for in-flight turns to finish naturally
        if self.active_tasks:
            logger.info(
                f"{prefix} Waiting for {len(self.active_tasks)} active tasks "
                f"to complete (timeout: {GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS}s)..."
            )

            start_time = time.monotonic()
            last_refresh = start_time
            lock_refresh_interval = settings.config.cluster_lock_timeout / 10

            while (
                self.active_tasks
                and (time.monotonic() - start_time) < GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS
            ):
                self._cleanup_completed_tasks()
                if not self.active_tasks:
                    break

                now = time.monotonic()
                if now - last_refresh >= lock_refresh_interval:
                    for lock in list(self._task_locks.values()):
                        try:
                            lock.refresh()
                        except Exception as e:
                            logger.warning(f"{prefix} Failed to refresh lock: {e}")
                    last_refresh = now

                logger.info(
                    f"{prefix} {len(self.active_tasks)} tasks still active, waiting..."
                )
                sleep(10.0)

            if self.active_tasks:
                logger.warning(
                    f"{prefix} {len(self.active_tasks)} tasks still running after "
                    f"{GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS}s — process exit will "
                    f"abandon them; RabbitMQ redelivery handles the message."
                )
                self._turns_abandoned = True

        # 3. Release any cluster locks still held. Before the disconnect, which
        # hands these turns to another pod at once: one that finds the chat
        # still locked waits for the lock. Halted first, so this pod's copy can't
        # end the turn while the other runs it. They stay in ``_task_locks``:
        # ``_turns_abandoned`` ends the wait for them.
        for session_id, lock in list(self._task_locks.items()):
            try:
                halt_turn(self._active_turn_ids.get(session_id, ""))
                # The SDK engine's own lock, which a halted turn can't free; the
                # next pod's run would end on it as already active. Without the
                # chat's lock it may be a later turn's.
                if lock.refresh():
                    redis.get_redis().delete(f"{STREAM_LOCK_PREFIX}{session_id}")
            except Exception as e:
                logger.error(f"{prefix} Failed to halt {session_id} cleanly: {e}")
            try:
                lock.release()
                logger.info(f"{prefix} Released lock for {session_id}")
            except Exception as e:
                logger.error(f"{prefix} Failed to release lock for {session_id}: {e}")

        # 4. Stop message consumer threads
        if self._run_thread:
            self._stop_message_consumers(
                self._run_thread, self.run_client, f"{prefix} [run]"
            )
        if self._cancel_thread:
            self._stop_message_consumers(
                self._cancel_thread, self.cancel_client, f"{prefix} [cancel]"
            )

        # 5. Checkpoint and close shared Codex runtimes before worker teardown
        self._close_codex_runtime_pool(prefix)

        # 6. Worker cleanup + executor shutdown
        if self._executor:
            from .processor import cleanup_worker

            logger.info(f"{prefix} Cleaning up workers...")
            futures = []
            for _ in range(self._executor._max_workers):
                futures.append(self._executor.submit(cleanup_worker))
            for f in futures:
                try:
                    f.result(timeout=10)
                except Exception as e:
                    logger.warning(f"{prefix} Worker cleanup error: {e}")

            logger.info(f"{prefix} Shutting down executor...")
            self._executor.shutdown(wait=False)

        logger.info(f"{prefix} Graceful shutdown completed")

    def _close_codex_runtime_pool(self, prefix: str) -> None:
        with self._active_tasks_lock:
            if self._codex_runtime_pool_closed:
                return
            self._codex_runtime_pool_closed = True

        try:
            logger.info(f"{prefix} Closing Codex runtime pool...")
            asyncio.run(get_codex_transport().close_runtime_pool())
        except Exception as e:
            logger.error(f"{prefix} Codex runtime pool cleanup error: {e}")

    # ============ RabbitMQ Consumer Methods ============ #

    @continuous_retry()
    def _consume_cancel(self):
        """Consume cancellation messages from FANOUT exchange."""
        if self.stop_consuming.is_set() and not self.active_tasks:
            logger.info("Stop reconnecting cancel consumer - service cleaned up")
            return

        if not self.cancel_client.is_ready:
            self.cancel_client.disconnect()
        self.cancel_client.connect()

        # Check again after connect - shutdown may have been requested
        if self.stop_consuming.is_set() and not self.active_tasks:
            logger.info("Stop consuming requested during reconnect - disconnecting")
            self.cancel_client.disconnect()
            return

        cancel_channel = self.cancel_client.get_channel()
        # Declared here rather than once at startup: an exclusive queue dies
        # with the connection that made it, and this method is the reconnect.
        cancel_queue_name = declare_broadcast_queue(
            cancel_channel, COPILOT_CANCEL_EXCHANGE, self.executor_id
        )
        cancel_channel.basic_consume(
            queue=cancel_queue_name,
            on_message_callback=self._handle_cancel_message,
            auto_ack=True,
        )
        logger.info(f"Starting to consume cancel messages on {cancel_queue_name}...")
        start_shared_queue_reaper(cancel_channel, LEGACY_COPILOT_CANCEL_QUEUE_NAME)
        cancel_channel.start_consuming()
        if not self.stop_consuming.is_set() or self.active_tasks:
            raise RuntimeError("Cancel message consumer stopped unexpectedly")
        logger.info("Cancel message consumer stopped gracefully")

    @continuous_retry()
    def _consume_run(self):
        """Consume run messages from DIRECT exchange."""
        if self.stop_consuming.is_set():
            logger.info("Stop reconnecting run consumer - service cleaned up")
            return

        if not self.run_client.is_ready:
            self.run_client.disconnect()
        self.run_client.connect()

        # Check again after connect - shutdown may have been requested
        if self.stop_consuming.is_set():
            logger.info("Stop consuming requested during reconnect - disconnecting")
            self.run_client.disconnect()
            return

        run_channel = self.run_client.get_channel()
        run_channel.basic_qos(prefetch_count=self.pool_size)

        run_channel.basic_consume(
            queue=COPILOT_EXECUTION_QUEUE_NAME,
            on_message_callback=self._handle_run_message,
            auto_ack=False,
            consumer_tag="copilot_execution_consumer",
        )
        # So ``wait_for_lock`` knows the broker has a turn before its ack.
        run_channel.confirm_delivery()
        logger.info("Starting to consume run messages...")
        run_channel.start_consuming()
        if not self.stop_consuming.is_set():
            raise RuntimeError("Run message consumer stopped unexpectedly")
        logger.info("Run message consumer stopped gracefully")
        self._serve_until_turns_end(run_channel.connection)

    def _serve_until_turns_end(self, connection: BlockingConnection) -> None:
        """Process the run connection's events until its last turn is acked.

        Nothing else does once the consumer is cancelled, and a turn's ack is a
        callback on this connection, as its heartbeats are. A turn leaves
        ``_task_locks`` after its ack is queued (it can leave ``active_tasks``
        before), so the last pass sends the last ack.
        """
        while self._task_locks and not self._turns_abandoned:
            connection.process_data_events(time_limit=1)
        connection.process_data_events(time_limit=0)

    # ============ Message Handlers ============ #

    @error_logged(swallow=True)
    def _handle_cancel_message(
        self,
        _channel: BlockingChannel,
        _method: Basic.Deliver,
        _properties: BasicProperties,
        body: bytes,
    ):
        """Handle cancel message from FANOUT exchange."""
        request = CancelCoPilotEvent.model_validate_json(body)
        session_id = request.session_id
        if not session_id:
            logger.warning("Cancel message missing 'session_id'")
            return
        if session_id not in self.active_tasks:
            logger.debug(f"Cancel received for {session_id} but not active")
            return
        if request.turn_id and self._active_turn_ids.get(session_id) != request.turn_id:
            logger.info(f"Cancel for {session_id} names a turn that is not running")
            return

        _, cancel_event = self.active_tasks[session_id]
        logger.info(f"Received cancel for {session_id}")
        if not cancel_event.is_set():
            cancel_event.set()
        else:
            logger.debug(f"Cancel already set for {session_id}")

    def _handle_run_message(
        self,
        _channel: BlockingChannel,
        method: Basic.Deliver,
        _properties: BasicProperties,
        body: bytes,
    ):
        """Handle run message from DIRECT exchange."""
        # Always set on a delivered message; only typed as optional.
        delivery_tag = cast(int, method.delivery_tag)
        # Capture the channel used at message delivery time to ensure we ack
        # on the correct channel. Delivery tags are channel-scoped and become
        # invalid if the channel is recreated after reconnection.
        delivery_channel = _channel

        def ack_message(reject: bool, requeue: bool):
            """Acknowledge or reject the message.

            Uses the channel from the original message delivery. If the channel
            is no longer open (e.g., after reconnection), logs a warning and
            skips the ack - RabbitMQ will redeliver the message automatically.
            """
            try:
                if not delivery_channel.is_open:
                    logger.warning(
                        f"Channel closed, cannot ack delivery_tag={delivery_tag}. "
                        "Message will be redelivered by RabbitMQ."
                    )
                    return

                if reject:
                    delivery_channel.connection.add_callback_threadsafe(
                        lambda: delivery_channel.basic_nack(
                            delivery_tag, requeue=requeue
                        )
                    )
                else:
                    delivery_channel.connection.add_callback_threadsafe(
                        lambda: delivery_channel.basic_ack(delivery_tag)
                    )
            except (AMQPChannelError, AMQPConnectionError) as e:
                # Channel/connection errors indicate stale delivery tag - don't retry
                logger.warning(
                    f"Cannot ack delivery_tag={delivery_tag} due to channel/connection "
                    f"error: {e}. Message will be redelivered by RabbitMQ."
                )
            except Exception as e:
                # Other errors might be transient, but log and skip to avoid blocking
                logger.error(
                    f"Unexpected error acking delivery_tag={delivery_tag}: {e}"
                )

        # Check if we're shutting down
        if self.stop_consuming.is_set():
            logger.info("Rejecting new task during shutdown")
            ack_message(reject=True, requeue=True)
            return

        # Check if we can accept more tasks
        self._cleanup_completed_tasks()
        if len(self.active_tasks) >= self.pool_size:
            ack_message(reject=True, requeue=True)
            return

        try:
            entry = CoPilotExecutionEntry.model_validate_json(body)
        except Exception as e:
            logger.error(f"Could not parse run message: {e}, body={body}")
            ack_message(reject=True, requeue=False)
            try:
                ids = _TurnIds.model_validate_json(body)
            except ValidationError:
                return
            _close_rejected_turn(ids.session_id, ids.turn_id)
            return

        session_id = entry.session_id

        def wait_for_chat(why: str) -> None:
            """Look at the turn again later: the pod that holds its chat may be
            gone, or go before the turn ends."""
            try:
                waits = wait_for_lock(delivery_channel, _properties, body, entry)
            except Exception as e:
                logger.error(f"Turn {entry.turn_id} of {session_id} can't wait: {e}")
                ack_message(reject=True, requeue=True)
                return
            logger.warning(
                f"{'Waiting with' if waits else 'Dropping'} turn {entry.turn_id}: "
                f"session {session_id} {why}"
            )
            ack_message(reject=False, requeue=False)

        # Check for local duplicate - session is already running on this executor
        if session_id in self.active_tasks:
            if self._active_turn_ids.get(session_id) == entry.turn_id:
                wait_for_chat("is already running it on this pod")
                return
            logger.warning(
                f"Session {session_id} already running locally, rejecting duplicate"
            )
            ack_message(reject=True, requeue=False)
            # It would read as running forever.
            _close_rejected_turn(session_id, entry.turn_id)
            return

        # Try to acquire cluster-wide lock
        cluster_lock = ClusterLock(
            redis=redis.get_redis(),
            key=get_session_lock_key(session_id),
            owner_id=self.executor_id,
            timeout=settings.config.cluster_lock_timeout,
        )
        current_owner = cluster_lock.try_acquire()
        if current_owner != self.executor_id:
            # Only the holder's own turn can meet its lock: a turn's end frees
            # the lock before a later turn of the chat can be admitted.
            if current_owner is not None:
                wait_for_chat(f"is locked by pod {current_owner}")
            else:
                wait_for_chat("can't be locked, Redis is unavailable")
            return

        # Execute the task
        try:
            logger.info(
                f"Acquired cluster lock for {session_id}, "
                f"executor_id={self.executor_id}"
            )
            # Read under the lock: a turn's end is recorded before its lock is
            # freed, so a turn still running elsewhere can't end in between.
            if turn_has_ended(session_id, entry.turn_id):
                logger.warning(
                    f"Turn {entry.turn_id} of {session_id} already ended, "
                    "dropping its redelivery"
                )
                cluster_lock.release()
                ack_message(reject=False, requeue=False)
                _mark_released(session_id, entry.turn_id)
                return

            self._task_locks[session_id] = cluster_lock
            cancel_event = threading.Event()
            after_turn.turn_started(entry.turn_id)
            future = self.executor.submit(
                execute_copilot_turn, entry, cancel_event, cluster_lock
            )
            self._active_turn_ids[session_id] = entry.turn_id
            self.active_tasks[session_id] = (future, cancel_event)
        except Exception as e:
            logger.warning(f"Failed to setup execution for {session_id}: {e}")
            after_turn.turn_finished(entry.turn_id)
            cluster_lock.release()
            if session_id in self._task_locks:
                del self._task_locks[session_id]
            ack_message(reject=True, requeue=True)
            return

        self._update_metrics()

        def on_run_done(f: Future):
            logger.info(f"Run completed for {session_id}")
            error_msg = None
            try:
                if exec_error := f.exception():
                    error_msg = str(exec_error) or type(exec_error).__name__
                    logger.error(f"Execution for {session_id} failed: {error_msg}")
                    ack_message(reject=True, requeue=False)
                else:
                    ack_message(reject=False, requeue=False)
            except asyncio.CancelledError:
                logger.info(f"Run completion callback cancelled for {session_id}")
            except BaseException as e:
                error_msg = str(e) or type(e).__name__
                logger.exception(f"Error in run completion callback: {error_msg}")
            finally:
                if session_id in self._task_locks:
                    logger.info(f"Releasing cluster lock for {session_id}")
                    self._task_locks[session_id].release()
                    del self._task_locks[session_id]
                self._cleanup_completed_tasks()
                _mark_released(session_id, entry.turn_id)
                _dispatch_after_turn(session_id, entry.turn_id, error_msg)
                # Last, so nothing waits on it: a long chat's history and CLI
                # transcript take hundreds of MB to load, and glibc keeps them.
                trim_glibc_heap()

        future.add_done_callback(on_run_done)

    # ============ Helper Methods ============ #

    def _running_chats(self) -> list[str]:
        """The chats with a turn on this executor."""
        with self._active_tasks_lock:
            return list(self.active_tasks)

    def _cleanup_completed_tasks(self) -> list[str]:
        """Remove completed futures from active_tasks and update metrics."""
        completed_tasks = []
        with self._active_tasks_lock:
            for session_id, (future, _) in list(self.active_tasks.items()):
                if future.done():
                    completed_tasks.append(session_id)
                    self.active_tasks.pop(session_id, None)
                    self._active_turn_ids.pop(session_id, None)
                    logger.info(f"Cleaned up completed session {session_id}")

        self._update_metrics()
        return completed_tasks

    def _update_metrics(self):
        """Update Prometheus metrics."""
        active_count = len(self.active_tasks)
        active_tasks_gauge.set(active_count)
        if self.stop_consuming.is_set():
            utilization_gauge.set(1.0)
        else:
            utilization_gauge.set(
                active_count / self.pool_size if self.pool_size > 0 else 0
            )

    def _stop_message_consumers(
        self, thread: threading.Thread, client: SyncRabbitMQ, prefix: str
    ):
        """Stop a message consumer thread."""
        try:
            channel = client.get_channel()
            channel.connection.add_callback_threadsafe(lambda: channel.stop_consuming())

            thread.join(timeout=300)
            if thread.is_alive():
                logger.error(
                    f"{prefix} Thread did not finish in time, forcing disconnect"
                )

            client.disconnect()
            logger.info(f"{prefix} Client disconnected")
        except Exception as e:
            logger.error(f"{prefix} Error disconnecting client: {e}")

    # ============ Lazy-initialized Properties ============ #

    @property
    def _active_tasks_lock(self) -> threading.Lock:
        if self._active_tasks_lock_obj is None:
            self._active_tasks_lock_obj = threading.Lock()
        return self._active_tasks_lock_obj

    @property
    def cancel_thread(self) -> threading.Thread:
        if self._cancel_thread is None:
            self._cancel_thread = threading.Thread(
                target=lambda: self._consume_cancel(),
                daemon=True,
            )
        return self._cancel_thread

    @property
    def run_thread(self) -> threading.Thread:
        if self._run_thread is None:
            self._run_thread = threading.Thread(
                target=lambda: self._consume_run(),
                daemon=True,
            )
        return self._run_thread

    @property
    def stop_consuming(self) -> threading.Event:
        if self._stop_consuming is None:
            self._stop_consuming = threading.Event()
        return self._stop_consuming

    @property
    def executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=self.pool_size,
                initializer=init_worker,
            )
        return self._executor

    @property
    def cancel_client(self) -> SyncRabbitMQ:
        if self._cancel_client is None:
            self._cancel_client = SyncRabbitMQ(create_copilot_queue_config())
        return self._cancel_client

    @property
    def run_client(self) -> SyncRabbitMQ:
        if self._run_client is None:
            self._run_client = SyncRabbitMQ(create_copilot_queue_config())
        return self._run_client


def _dispatch_after_turn(session_id: str, turn_id: str, error_msg: str | None) -> None:
    """Start what a turn left for after it: an engine-switch continuation, then
    the work it deferred (``after_turn``), such as the held-call wake.

    Called from the turn future's done-callback: the turn thread has fully
    finished (fail-close ran, message acked, cluster lock released,
    active_tasks cleaned), so neither the fail-close CAS nor the RMQ
    same-session duplicate rejection can kill a turn started here.
    """
    switch = engine_switch.pop_switch(session_id)
    if switch is not None and error_msg is not None:
        # Turn failed — the persisted history (and thus the derived
        # building-mode signal) can't be trusted, so no continuation fires.
        # Not silent: the session is idle and the user's next message
        # re-resolves the engine.
        logger.info(
            f"Engine-switch continuation for {session_id} not "
            f"dispatched — turn ended with error: {error_msg}"
        )
        switch = None
    deferred = after_turn.turn_finished(turn_id)
    if switch is None and not deferred:
        return
    # One short-lived thread, one event loop: the async RabbitMQ client is
    # @thread_cached and loop-bound, so a pool thread or a second loop on
    # the same thread would reuse a client bound to a closed loop.
    threading.Thread(
        target=lambda: asyncio.run(_after_turn(session_id, switch, deferred)),
        name=f"after-turn-{session_id[:8]}",
        daemon=True,
    ).start()


async def _after_turn(
    session_id: str,
    switch: engine_switch.SwitchRequest | None,
    deferred: list[after_turn.Work],
) -> None:
    # The continuation first: a wake after it finds the chat running and
    # leaves its answered cards to that turn's start.
    if switch is not None:
        await _dispatch_engine_switch_continuation(session_id, switch)
    for work in deferred:
        try:
            await work()
        except Exception as work_err:
            logger.error(f"After-turn work for {session_id} failed: {work_err}")


_SWITCH_DISPATCH_ATTEMPTS = 3


async def _dispatch_engine_switch_continuation(
    session_id: str, switch: engine_switch.SwitchRequest
) -> None:
    """Dispatch the SDK continuation turn after an engine switch.

    Best-effort with bounded retry (transient queue/redis blips): if all
    attempts fail, the session is left idle (not stranded) with a
    user-visible marker — building mode is derived from persisted message
    history, so the user's next message still lands on the SDK engine with
    the guide in the prefix.
    """
    from backend.copilot.model import get_chat_session

    for attempt in range(1, _SWITCH_DISPATCH_ATTEMPTS + 1):
        try:
            session = await get_chat_session(session_id, switch.user_id)
            if session is None:
                raise RuntimeError("copilot_session_not_found")
            await schedule_turn(
                session_id=session_id,
                user_id=switch.user_id,
                turn_id=str(uuid.uuid4()),
                message=engine_switch.CONTINUATION_MESSAGE,
                is_user_message=False,
                # No engine is named here: the processor pins a building-mode
                # session to the SDK from its message history, which is what
                # made this argument redundant even while it existed.
                organization_id=switch.organization_id,
                team_id=switch.team_id,
                llm_auth_provider=session.metadata.llm_auth_provider,
                llm_credential_id=session.metadata.llm_credential_id,
            )
            logger.info(f"Dispatched engine-switch continuation for {session_id}")
            return
        except Exception as switch_err:
            logger.error(
                f"Engine-switch continuation dispatch failed for {session_id} "
                f"(attempt {attempt}/{_SWITCH_DISPATCH_ATTEMPTS}): {switch_err}"
            )
            if attempt < _SWITCH_DISPATCH_ATTEMPTS:
                await asyncio.sleep(attempt)
    await _persist_switch_failure_marker(session_id)


async def _persist_switch_failure_marker(session_id: str) -> None:
    """Leave a user-visible error in the session when every dispatch attempt
    failed — the user was told building continues automatically, so a silent
    drop would strand them on that promise. Best-effort: building mode
    itself survives (derived from history), so their next message recovers.
    """
    # Lazy imports: manager must stay importable without the model chain.
    from backend.copilot.constants import COPILOT_ERROR_PREFIX
    from backend.copilot.model import ChatMessage, append_and_save_message

    try:
        await append_and_save_message(
            session_id,
            ChatMessage(
                role="assistant",
                content=(
                    f"{COPILOT_ERROR_PREFIX} Could not start the "
                    "agent-building engine automatically. Building mode "
                    "is still active — send a message to continue."
                ),
            ),
        )
    except Exception as marker_err:
        logger.error(
            f"Failed to persist engine-switch failure marker for "
            f"{session_id}: {marker_err}"
        )


_REJECTED_TURN_MESSAGE = "This reply could not start. Please try again."


class _TurnIds(BaseModel):
    session_id: str
    turn_id: str


def _mark_released(session_id: str, turn_id: str) -> None:
    """Tell a message waiting out a Stop that this pod no longer holds the chat.

    Only for the chat's latest turn, the one such a message waits for: a late
    delivery of an earlier turn must not replace the later one's signal.
    """
    if not turn_id:
        return
    try:
        client = redis.get_redis()
        meta_key = stream_registry.get_session_meta_key(session_id)
        if as_str(client.hget(meta_key, "turn_id")) != turn_id:
            return
        client.set(
            get_session_released_key(session_id),
            turn_id,
            ex=SESSION_RELEASED_TTL_SECONDS,
        )
    except Exception as e:
        logger.warning(f"Could not mark {session_id} released by {turn_id}: {e}")


def _close_rejected_turn(session_id: str, turn_id: str) -> None:
    """Close a turn this executor dropped unrun, so the chat stops reading as
    running it; the turn guard leaves a chat a later turn owns alone."""
    # Without its id there is no guard, and the close would end the running turn.
    if not turn_id:
        return
    threading.Thread(
        target=lambda: asyncio.run(_close_turn(session_id, turn_id)),
        name=f"close-rejected-{session_id[:8]}",
        daemon=True,
    ).start()


async def _close_turn(session_id: str, turn_id: str) -> None:
    try:
        await stream_registry.mark_session_completed(
            session_id, error_message=_REJECTED_TURN_MESSAGE, turn_id=turn_id
        )
    except Exception as close_err:
        logger.error(f"Could not close rejected turn {turn_id}: {close_err}")
