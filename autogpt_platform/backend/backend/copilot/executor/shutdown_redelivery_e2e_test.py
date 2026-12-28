"""A pod replaced while a turn runs, against a live broker.

RabbitMQ delivers an entry again when the connection it went to closes without
its ack. A turn that ended must not come back that way, or its message is
stored and answered twice; a turn that didn't end must. Each pod is a real
``CoPilotExecutor`` with a connection of its own, on a run queue of the test's
own. Played: the turn itself, which the test ends, through the registry as the
processor does.

Skips when no RabbitMQ is reachable; CI always runs one.
"""

import asyncio
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from backend.copilot import stream_registry
from backend.copilot.executor.cancel_fanout_e2e_test import rabbit_only
from backend.copilot.executor.manager import CoPilotExecutor
from backend.copilot.executor.utils import (
    CoPilotExecutionEntry,
    create_copilot_queue_config,
    get_session_lock_key,
)
from backend.data.rabbitmq import SyncRabbitMQ
from backend.data.redis_client import get_redis_async
from backend.executor.cluster_lock import ClusterLock

_MANAGER = "backend.copilot.executor.manager"


@rabbit_only
async def test_a_turn_that_ends_during_shutdown_is_not_delivered_again():
    async with _Fleet.running() as fleet:
        pod = fleet.pod()
        turn = await fleet.send()
        await _until(lambda: fleet.ran == [(pod.executor_id, turn.turn_id)])

        shutdown = asyncio.create_task(asyncio.to_thread(pod.cleanup))
        channel = pod.run_client.get_channel()
        await _until(lambda: not _consumes(pod))
        later = await fleet.send()
        # Heartbeats go out from the same loop that runs this callback.
        served = threading.Event()
        channel.connection.add_callback_threadsafe(served.set)
        assert await asyncio.to_thread(served.wait, 30)
        fleet.end(turn)
        await asyncio.wait_for(shutdown, 60)

        assert await fleet.left_on_the_queue() == [later.turn_id]
        assert fleet.ran == [(pod.executor_id, turn.turn_id)]


@rabbit_only
async def test_a_turn_that_outlasts_the_shutdown_runs_on_the_next_pod():
    async with _Fleet.running() as fleet:
        old = fleet.pod()
        turn = await fleet.send()
        await _until(lambda: len(fleet.ran) == 1)
        new = fleet.pod()
        await _until(lambda: _consumes(new))

        # The new pod has the entry while the old one is still cleaning up.
        with (
            patch(f"{_MANAGER}.GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS", 0),
            patch.object(
                old,
                "_close_codex_runtime_pool",
                lambda _prefix: fleet.second_run.wait(10),
            ),
        ):
            await asyncio.wait_for(asyncio.to_thread(old.cleanup), 60)
        await _until(lambda: len(fleet.ran) == 2)
        fleet.end(turn)
        await asyncio.wait_for(asyncio.to_thread(new.cleanup), 60)

        assert fleet.ran == [
            (old.executor_id, turn.turn_id),
            (new.executor_id, turn.turn_id),
        ]
        assert await fleet.left_on_the_queue() == []


@rabbit_only
async def test_a_turn_that_ended_elsewhere_is_dropped_and_frees_its_chat():
    """It ends at the last moment it can: as this pod takes the chat's lock."""
    async with _Fleet.running() as fleet:
        ended = await fleet.send()
        other = await fleet.send()

        class EndsAsItIsLocked(ClusterLock):
            def try_acquire(self) -> str | None:
                if not fleet.has_ended(ended):
                    fleet.end(ended)
                    fleet.finish(ended)
                return super().try_acquire()

        with patch(f"{_MANAGER}.ClusterLock", EndsAsItIsLocked):
            pod = fleet.pod()
            await _until(lambda: len(fleet.ran) == 1)
            fleet.end(other)
            await asyncio.wait_for(asyncio.to_thread(pod.cleanup), 60)

        assert fleet.ran == [(pod.executor_id, other.turn_id)]
        assert await fleet.left_on_the_queue() == []
        redis = await get_redis_async()
        assert not await redis.exists(get_session_lock_key(ended.session_id))


class _Fleet:
    """The pods on one run queue, and the turns sent to it. A turn runs until
    the test calls ``end``."""

    def __init__(self, queue: str) -> None:
        self.queue = queue
        self.config = create_copilot_queue_config()
        self.config.queues = [
            self.config.queues[0].model_copy(update={"name": queue, "exchange": None})
        ]
        self.ran: list[tuple[str, str]] = []
        self.second_run = threading.Event()
        self._loop = asyncio.get_running_loop()
        self._broker = SyncRabbitMQ(self.config)
        self._pods: list[CoPilotExecutor] = []
        self._ends: dict[str, threading.Event] = {}

    @classmethod
    @asynccontextmanager
    async def running(cls) -> AsyncIterator["_Fleet"]:
        fleet = cls(f"shutdown-e2e-{uuid.uuid4().hex}")
        with (
            patch(f"{_MANAGER}.COPILOT_EXECUTION_QUEUE_NAME", fleet.queue),
            patch(f"{_MANAGER}.create_copilot_queue_config", lambda: fleet.config),
            patch(f"{_MANAGER}.execute_copilot_turn", fleet._run_turn),
            patch(f"{_MANAGER}.sleep", lambda _seconds: time.sleep(0.05)),
            patch.object(CoPilotExecutor, "_close_codex_runtime_pool"),
            patch.object(
                stream_registry,
                "chat_db",
                lambda: MagicMock(set_turn_duration=AsyncMock()),
            ),
        ):
            fleet._broker.connect()
            try:
                yield fleet
            finally:
                await fleet._close()

    def pod(self) -> CoPilotExecutor:
        pod = CoPilotExecutor()
        # In place of its own pool, whose workers each set up a processor.
        pod._executor = ThreadPoolExecutor(max_workers=2)
        self._pods.append(pod)
        pod.run_thread.start()
        return pod

    async def send(self) -> CoPilotExecutionEntry:
        turn = CoPilotExecutionEntry(
            session_id=str(uuid.uuid4()),
            turn_id=str(uuid.uuid4()),
            user_id=None,
            message="hi",
        )
        self._ends[turn.turn_id] = threading.Event()
        await stream_registry.create_session(
            turn.session_id, None, "", "", turn_id=turn.turn_id
        )
        self._broker.publish_message(self.queue, turn.model_dump_json())
        return turn

    def end(self, turn: CoPilotExecutionEntry) -> None:
        self._ends[turn.turn_id].set()

    def has_ended(self, turn: CoPilotExecutionEntry) -> bool:
        return self._ends[turn.turn_id].is_set()

    def finish(self, turn: CoPilotExecutionEntry) -> None:
        """Called from a pod's thread: the registry's clients are the loop's."""
        asyncio.run_coroutine_threadsafe(
            stream_registry.mark_session_completed(
                turn.session_id, turn_id=turn.turn_id
            ),
            self._loop,
        ).result(30)

    async def left_on_the_queue(self) -> list[str]:
        """The turns a next consumer gets. The broker puts a closed
        connection's entries back in its own time, so this keeps asking."""
        channel = self._broker.get_channel()
        left: list[str] = []
        asked_until = time.monotonic() + 2
        while time.monotonic() < asked_until:
            method, _properties, body = channel.basic_get(self.queue, auto_ack=True)
            if method is None:
                await asyncio.sleep(0.05)
                continue
            left.append(CoPilotExecutionEntry.model_validate_json(body).turn_id)
        return left

    def _run_turn(
        self, entry: CoPilotExecutionEntry, _cancel: threading.Event, lock: ClusterLock
    ) -> None:
        self.ran.append((lock.owner_id, entry.turn_id))
        if len(self.ran) == 2:
            self.second_run.set()
        self._ends[entry.turn_id].wait(120)
        self.finish(entry)

    async def _close(self) -> None:
        for end in self._ends.values():
            end.set()
        for pod in self._pods:
            if pod.run_thread.is_alive():
                await asyncio.to_thread(pod.cleanup)
            await _until(lambda: not pod._task_locks)
        self._broker.get_channel().queue_delete(self.queue)
        self._broker.disconnect()


def _consumes(pod: CoPilotExecutor) -> bool:
    # Asked first: get_channel would open a connection beside the pod's own.
    client = pod.run_client
    return client.is_ready and bool(client.get_channel().consumer_tags)


async def _until(done: Callable[[], bool]) -> None:
    async with asyncio.timeout(60):
        while not done():
            await asyncio.sleep(0.02)
