"""A turn delivered again while its chat is still locked, against a live broker.

That is what a killed pod leaves: its turns back on the run queue at once, and
their chats locked until the locks expire. ``_Fleet``'s pods meet such a lock,
which the test frees by hand.

Skips when no RabbitMQ is reachable; CI always runs one.
"""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

from pika.adapters.blocking_connection import BlockingChannel
from pika.spec import BasicProperties

from backend.copilot import stream_registry
from backend.copilot.executor import lock_wait, manager
from backend.copilot.executor.cancel_fanout_e2e_test import rabbit_only
from backend.copilot.executor.shutdown_redelivery_e2e_test import _Fleet, _until
from backend.copilot.executor.utils import (
    CoPilotExecutionEntry,
    get_session_lock_key,
    get_session_released_key,
)
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import as_str


@rabbit_only
async def test_a_killed_pods_turn_runs_once_its_lock_expires():
    """It outlives the pod that first met the lock, and the 20 requeues after
    which the broker discards a message."""
    async with _Fleet.running() as fleet:
        turn = await _locked_turn(fleet)
        with _recorded_waits() as waits:
            first = fleet.pod()
            await _until(lambda: waits.count((turn.turn_id, True)) > 20)
            await asyncio.wait_for(asyncio.to_thread(first.cleanup), 60)
        assert fleet.ran == []
        meanwhile = await stream_registry.get_session(turn.session_id)
        assert meanwhile is not None and meanwhile.status == "running"

        redis = await get_redis_async()
        await redis.delete(get_session_lock_key(turn.session_id))
        second = fleet.pod()
        await _until(lambda: len(fleet.ran) == 1)
        fleet.end(turn)
        await asyncio.wait_for(asyncio.to_thread(second.cleanup), 60)

        assert fleet.ran == [(second.executor_id, turn.turn_id)]
        assert await fleet.left_on_the_queue() == []


@rabbit_only
async def test_new_messages_start_while_more_turns_wait_than_the_pod_has_workers():
    async with _Fleet.running() as fleet:
        waiting = {(await _locked_turn(fleet)).turn_id for _ in range(5)}
        with _recorded_waits() as waits:
            pod = fleet.pod(pool_size=2)
            await _until(lambda: {turn_id for turn_id, _ in waits} == waiting)
            new = await fleet.send()
            await _until(lambda: len(fleet.ran) == 1)

        assert fleet.ran == [(pod.executor_id, new.turn_id)]


@rabbit_only
async def test_a_turn_that_ends_while_it_waits_is_dropped():
    """The holder's own end, or the person's Stop: both record it."""
    async with _Fleet.running() as fleet:
        turn = await _locked_turn(fleet)
        with _recorded_waits() as waits:
            pod = fleet.pod()
            await _until(lambda: (turn.turn_id, True) in waits)

        await stream_registry.mark_session_completed(
            turn.session_id,
            error_message=stream_registry.CANCELLED_MESSAGE,
            skip_error_publish=True,
            turn_id=turn.turn_id,
        )
        # What the pod says once it dropped the turn.
        redis = await get_redis_async()
        released = get_session_released_key(turn.session_id)
        async with asyncio.timeout(60):
            while as_str(await redis.get(released)) != turn.turn_id:
                await asyncio.sleep(0.02)
        await asyncio.wait_for(asyncio.to_thread(pod.cleanup), 60)

        assert fleet.ran == []
        assert await fleet.left_on_the_queue() == []


@rabbit_only
async def test_a_turn_whose_chat_stays_locked_is_given_up():
    async with _Fleet.running() as fleet:
        turn = await _locked_turn(fleet)
        with (
            _recorded_waits() as waits,
            patch.object(lock_wait, "LONGEST_WAIT_SECONDS", 2),
        ):
            pod = fleet.pod()
            await _until(lambda: (turn.turn_id, False) in waits)
        assert (turn.turn_id, True) in waits
        await asyncio.wait_for(asyncio.to_thread(pod.cleanup), 60)

        assert fleet.ran == []
        assert await fleet.left_on_the_queue() == []


async def _locked_turn(fleet: _Fleet) -> CoPilotExecutionEntry:
    turn = await fleet.send()
    redis = await get_redis_async()
    await redis.set(get_session_lock_key(turn.session_id), "killed-pod", ex=600)
    return turn


@contextmanager
def _recorded_waits() -> Iterator[list[tuple[str, bool]]]:
    """Each look at a locked chat: the turn, and whether it waits on."""
    waits: list[tuple[str, bool]] = []

    def recorded(
        channel: BlockingChannel,
        properties: BasicProperties,
        body: bytes,
        entry: CoPilotExecutionEntry,
    ) -> bool:
        waits_on = lock_wait.wait_for_lock(channel, properties, body, entry)
        waits.append((entry.turn_id, waits_on))
        return waits_on

    with patch.object(manager, "wait_for_lock", recorded):
        yield waits
