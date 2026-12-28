"""A turn delivered again while its chat is still locked, against a live broker.

That is what a killed pod leaves: its turns back on the run queue at once, and
their chats locked until the locks expire. ``_Fleet``'s pods meet such a lock.

Skips when no RabbitMQ is reachable; CI always runs one.
"""

import asyncio
import time
from unittest.mock import patch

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
        turn = await _locked_turn(fleet, seconds=5)
        first = fleet.pod()
        await _until_waiting(turn)
        await asyncio.wait_for(asyncio.to_thread(first.cleanup), 60)
        assert fleet.ran == []
        meanwhile = await stream_registry.get_session(turn.session_id)
        assert meanwhile is not None and meanwhile.status == "running"

        second = fleet.pod()
        await _until(lambda: len(fleet.ran) == 1)
        fleet.end(turn)
        await asyncio.wait_for(asyncio.to_thread(second.cleanup), 60)

        assert fleet.ran == [(second.executor_id, turn.turn_id)]
        assert await fleet.left_on_the_queue() == []


@rabbit_only
async def test_new_messages_start_while_more_turns_wait_than_the_pod_has_workers():
    async with _Fleet.running() as fleet:
        waiting = [await _locked_turn(fleet, seconds=300) for _ in range(5)]
        pod = fleet.pod()
        pod.pool_size = 2
        for turn in waiting:
            await _until_waiting(turn)

        new = await fleet.send()
        await _until(lambda: len(fleet.ran) == 1)

        assert fleet.ran == [(pod.executor_id, new.turn_id)]


@rabbit_only
async def test_a_turn_that_ends_while_it_waits_is_dropped():
    """The holder's own end, or the person's Stop: both record it."""
    async with _Fleet.running() as fleet:
        turn = await _locked_turn(fleet, seconds=300)
        pod = fleet.pod()
        await _until_waiting(turn)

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
async def test_a_turn_waits_no_longer_than_a_turn_may_run():
    async with _Fleet.running() as fleet:
        turn = await _locked_turn(fleet, seconds=300)
        pod = fleet.pod()
        await _until_waiting(turn)

        waits: list[bool] = []

        def recorded(*args) -> bool:
            waits.append(lock_wait.wait_for_lock(*args))
            return waits[-1]

        with (
            patch.object(manager, "wait_for_lock", recorded),
            patch.object(lock_wait, "LONGEST_WAIT_SECONDS", 2),
        ):
            await _until(lambda: False in waits)
        await asyncio.wait_for(asyncio.to_thread(pod.cleanup), 60)

        assert fleet.ran == []
        assert await fleet.left_on_the_queue() == []


async def _locked_turn(fleet: _Fleet, *, seconds: int) -> CoPilotExecutionEntry:
    turn = await fleet.send()
    redis = await get_redis_async()
    await redis.set(get_session_lock_key(turn.session_id), "killed-pod", ex=seconds)
    return turn


async def _until_waiting(turn: CoPilotExecutionEntry) -> None:
    given_up_at = time.monotonic() + 60
    while not await lock_wait.is_waiting_for_lock(turn.session_id, turn.turn_id):
        assert time.monotonic() < given_up_at, "the turn never waited for the lock"
        await asyncio.sleep(0.02)
