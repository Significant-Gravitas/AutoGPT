"""ShardedSubscription's own contract. Losing a live stream (a drop, a silent
shard) is covered over a real Redis in ``event_bus_liveness_test``."""

import asyncio
from contextlib import aclosing
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import redis
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import MovedError

import backend.data.redis_client as redis_client
import backend.data.sharded_pubsub as sharded_pubsub
from backend.data.sharded_pubsub import (
    EventStreamLostError,
    ShardedSubscription,
    _Liveness,
)
from backend.util.testing import is_tcp_port_reachable, redis_shard_proxies


class _FakePubSub:
    def __init__(self) -> None:
        self.connection: MagicMock | None = None
        self.ssubscribe = AsyncMock()
        self.aclose = AsyncMock()

    async def connect(self) -> None:
        self.connection = MagicMock()

    async def get_message(self, timeout: float | None = None) -> Any:
        await asyncio.sleep(timeout or 0)
        return None


@pytest.fixture
def fake_shard(monkeypatch: pytest.MonkeyPatch):
    pubsub = _FakePubSub()
    client = MagicMock(pubsub=MagicMock(return_value=pubsub), aclose=AsyncMock())
    monkeypatch.setattr(
        redis_client, "connect_sharded_pubsub_async", AsyncMock(return_value=client)
    )
    refresh = AsyncMock()
    monkeypatch.setattr(redis_client, "refresh_slot_map_async", refresh)
    return pubsub, client, refresh


@pytest.fixture
def confirmed_shard(fake_shard):
    """A shard that confirms the SSUBSCRIBE, as Redis does."""
    pubsub = fake_shard[0]

    async def confirm(channel: str) -> None:
        pubsub.get_message = AsyncMock(
            return_value={"type": "ssubscribe", "channel": channel, "data": 1}
        )

    pubsub.ssubscribe.side_effect = confirm
    return fake_shard


async def test_a_failed_subscribe_is_a_lost_stream_and_closes_its_connection(
    fake_shard,
):
    pubsub, client, refresh = fake_shard
    pubsub.ssubscribe.side_effect = RedisConnectionError("shard gone")

    with pytest.raises(EventStreamLostError):
        await ShardedSubscription.open("chan")

    client.aclose.assert_awaited_once()
    # The shard may have failed over: the next attempt reads a fresh slot map.
    refresh.assert_called_once()


async def test_an_unconfirmed_subscribe_gives_up_at_the_open_timeout(
    fake_shard, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(sharded_pubsub, "OPEN_TIMEOUT_S", 0.05)
    pubsub, client, _ = fake_shard

    async with asyncio.timeout(5):
        with pytest.raises(EventStreamLostError):
            await ShardedSubscription.open("chan")

    client.aclose.assert_awaited_once()


class _DropsACancel:
    """A read as Python 3.11's ``asyncio.wait_for`` performs it when a cancel
    lands as the read completes: the result comes back and the cancel is
    dropped (CPython gh-86296). It drops the first cancel only, so a test
    that fails can still stop what it started."""

    def __init__(self) -> None:
        self.reading = asyncio.Event()
        self.dropped = False

    async def read(self, timeout: float | None) -> None:
        self.reading.set()
        try:
            await asyncio.sleep(timeout or 0)
        except asyncio.CancelledError:
            if self.dropped:
                raise
            self.dropped = True
        return None


async def _ends_once_cancelled(task: asyncio.Task) -> bool:
    """Whether *task* ends within a deadline of being cancelled, stopping it
    either way so nothing outlives the test."""
    task.cancel()
    done, _ = await asyncio.wait({task}, timeout=5)
    if not done:
        task.cancel()
        await asyncio.wait({task}, timeout=5)
    return bool(done)


async def _is_set_soon(event: asyncio.Event) -> bool:
    """Whether *event* is set within a deadline. The wait is a task of its
    own under ``asyncio.wait``, as the file's other bounds are, and ends
    with this however this ends."""
    waiting = asyncio.create_task(event.wait())
    try:
        await asyncio.wait({waiting}, timeout=5)
    finally:
        waiting.cancel()
        await asyncio.wait({waiting})
    return event.is_set()


async def test_a_read_that_drops_a_cancel_still_ends_the_stream(confirmed_shard):
    """The stream never ends on its own, so a cancel its task lost would
    leave it reading forever, and whoever waits for it waiting too. It
    honours the cancel at its next turn instead."""
    pubsub, _, _ = confirmed_shard
    drops = _DropsACancel()
    pubsub.parse_response = lambda block, timeout: drops.read(timeout)

    async with await ShardedSubscription.open("chan") as subscription:

        async def read_on() -> None:
            async for _ in subscription.messages():
                pass

        reading = asyncio.create_task(read_on())
        read = await _is_set_soon(drops.reading)

        assert await _ends_once_cancelled(reading), "the stream read on"
    assert read, "the stream never read"
    assert drops.dropped and reading.cancelled()


async def test_a_reader_whose_timeout_was_handled_reads_on(confirmed_shard):
    """Only a cancel nobody answered ends the stream. A reader's own timeout
    takes back the cancel it sent once it is handled, so the reader can
    read the stream again and get what arrives."""
    pubsub, _, _ = confirmed_shard
    inbox: asyncio.Queue[Any] = asyncio.Queue()

    async def parse_response(block: bool, timeout: float) -> Any:
        return await inbox.get()

    async def handle_message(response: Any) -> Any:
        return {"type": response[0], "channel": response[1], "data": response[2]}

    pubsub.parse_response = parse_response
    pubsub.handle_message = handle_message
    async with await ShardedSubscription.open("chan") as subscription:
        async with aclosing(subscription.messages()) as messages:
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.05):
                    await anext(messages)
        inbox.put_nowait(["smessage", "chan", "after the timeout"])
        async with aclosing(subscription.messages()) as messages:
            async with asyncio.timeout(5):
                message = await anext(messages)
    assert message == {
        "type": "smessage",
        "channel": "chan",
        "data": "after the timeout",
    }


async def test_an_open_whose_read_drops_its_timeout_still_gives_up(
    fake_shard, monkeypatch: pytest.MonkeyPatch
):
    """The open waits for Redis to confirm under ``OPEN_TIMEOUT_S``. A read
    that dropped the timeout's cancel would leave it waiting for a
    confirmation that never comes; it gives up all the same."""
    monkeypatch.setattr(sharded_pubsub, "OPEN_TIMEOUT_S", 0.05)
    pubsub, client, _ = fake_shard
    drops = _DropsACancel()
    pubsub.get_message = drops.read

    opening = asyncio.create_task(ShardedSubscription.open("chan"))
    done, _ = await asyncio.wait({opening}, timeout=5)

    if not done:
        await _ends_once_cancelled(opening)
    assert done, "the open never gave up"
    assert drops.dropped
    assert isinstance(opening.exception(), EventStreamLostError)
    client.aclose.assert_awaited_once()


async def test_closing_never_raises(confirmed_shard):
    pubsub, client, _ = confirmed_shard
    subscription = await ShardedSubscription.open("chan")
    pubsub.aclose.side_effect = RedisConnectionError("already gone")
    client.aclose.side_effect = OSError("already gone")

    await subscription.aclose()

    pubsub.aclose.assert_awaited_once()
    client.aclose.assert_awaited_once()


class _CloseThatWaits:
    """A pub/sub connection's close that waits until ``release`` is set, as
    redis-py's does to hand its connection back while another task holds
    the client pool's lock."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def close(self) -> None:
        self.started.set()
        await self.release.wait()


async def test_a_cancel_during_the_close_still_closes_the_client(confirmed_shard):
    """Cut short there, the close would never reach the client, whose pool
    keeps the connection. The close goes on, and the caller's cancel waits
    for it to end."""
    pubsub, client, _ = confirmed_shard
    subscription = await ShardedSubscription.open("chan")
    slow = _CloseThatWaits()
    pubsub.aclose.side_effect = slow.close
    closing = asyncio.create_task(subscription.aclose())
    try:
        assert await _is_set_soon(slow.started)
        closing.cancel()
        done, _ = await asyncio.wait({closing}, timeout=0.2)
        assert not done, "the cancel went on with the close still running"
        slow.release.set()
        done, _ = await asyncio.wait({closing}, timeout=5)
        assert done and closing.cancelled()
        client.aclose.assert_awaited_once()
        assert subscription.closed
    finally:
        slow.release.set()
        await _ends_once_cancelled(closing)


async def test_a_close_that_outlasts_a_cancels_wait_still_ends(
    confirmed_shard, monkeypatch: pytest.MonkeyPatch
):
    """A cancelled caller waits for the close only ``_CLOSE_WAIT_S``, so a
    close that hangs can't hold a shutdown's cancel. The close goes on, kept
    referenced though nothing waits for it, and closing again waits for that
    same close."""
    monkeypatch.setattr(sharded_pubsub, "_CLOSE_WAIT_S", 0.05)
    pubsub, client, _ = confirmed_shard
    subscription = await ShardedSubscription.open("chan")
    slow = _CloseThatWaits()
    pubsub.aclose.side_effect = slow.close
    closing = asyncio.create_task(subscription.aclose())
    try:
        assert await _is_set_soon(slow.started)
        closing.cancel()
        done, _ = await asyncio.wait({closing}, timeout=5)
        assert done and closing.cancelled(), "the cancel waited for the close"
        assert not subscription.closed
        client.aclose.assert_not_awaited()
        # A task that nothing references can be garbage-collected before it
        # ends, and the connection with it left open.
        assert subscription._closing in sharded_pubsub._CLOSING

        slow.release.set()
        async with asyncio.timeout(5):
            await subscription.aclose()
        assert subscription.closed
        assert subscription._closing not in sharded_pubsub._CLOSING
        pubsub.aclose.assert_awaited_once()
        client.aclose.assert_awaited_once()
    finally:
        slow.release.set()
        await _ends_once_cancelled(closing)


async def test_a_cancel_while_a_failed_open_closes_still_closes_the_client(
    fake_shard,
):
    """A failed open closes what it opened the same way: a cancel landing
    in that close doesn't skip the client, and waits for it."""
    pubsub, client, _ = fake_shard
    pubsub.ssubscribe.side_effect = RedisConnectionError("shard gone")
    slow = _CloseThatWaits()
    pubsub.aclose.side_effect = slow.close
    opening = asyncio.create_task(ShardedSubscription.open("chan"))
    try:
        assert await _is_set_soon(slow.started)
        opening.cancel()
        done, _ = await asyncio.wait({opening}, timeout=0.2)
        assert not done, "the cancel went on with the close still running"
        slow.release.set()
        done, _ = await asyncio.wait({opening}, timeout=5)
        assert done and opening.cancelled()
        client.aclose.assert_awaited_once()
    finally:
        slow.release.set()
        await _ends_once_cancelled(opening)


async def test_a_close_whose_own_task_is_cancelled_still_closes_the_client(
    confirmed_shard,
):
    """The event loop shutting down cancels every task, the close's own
    too. The client, whose pool holds the connection, is closed all the
    same."""
    pubsub, client, _ = confirmed_shard
    subscription = await ShardedSubscription.open("chan")
    slow = _CloseThatWaits()
    pubsub.aclose.side_effect = slow.close
    waiting = asyncio.create_task(subscription.aclose())
    try:
        assert await _is_set_soon(slow.started)
        own_task = subscription._closing
        assert own_task is not None
        own_task.cancel()
        done, _ = await asyncio.wait({own_task}, timeout=5)
        assert done and own_task.cancelled()
        client.aclose.assert_awaited_once()
    finally:
        slow.release.set()
        await _ends_once_cancelled(waiting)


def test_a_quiet_stream_is_pinged_and_lost_only_when_the_ping_goes_unanswered():
    live = _Liveness(now=0.0, ping_after=15.0, pong_timeout=10.0)
    assert not live.ping_due(14.9)
    assert live.ping_due(15.0)
    live.pinged(15.0)
    assert not live.ping_due(16.0)
    assert live.read_timeout(16.0) == pytest.approx(9.0)
    assert not live.lost(24.9)
    # Past the deadline, one more read first: a reply that came in while the
    # event loop was stalled can lose the race against the read's timeout.
    assert not live.lost(25.0)
    assert live.read_timeout(25.0) == sharded_pubsub._LAST_LOOK_S
    assert live.lost(26.0)


def test_any_reply_restarts_the_quiet_clock():
    live = _Liveness(now=0.0, ping_after=15.0, pong_timeout=10.0)
    live.pinged(15.0)
    live.heard(20.0)
    assert not live.lost(40.0)
    assert not live.ping_due(34.9)
    assert live.ping_due(35.0)


async def test_a_channel_no_shard_owns_is_a_lost_stream(
    fake_shard, monkeypatch: pytest.MonkeyPatch
):
    """Mid-reshard, ``resolve_shard_for_channel`` finds no owner; the caller
    must get the loss it resubscribes on, not a RuntimeError."""
    _, _, refresh = fake_shard
    monkeypatch.setattr(
        redis_client,
        "connect_sharded_pubsub_async",
        AsyncMock(side_effect=RuntimeError("No cluster node owns the keyslot")),
    )

    with pytest.raises(EventStreamLostError, match="No cluster node"):
        await ShardedSubscription.open("chan")

    refresh.assert_awaited_once()


async def test_a_timed_out_shard_lookup_is_a_lost_stream(
    fake_shard, monkeypatch: pytest.MonkeyPatch
):
    """Redis down at open: the bounded lookup times the open out, the loss is
    reported for resubscribe, and the slot map gets refreshed for the retry."""
    _, _, refresh = fake_shard
    monkeypatch.setattr(
        redis_client,
        "connect_sharded_pubsub_async",
        AsyncMock(side_effect=TimeoutError()),
    )

    with pytest.raises(EventStreamLostError, match="could not subscribe"):
        await ShardedSubscription.open("chan")

    refresh.assert_awaited_once()


async def test_a_moved_reply_is_a_lost_stream_even_if_following_it_fails(
    fake_shard, monkeypatch: pytest.MonkeyPatch
):
    pubsub, _, _ = fake_shard
    pubsub.ssubscribe.side_effect = MovedError("1234 10.0.0.9:7001")
    monkeypatch.setattr(
        redis_client, "follow_moved_slot_async", AsyncMock(side_effect=OSError("down"))
    )

    with pytest.raises(EventStreamLostError, match="moved"):
        await ShardedSubscription.open("chan")


async def test_pong_replies_are_not_yielded_in_either_form(confirmed_shard):
    """With only sharded subscriptions Redis answers PING with the bare
    message, which redis-py would hand on as a garbled message."""
    pubsub, _, _ = confirmed_shard
    smessage = ["smessage", "chan", "event"]
    reads = iter(
        [
            sharded_pubsub._LIVENESS_PING,
            ["pong", sharded_pubsub._LIVENESS_PING],
            smessage,
        ]
    )

    async def parse_response(block: bool, timeout: float) -> Any:
        return next(reads)

    async def handle_message(response: Any) -> Any:
        return {"type": response[0], "channel": response[1], "data": response[2]}

    pubsub.parse_response = parse_response
    pubsub.handle_message = handle_message
    async with (
        await ShardedSubscription.open("chan") as subscription,
        aclosing(subscription.messages()) as messages,
    ):
        assert await anext(messages) == {
            "type": "smessage",
            "channel": "chan",
            "data": "event",
        }


def test_the_slot_map_is_refreshed_at_most_every_few_seconds(
    monkeypatch: pytest.MonkeyPatch,
):
    cluster = MagicMock()
    monkeypatch.setattr(redis_client, "get_redis", lambda: cluster)
    monkeypatch.setattr(redis_client, "_slot_map_refreshed_at", float("-inf"))

    redis_client.refresh_slot_map()
    redis_client.refresh_slot_map()

    cluster.nodes_manager.initialize.assert_called_once()


def _shard_count() -> int:
    """Runs at collection: one short attempt, and no client left open."""
    if not is_tcp_port_reachable(redis_client.HOST, redis_client.PORT):
        return 0
    try:
        cluster = redis_client.connect_once(timeout=2.0)
    except Exception:
        return 0
    try:
        return len(cluster.get_primaries())
    finally:
        cluster.close()


@pytest.mark.skipif(
    _shard_count() < 2, reason="needs a Redis cluster with two or more shards"
)
async def test_a_moved_reply_points_the_next_subscription_at_the_new_owner():
    """After a reshard the cached slot map still names the old shard, whose
    reply to SSUBSCRIBE is MOVED; the next attempt must dial the new one
    instead of the stale shard for as long as the client stays cached."""
    cluster = await redis_client.get_redis_async()
    channel = f"reshard-test/{uuid4()}"
    slot = cluster.keyslot(channel)
    owner = cluster.nodes_manager.slots_cache[slot][0]
    stale = next(n for n in cluster.get_primaries() if n.name != owner.name)
    cluster.nodes_manager.slots_cache[slot] = [stale]
    try:
        with pytest.raises(EventStreamLostError, match="moved"):
            await ShardedSubscription.open(channel)
        assert cluster.nodes_manager.slots_cache[slot][0].port == owner.port

        async with (
            await ShardedSubscription.open(channel) as subscription,
            aclosing(subscription.messages()) as messages,
        ):
            publisher = await redis_client.get_redis_async()
            async with asyncio.timeout(8):
                await publisher.execute_command("SPUBLISH", channel, "after-moved")
                async for message in messages:
                    if message["type"] == "smessage":
                        assert message["data"] == "after-moved"
                        break
    finally:
        await cluster.nodes_manager.initialize()
        await redis_client.disconnect_async()


@pytest.mark.skipif(_shard_count() < 1, reason="needs a Redis cluster")
async def test_a_dropped_connection_ends_the_stream_instead_of_resubscribing():
    """A failed SSUBSCRIBE or SUNSUBSCRIBE write drops the connection. redis-py
    would reconnect on the next read or command and resubscribe without a
    word, losing whatever was published meanwhile; the stream must end."""
    channel = f"{{reconnect-test-{uuid4()}}}/a"
    try:
        async with await ShardedSubscription.open(channel) as subscription:
            connection = subscription._pubsub.connection
            assert connection is not None
            await connection.disconnect()  # as a failed write leaves it

            with pytest.raises(EventStreamLostError):
                await subscription.add(f"{{reconnect-test-{uuid4()}}}/b")
            async with asyncio.timeout(8):
                with pytest.raises(EventStreamLostError):
                    async for _ in subscription.messages():
                        pass
            assert not connection.is_connected
    finally:
        await redis_client.disconnect_async()


@pytest.mark.skipif(_shard_count() < 1, reason="needs a Redis cluster")
async def test_a_reconnect_to_a_silent_shard_ends_the_stream():
    """A reconnect authenticates before redis-py runs its connect callbacks,
    and that read has no timeout of its own: a shard that accepts the
    connection but never answers must still end the stream, not hold it."""
    channel = f"{{silent-reconnect-{uuid4()}}}/a"
    try:
        async with redis_shard_proxies() as route:
            proxy = await route(channel)
            async with await ShardedSubscription.open(channel) as subscription:
                connection = subscription._pubsub.connection
                assert connection is not None
                # The reconnect sends AUTH first, as with REDIS_PASSWORD set.
                connection.password = "never-checked"
                proxy.black_hole = True
                await connection.disconnect()  # as a failed write leaves it

                async with asyncio.timeout(8):
                    with pytest.raises(EventStreamLostError):
                        async for _ in subscription.messages():
                            pass
    finally:
        await redis_client.disconnect_async()


@pytest.mark.skipif(_shard_count() < 1, reason="needs a Redis cluster")
async def test_a_cancel_while_the_close_waits_on_the_pool_frees_the_connection():
    """redis-py's pub/sub close drops the socket, then waits for the client
    pool's lock to hand the connection back. A cancel landing in that wait
    must not leave the connection held by the pool: the close finishes, and
    the caller's cancel comes after."""
    channel = f"{{close-test-{uuid4()}}}/a"
    subscription: ShardedSubscription | None = None
    closing: asyncio.Task[None] | None = None
    try:
        subscription = await ShardedSubscription.open(channel)
        pool = subscription._client.connection_pool
        lock = getattr(pool, "_lock", None)
        if not (hasattr(lock, "_waiters") and hasattr(pool, "_in_use_connections")):
            pytest.fail(
                "This test holds redis-py's ConnectionPool._lock and reads "
                "_lock._waiters and _in_use_connections, verified on redis-py "
                f"8.1.0; redis-py {redis.__version__} changed them, so the "
                "test needs updating"
            )
        # Another task's turn on the pool, which the close then waits out.
        await pool._lock.acquire()
        try:
            closing = asyncio.create_task(subscription.aclose())
            async with asyncio.timeout(5):
                while not pool._lock._waiters:
                    await asyncio.sleep(0.01)
            closing.cancel()
            done, _ = await asyncio.wait({closing}, timeout=0.2)
            assert not done, "the cancel went on with the connection held"
        finally:
            pool._lock.release()
        done, _ = await asyncio.wait({closing}, timeout=5)
        assert done and closing.cancelled()
        assert subscription.closed
        assert not pool._in_use_connections
    finally:
        if closing is not None:
            await _ends_once_cancelled(closing)
        if subscription is not None:
            await subscription.aclose()
        await redis_client.disconnect_async()


def test_a_moved_reply_updates_only_the_cached_slot_map():
    """``follow_moved_slot`` re-points the slot from the MOVED reply itself,
    without a network round trip."""
    cluster = MagicMock()
    error = MagicMock()
    with patch.object(redis_client, "get_redis", return_value=cluster):
        redis_client.follow_moved_slot(error)
    cluster.nodes_manager.move_slot.assert_called_once_with(error)
    cluster.nodes_manager.initialize.assert_not_called()
