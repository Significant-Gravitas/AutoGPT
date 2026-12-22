"""ConnectionManager integration over the live 3-shard Redis cluster:
SSUBSCRIBE → SPUBLISH → WebSocket forwarding with no Redis mocks. Skips
when the cluster is unreachable."""

import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from fastapi import WebSocket

import backend.data.redis_client as redis_client
from backend.api.conn_manager import (
    ConnectionManager,
    _graph_execs_channel_key,
    _notification_bus_channel,
    event_bus_channel,
    graph_exec_channel_key,
)
from backend.api.model import WSMethod
from backend.data.execution import (
    ExecutionStatus,
    GraphExecutionEvent,
    GraphExecutionMeta,
    NodeExecutionEvent,
    exec_channel,
    graph_all_channel,
)
from backend.util.testing import is_tcp_port_reachable


def _has_live_cluster() -> bool:
    return is_tcp_port_reachable(redis_client.HOST, redis_client.PORT)


pytestmark = pytest.mark.skipif(
    not _has_live_cluster(),
    reason="local redis cluster not reachable; skip conn_manager integration",
)


@pytest.fixture(autouse=True)
def _allow_live_execution_scope(monkeypatch):
    async def _allow(_self, _scope):
        return True

    monkeypatch.setattr(ConnectionManager, "_execution_scope_is_live", _allow)


def _meta(user_id: str, graph_id: str, graph_exec_id: str) -> GraphExecutionMeta:
    """Build a minimal GraphExecutionMeta for ``subscribe_graph_exec`` to use."""
    return GraphExecutionMeta(
        id=graph_exec_id,
        user_id=user_id,
        graph_id=graph_id,
        graph_version=1,
        inputs=None,
        credential_inputs=None,
        nodes_input_masks=None,
        preset_id=None,
        status=ExecutionStatus.RUNNING,
        started_at=datetime.now(tz=timezone.utc),
        ended_at=None,
        stats=GraphExecutionMeta.Stats(),
    )


def _node_event_payload(
    *, user_id: str, graph_id: str, graph_exec_id: str, marker: str
) -> bytes:
    """Wire-format a NodeExecutionEvent the way RedisExecutionEventBus would."""
    inner = NodeExecutionEvent(
        user_id=user_id,
        graph_id=graph_id,
        graph_version=1,
        graph_exec_id=graph_exec_id,
        node_exec_id=f"node-exec-{marker}",
        node_id="node-1",
        block_id="block-1",
        status=ExecutionStatus.COMPLETED,
        input_data={"in": marker},
        output_data={"out": [marker]},
        add_time=datetime.now(tz=timezone.utc),
        queue_time=None,
        start_time=datetime.now(tz=timezone.utc),
        end_time=datetime.now(tz=timezone.utc),
    ).model_dump(mode="json")
    return json.dumps({"payload": inner}).encode()


def _graph_event_payload(
    *, user_id: str, graph_id: str, graph_exec_id: str, marker: str
) -> bytes:
    inner = GraphExecutionEvent(
        id=graph_exec_id,
        user_id=user_id,
        graph_id=graph_id,
        graph_version=1,
        preset_id=None,
        status=ExecutionStatus.COMPLETED,
        started_at=datetime.now(tz=timezone.utc),
        ended_at=datetime.now(tz=timezone.utc),
        stats=GraphExecutionEvent.Stats(
            cost=0,
            duration=1.0,
            node_exec_time=0.5,
            node_exec_count=1,
        ),
        inputs={"x": marker},
        credential_inputs=None,
        nodes_input_masks=None,
        outputs={"y": [marker]},
    ).model_dump(mode="json")
    return json.dumps({"payload": inner}).encode()


async def _wait_until(predicate, timeout: float = 5.0, interval: float = 0.05) -> bool:
    """Poll ``predicate()`` until truthy or timeout — used to wait for pubsub."""
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(interval)
    return False


@pytest.mark.asyncio
async def test_two_clients_get_independent_ssubscribes_on_right_shards(
    monkeypatch,
) -> None:
    """Two WS clients on different graph_exec_ids each receive ONLY their
    own publish, even when the channels land on different shards."""
    user_id = "user-conn-int-1"
    graph_a = f"graph-a-{uuid4().hex[:8]}"
    graph_b = f"graph-b-{uuid4().hex[:8]}"
    exec_a = f"exec-a-{uuid4().hex[:8]}"
    exec_b = f"exec-b-{uuid4().hex[:8]}"

    # Stub the run lookup so tests don't need a DB.
    async def _fake_meta(*, user_id: str, execution_id: str):
        graph_id = graph_a if execution_id == exec_a else graph_b
        return _meta(user_id, graph_id, execution_id)

    monkeypatch.setattr(
        "backend.api.conn_manager.execution_db",
        lambda: MagicMock(get_graph_execution_meta=_fake_meta),
    )

    cm = ConnectionManager()
    ws_a: AsyncMock = AsyncMock(spec=WebSocket)
    ws_b: AsyncMock = AsyncMock(spec=WebSocket)
    sent_a: list[str] = []
    sent_b: list[str] = []
    ws_a.send_text = AsyncMock(side_effect=lambda m: sent_a.append(m))
    ws_b.send_text = AsyncMock(side_effect=lambda m: sent_b.append(m))

    redis_client.get_redis.cache_clear()
    cluster = redis_client.get_redis()

    try:
        await cm.subscribe_graph_exec(
            user_id=user_id, graph_exec_id=exec_a, websocket=ws_a
        )
        await cm.subscribe_graph_exec(
            user_id=user_id, graph_exec_id=exec_b, websocket=ws_b
        )
        # Let SSUBSCRIBE settle on each shard.
        await asyncio.sleep(0.2)

        # Publish to each per-exec channel.
        chan_a = event_bus_channel(exec_channel(user_id, graph_a, exec_a))
        chan_b = event_bus_channel(exec_channel(user_id, graph_b, exec_b))
        cluster.spublish(
            chan_a,
            _node_event_payload(
                user_id=user_id,
                graph_id=graph_a,
                graph_exec_id=exec_a,
                marker="A",
            ).decode(),
        )
        cluster.spublish(
            chan_b,
            _node_event_payload(
                user_id=user_id,
                graph_id=graph_b,
                graph_exec_id=exec_b,
                marker="B",
            ).decode(),
        )

        delivered = await _wait_until(lambda: sent_a and sent_b, timeout=5.0)
        assert delivered, f"timeout: sent_a={sent_a!r} sent_b={sent_b!r}"

        msg_a = json.loads(sent_a[0])
        msg_b = json.loads(sent_b[0])
        assert msg_a["channel"] == graph_exec_channel_key(user_id, graph_exec_id=exec_a)
        assert msg_b["channel"] == graph_exec_channel_key(user_id, graph_exec_id=exec_b)
        assert msg_a["data"]["graph_exec_id"] == exec_a
        assert msg_b["data"]["graph_exec_id"] == exec_b
        # No cross-talk: each socket got exactly one message.
        assert len(sent_a) == 1 and len(sent_b) == 1
    finally:
        await cm.disconnect_socket(ws_a, user_id=user_id)
        await cm.disconnect_socket(ws_b, user_id=user_id)
        redis_client.disconnect()


@pytest.mark.asyncio
async def test_aggregate_channel_receives_per_exec_publishes(monkeypatch) -> None:
    """A subscriber on the ``graph_execs`` aggregate channel must receive the
    GraphExecutionEvent published to the ``/all`` channel — even though
    per-exec events go to a different channel."""
    user_id = "user-conn-int-2"
    graph_id = f"graph-{uuid4().hex[:8]}"
    exec_id = f"exec-{uuid4().hex[:8]}"

    async def _fake_meta(*, user_id: str, execution_id: str):
        return _meta(user_id, graph_id, execution_id)

    async def _fake_exact(_uid, gex_id, _organization_id, _team_id):
        return _meta(user_id, graph_id, gex_id)

    monkeypatch.setattr(
        "backend.api.conn_manager.get_graph_execution_exact_scope",
        _fake_exact,
    )
    monkeypatch.setattr(
        "backend.api.conn_manager.execution_db",
        lambda: MagicMock(get_graph_execution_meta=_fake_meta),
    )

    cm = ConnectionManager()
    ws_agg: AsyncMock = AsyncMock(spec=WebSocket)
    ws_per: AsyncMock = AsyncMock(spec=WebSocket)
    sent_agg: list[str] = []
    sent_per: list[str] = []
    ws_agg.send_text = AsyncMock(side_effect=lambda m: sent_agg.append(m))
    ws_per.send_text = AsyncMock(side_effect=lambda m: sent_per.append(m))

    redis_client.get_redis.cache_clear()
    cluster = redis_client.get_redis()

    try:
        await cm.subscribe_graph_execs(
            user_id=user_id,
            graph_id=graph_id,
            organization_id=None,
            team_id=None,
            websocket=ws_agg,
        )
        await cm.subscribe_graph_exec(
            user_id=user_id, graph_exec_id=exec_id, websocket=ws_per
        )
        await asyncio.sleep(0.2)

        # The eventbus publishes the same event to both channels — replicate.
        chan_per = event_bus_channel(exec_channel(user_id, graph_id, exec_id))
        chan_all = event_bus_channel(graph_all_channel(user_id, graph_id))
        payload = _graph_event_payload(
            user_id=user_id,
            graph_id=graph_id,
            graph_exec_id=exec_id,
            marker="agg",
        ).decode()
        cluster.spublish(chan_per, payload)
        cluster.spublish(chan_all, payload)

        delivered = await _wait_until(lambda: sent_agg and sent_per, timeout=5.0)
        assert delivered, f"sent_agg={sent_agg!r} sent_per={sent_per!r}"
        agg_msg = json.loads(sent_agg[0])
        per_msg = json.loads(sent_per[0])
        # Aggregate subscriber's channel key is the per-graph executions key.
        assert agg_msg["channel"] == _graph_execs_channel_key(
            user_id,
            graph_id=graph_id,
            organization_id=None,
            team_id=None,
        )
        assert per_msg["channel"] == graph_exec_channel_key(
            user_id, graph_exec_id=exec_id
        )
        assert agg_msg["method"] == WSMethod.GRAPH_EXECUTION_EVENT.value
    finally:
        await cm.disconnect_socket(ws_agg, user_id=user_id)
        await cm.disconnect_socket(ws_per, user_id=user_id)
        redis_client.disconnect()


@pytest.mark.asyncio
async def test_disconnect_unsubscribes_and_drops_future_publishes(monkeypatch) -> None:
    """After ``disconnect_socket`` runs, a subsequent SPUBLISH must NOT reach
    the dead websocket — exercises the SUNSUBSCRIBE + bookkeeping cleanup."""
    user_id = "user-conn-int-3"
    graph_id = f"graph-{uuid4().hex[:8]}"
    exec_id = f"exec-{uuid4().hex[:8]}"

    async def _fake_meta(*, user_id: str, execution_id: str):
        return _meta(user_id, graph_id, execution_id)

    monkeypatch.setattr(
        "backend.api.conn_manager.execution_db",
        lambda: MagicMock(get_graph_execution_meta=_fake_meta),
    )

    cm = ConnectionManager()
    ws: AsyncMock = AsyncMock(spec=WebSocket)
    sent: list[str] = []
    ws.send_text = AsyncMock(side_effect=lambda m: sent.append(m))

    redis_client.get_redis.cache_clear()
    cluster = redis_client.get_redis()
    chan = event_bus_channel(exec_channel(user_id, graph_id, exec_id))
    payload = _node_event_payload(
        user_id=user_id, graph_id=graph_id, graph_exec_id=exec_id, marker="live"
    ).decode()

    try:
        await cm.subscribe_graph_exec(
            user_id=user_id, graph_exec_id=exec_id, websocket=ws
        )
        await asyncio.sleep(0.15)

        # First publish — must reach the socket.
        cluster.spublish(chan, payload)
        delivered = await _wait_until(lambda: bool(sent), timeout=5.0)
        assert delivered
        assert len(sent) == 1

        # Disconnect → SUNSUBSCRIBE + bookkeeping cleared.
        await cm.disconnect_socket(ws, user_id=user_id)
        # Pump cancellation may drain in-flight messages; wait for it.
        await asyncio.sleep(0.2)

        # Channel bookkeeping must be gone.
        assert (
            graph_exec_channel_key(user_id, graph_exec_id=exec_id)
            not in cm.subscriptions
        )
        assert ws not in cm._ws_subs

        # Second publish — must NOT reach the (already-disconnected) socket.
        cluster.spublish(
            chan,
            _node_event_payload(
                user_id=user_id,
                graph_id=graph_id,
                graph_exec_id=exec_id,
                marker="post-disconnect",
            ).decode(),
        )
        await asyncio.sleep(0.5)
        # Still only the one pre-disconnect message.
        assert len(sent) == 1
    finally:
        redis_client.disconnect()


@pytest.mark.asyncio
async def test_slow_consumer_receives_all_events_without_loss(monkeypatch) -> None:
    """Burst-publish many SPUBLISHes; assert every one reaches the subscriber
    in order — guards against drops/reorderings in the pubsub pump."""
    user_id = "user-conn-int-4"
    graph_id = f"graph-{uuid4().hex[:8]}"
    exec_id = f"exec-{uuid4().hex[:8]}"
    n_events = 100

    async def _fake_meta(*, user_id: str, execution_id: str):
        return _meta(user_id, graph_id, execution_id)

    monkeypatch.setattr(
        "backend.api.conn_manager.execution_db",
        lambda: MagicMock(get_graph_execution_meta=_fake_meta),
    )

    cm = ConnectionManager()
    ws: AsyncMock = AsyncMock(spec=WebSocket)
    sent: list[str] = []
    ws.send_text = AsyncMock(side_effect=lambda m: sent.append(m))

    redis_client.get_redis.cache_clear()
    cluster = redis_client.get_redis()
    chan = event_bus_channel(exec_channel(user_id, graph_id, exec_id))

    try:
        await cm.subscribe_graph_exec(
            user_id=user_id, graph_exec_id=exec_id, websocket=ws
        )
        await asyncio.sleep(0.2)

        # Burst-publish n_events without yielding to the pump.
        for i in range(n_events):
            cluster.spublish(
                chan,
                _node_event_payload(
                    user_id=user_id,
                    graph_id=graph_id,
                    graph_exec_id=exec_id,
                    marker=f"m{i}",
                ).decode(),
            )

        delivered = await _wait_until(
            lambda: len(sent) >= n_events, timeout=15.0, interval=0.1
        )
        assert delivered, f"only delivered {len(sent)}/{n_events}"

        # Validate ordering — Redis pub/sub is FIFO per channel.
        markers = [json.loads(m)["data"]["input_data"]["in"] for m in sent[:n_events]]
        assert markers == [f"m{i}" for i in range(n_events)]
    finally:
        await cm.disconnect_socket(ws, user_id=user_id)
        redis_client.disconnect()


@pytest.mark.asyncio
async def test_one_socket_holds_one_connection_per_shard(monkeypatch) -> None:
    """Sixty subscriptions spread over every shard reach one socket through at
    most one Redis connection per shard, and every event still arrives."""
    user_id = f"user-conn-int-5-{uuid4().hex[:8]}"
    graph_ids = [f"graph-{uuid4().hex[:8]}" for _ in range(60)]
    opened: list[str] = []
    real_connect = redis_client.connect_sharded_pubsub_async

    async def counting_connect(channel: str):
        opened.append(channel)
        return await real_connect(channel)

    monkeypatch.setattr(redis_client, "connect_sharded_pubsub_async", counting_connect)

    async def _fake_exact(_uid, gex_id, _organization_id, _team_id):
        return _meta(user_id, gex_id.removeprefix("exec-"), gex_id)

    monkeypatch.setattr(
        "backend.api.conn_manager.get_graph_execution_exact_scope",
        _fake_exact,
    )

    cm = ConnectionManager()
    ws: AsyncMock = AsyncMock(spec=WebSocket)
    sent: list[str] = []
    ws.send_text = AsyncMock(side_effect=lambda m: sent.append(m))

    redis_client.get_redis.cache_clear()
    cluster = redis_client.get_redis()
    channels = {g: event_bus_channel(graph_all_channel(user_id, g)) for g in graph_ids}

    try:
        await cm.connect_socket(ws, user_id=user_id)
        for graph_id in graph_ids:
            await cm.subscribe_graph_execs(
                user_id=user_id,
                graph_id=graph_id,
                organization_id=None,
                team_id=None,
                websocket=ws,
            )
        await asyncio.sleep(0.2)

        shards = {
            redis_client.resolve_shard_for_channel(c)
            for c in [*channels.values(), _notification_bus_channel(user_id)]
        }
        assert len(shards) > 1, "the channels must spread over several shards"
        assert len(opened) == len(shards)
        assert len(opened) == len(set(cm._ws_streams[ws]))

        for graph_id, channel in channels.items():
            cluster.spublish(
                channel,
                _graph_event_payload(
                    user_id=user_id,
                    graph_id=graph_id,
                    graph_exec_id=f"exec-{graph_id}",
                    marker=graph_id,
                ).decode(),
            )
        delivered = await _wait_until(lambda: len(sent) >= len(graph_ids), 10.0)
        assert delivered, f"only delivered {len(sent)}/{len(graph_ids)}"
        assert {json.loads(m)["channel"] for m in sent} == {
            _graph_execs_channel_key(
                user_id, graph_id=g, organization_id=None, team_id=None
            )
            for g in graph_ids
        }
    finally:
        await cm.disconnect_socket(ws, user_id=user_id)
        redis_client.disconnect()


# Only a step that never comes keeps a wait going this long.
_HANG_SECONDS = 10.0


def _client_not_reading(ws: AsyncMock) -> tuple[asyncio.Event, asyncio.Event, list]:
    """Make ``ws``'s sends wait as uvicorn's do while a client isn't reading.
    Returns the event that lets them through, one set once a send waits, and
    what got through."""
    reading, waited_on = asyncio.Event(), asyncio.Event()
    sent: list[str] = []

    async def send_text(message: str) -> None:
        waited_on.set()
        await reading.wait()
        sent.append(message)

    ws.send_text = AsyncMock(side_effect=send_text)
    return reading, waited_on, sent


def _marker(message: str) -> str:
    data = json.loads(message)["data"]
    return data["inputs"]["x"] if "inputs" in data else data["input_data"]["in"]


@pytest.mark.asyncio
async def test_a_subscribe_is_confirmed_while_the_client_is_not_reading(
    monkeypatch,
) -> None:
    """#16916: the socket's send waits on a client that stopped reading, and a
    subscribe on the same shard stream is still confirmed; once the client
    reads again, every event arrives in the order Redis sent it."""
    user_id = f"user-conn-int-6-{uuid4().hex[:8]}"
    graph_id = f"graph-{uuid4().hex[:8]}"
    exec_id = f"exec-{uuid4().hex[:8]}"

    async def _fake_meta(*, user_id: str, execution_id: str):
        return _meta(user_id, graph_id, execution_id)

    monkeypatch.setattr(
        "backend.api.conn_manager.execution_db",
        lambda: MagicMock(get_graph_execution_meta=_fake_meta),
    )
    cm = ConnectionManager()
    ws: AsyncMock = AsyncMock(spec=WebSocket)
    reading, waited_on, sent = _client_not_reading(ws)
    redis_client.get_redis.cache_clear()
    cluster = redis_client.get_redis()
    runs = event_bus_channel(graph_all_channel(user_id, graph_id))
    run = event_bus_channel(exec_channel(user_id, graph_id, exec_id))
    # One graph's channels share a hash tag, so one shard stream carries both.
    assert redis_client.resolve_shard_for_channel(
        runs
    ) == redis_client.resolve_shard_for_channel(run)

    def publish(channel: str, marker: str) -> None:
        event = _graph_event_payload if channel == runs else _node_event_payload
        payload = event(
            user_id=user_id, graph_id=graph_id, graph_exec_id=exec_id, marker=marker
        )
        cluster.spublish(channel, payload.decode())

    try:
        await cm.subscribe_graph_execs(
            user_id=user_id,
            graph_id=graph_id,
            organization_id=None,
            team_id=None,
            websocket=ws,
        )
        publish(runs, "first")
        async with asyncio.timeout(_HANG_SECONDS):
            await waited_on.wait()
            await cm.subscribe_graph_exec(
                user_id=user_id, graph_exec_id=exec_id, websocket=ws
            )
        assert sent == []

        publish(run, "second")
        publish(runs, "third")
        reading.set()
        assert await _wait_until(lambda: len(sent) == 3, timeout=_HANG_SECONDS)
        assert [_marker(m) for m in sent] == ["first", "second", "third"]
    finally:
        reading.set()
        await cm.disconnect_socket(ws, user_id=user_id)
        redis_client.disconnect()


@pytest.mark.asyncio
async def test_a_client_too_far_behind_is_closed_so_it_resyncs(monkeypatch) -> None:
    """The shard stream reads on while the client doesn't, so the outbox's
    bound, not Redis's buffer, decides when the client has fallen too far
    behind: then the socket is closed with 1011 and the client resyncs."""
    monkeypatch.setattr("backend.api.ws_outbox.MAX_QUEUED_EVENTS", 5)
    user_id = f"user-conn-int-7-{uuid4().hex[:8]}"
    graph_id = f"graph-{uuid4().hex[:8]}"

    async def _fake_meta(*, user_id: str, execution_id: str):
        return _meta(user_id, graph_id, execution_id)

    monkeypatch.setattr(
        "backend.api.conn_manager.execution_db",
        lambda: MagicMock(get_graph_execution_meta=_fake_meta),
    )
    cm = ConnectionManager()
    ws: AsyncMock = AsyncMock(spec=WebSocket)
    reading, waited_on, sent = _client_not_reading(ws)
    redis_client.get_redis.cache_clear()
    cluster = redis_client.get_redis()
    runs = event_bus_channel(graph_all_channel(user_id, graph_id))

    def publish(marker: str) -> None:
        payload = _graph_event_payload(
            user_id=user_id, graph_id=graph_id, graph_exec_id="e", marker=marker
        )
        cluster.spublish(runs, payload.decode())

    try:
        await cm.subscribe_graph_execs(
            user_id=user_id,
            graph_id=graph_id,
            organization_id=None,
            team_id=None,
            websocket=ws,
        )
        publish("m0")
        async with asyncio.timeout(_HANG_SECONDS):
            await waited_on.wait()
        # One waits on the client, four more fill the bound, one is past it.
        for i in range(1, 6):
            publish(f"m{i}")
        assert await _wait_until(
            lambda: ws.close.await_count == 1, timeout=_HANG_SECONDS
        )
        ws.close.assert_awaited_once_with(code=1011, reason="Client fell behind")
        outbox = cm._outboxes[ws]
        sender = outbox._sender
        assert sender is not None
        async with asyncio.timeout(_HANG_SECONDS):
            await asyncio.wait([sender])
        assert sender.cancelled()
        reading.set()
        # Only a sender sends, and none started after the close.
        assert outbox._sender is sender
        assert sent == []
    finally:
        reading.set()
        await cm.disconnect_socket(ws, user_id=user_id)
        redis_client.disconnect()
