"""Unit tests for the redirect-remapped and LIFO-pooled Redis cluster classes (#17074, #17090).

Tests that:
1. AsyncClusterNode implements LIFO connection release, ensuring that ASKING and
   its following command share the same connection across multiple idle connections (#17090).
2. _AsyncNodesManager and _NodesManager apply address_remap to MOVED and ASK redirects
   so announced addresses resolve on clusters where remap is active.
3. Node caches consistently upgrade nodes to _AsyncClusterNode.
"""

import asyncio
from collections import deque
from unittest.mock import MagicMock, patch

import pytest
from redis.asyncio.cluster import ClusterNode as AsyncClusterNode
from redis.asyncio.cluster import NodesManager as AsyncNodesManager
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.asyncio.connection import Connection as AsyncConnection
from redis.cluster import ClusterNode, NodesManager, RedisCluster
from redis.exceptions import AskError, MovedError

from backend.data.redis_cluster import (
    _AsyncClusterNode,
    _AsyncNodesManager,
    _AsyncRedisCluster,
    _get_node,
    _NodesManager,
    _RedisCluster,
    _remap_reply,
)


def test_async_cluster_node_lifo_release() -> None:
    """With multiple idle connections, LIFO release ensures the connection
    that executed ASKING is immediately popped for the subsequent command (#17090)."""
    node = AsyncClusterNode("127.0.0.1", 7001)
    node.__class__ = _AsyncClusterNode

    # Setup 8 idle connections
    mock_conns = []
    for i in range(8):
        conn = MagicMock(spec=AsyncConnection)
        conn.should_reconnect.return_value = False
        conn.id = i
        mock_conns.append(conn)

    node._connections = mock_conns[:]
    node._free = deque(mock_conns[:])

    # 1. Acquire connection for ASKING
    conn_asking = node.acquire_connection()
    assert conn_asking.id == 0
    assert len(node._free) == 7

    # 2. ASKING finishes and releases the connection
    node.release(conn_asking)
    assert len(node._free) == 8

    # 3. Acquire connection for actual command (e.g. GET)
    conn_command = node.acquire_connection()
    # In LIFO, conn_command must be the exact same connection (id 0), not id 1!
    assert conn_command is conn_asking
    assert conn_command.id == 0


def test_remap_reply_updates_host_port_and_node_addr() -> None:
    """MOVED or ASK error host/port must be remapped by the remap callback."""

    def fake_remap(host: str, port: int) -> tuple[str, int]:
        return "127.0.0.1", port

    error = AskError("1234 192.168.1.50:6379")
    error.host = "192.168.1.50"
    error.port = 6379

    _remap_reply(fake_remap, error)
    assert error.host == "127.0.0.1"
    assert error.port == 6379
    assert error.node_addr == ("127.0.0.1", 6379)


def test_get_node_finds_remapped_announced_address() -> None:
    """When a node is requested by an unresolvable announced name, get_node
    finds the node via its remapped host/port."""

    def fake_remap(host: str, port: int) -> tuple[str, int]:
        return "127.0.0.1", port

    existing_node = ClusterNode("127.0.0.1", 7001)

    def mock_get_node(host: str | None, port: int | None, node_name: str | None = None):
        if host == "127.0.0.1" and port == 7001:
            return existing_node
        return None

    # Looking up announced hostname redis-shard-1:7001 finds existing_node
    found = _get_node(mock_get_node, fake_remap, None, None, "redis-shard-1:7001")
    assert found is existing_node


@pytest.mark.asyncio
async def test_async_nodes_manager_upgrades_nodes_to_lifo() -> None:
    """Nodes added to _AsyncNodesManager are upgraded to _AsyncClusterNode."""

    def remap(host: str, port: int) -> tuple[str, int]:
        return (host, port)

    manager = _AsyncNodesManager(
        startup_nodes=[AsyncClusterNode("127.0.0.1", 7000)],
        require_full_coverage=False,
        connection_kwargs={},
        address_remap=remap,
    )

    # Initialize a test node in nodes_cache
    raw_node = AsyncClusterNode("127.0.0.1", 7001)
    manager.nodes_cache[raw_node.name] = raw_node

    # get_node must upgrade raw_node to _AsyncClusterNode
    retrieved = manager.get_node(host="127.0.0.1", port=7001)
    assert retrieved is not None
    assert isinstance(retrieved, _AsyncClusterNode)
    assert retrieved.__class__ is _AsyncClusterNode


@pytest.mark.asyncio
async def test_async_nodes_manager_initialize_forwards_redis81_kwargs() -> None:
    """redis-py 8.1 passes additional_startup_nodes_info and last_failed_node_name
    to NodesManager.initialize; _AsyncNodesManager.initialize must forward them."""

    def remap(host: str, port: int) -> tuple[str, int]:
        return (host, port)

    startup_node = AsyncClusterNode("127.0.0.1", 7000)
    cached_node = AsyncClusterNode("127.0.0.1", 7001)
    default_node = AsyncClusterNode("127.0.0.1", 7002)
    manager = _AsyncNodesManager(
        startup_nodes=[startup_node],
        require_full_coverage=False,
        connection_kwargs={},
        address_remap=remap,
    )

    seen_startup_nodes: list[tuple[str, int]] | None = None
    seen_failed_node: str | None = None

    async def fake_super_initialize(
        self: AsyncNodesManager,
        additional_startup_nodes_info: list[tuple[str, int]] | None = None,
        last_failed_node_name: str | None = None,
    ) -> None:
        nonlocal seen_startup_nodes, seen_failed_node
        seen_startup_nodes = additional_startup_nodes_info
        seen_failed_node = last_failed_node_name
        self.nodes_cache[cached_node.name] = cached_node
        self.default_node = default_node

    with patch.object(
        AsyncNodesManager, "initialize", new=fake_super_initialize
    ) as mock_init:
        await manager.initialize(
            additional_startup_nodes_info=[("127.0.0.1", 7003)],
            last_failed_node_name="127.0.0.1:7000",
        )

    assert mock_init is fake_super_initialize
    assert seen_startup_nodes == [("127.0.0.1", 7003)]
    assert seen_failed_node == "127.0.0.1:7000"
    assert startup_node.__class__ is _AsyncClusterNode
    assert cached_node.__class__ is _AsyncClusterNode
    assert default_node.__class__ is _AsyncClusterNode


@pytest.mark.asyncio
async def test_async_cluster_node_release_disconnects_when_reconnect_required() -> None:
    """When should_reconnect() is True, release() schedules disconnect and drops
    the task reference once complete instead of returning the socket to _free."""
    node = AsyncClusterNode("127.0.0.1", 7001)
    node.__class__ = _AsyncClusterNode

    conn = MagicMock(spec=AsyncConnection)
    conn.should_reconnect.return_value = True
    disconnected: list[AsyncConnection] = []

    async def fake_disconnect(c: AsyncConnection) -> None:
        disconnected.append(c)

    with patch.object(
        AsyncClusterNode, "_disconnect_and_release", side_effect=fake_disconnect
    ):
        node.release(conn)
        pending = list(node._background_tasks)
        assert len(pending) == 1
        await asyncio.gather(*pending)

    assert disconnected == [conn]
    assert conn not in node._free
    assert node._background_tasks == set()


def test_sync_nodes_manager_move_slot_remaps_error() -> None:
    """_NodesManager.move_slot remaps announced host/port before delegating."""

    def fake_remap(addr: tuple[str, int]) -> tuple[str, int]:
        return ("127.0.0.1", addr[1])

    manager = object.__new__(_NodesManager)
    manager.address_remap = fake_remap
    error = MovedError("42 redis-shard-1:7001")
    seen: list[tuple[str, int]] = []

    def fake_super_move_slot(self: NodesManager, e: AskError | MovedError) -> None:
        seen.append((e.host, e.port))

    with patch.object(NodesManager, "move_slot", new=fake_super_move_slot):
        manager.move_slot(error)

    assert seen == [("127.0.0.1", 7001)]
    assert error.node_addr == ("127.0.0.1", 7001)


@pytest.mark.asyncio
async def test_async_nodes_manager_move_slot_remaps_and_upgrades_node() -> None:
    """_AsyncNodesManager.move_slot remaps the error and upgrades the destination node."""

    def fake_remap(addr: tuple[str, int]) -> tuple[str, int]:
        return ("127.0.0.1", addr[1])

    manager = _AsyncNodesManager(
        startup_nodes=[AsyncClusterNode("127.0.0.1", 7000)],
        require_full_coverage=False,
        connection_kwargs={},
        address_remap=fake_remap,
    )
    raw_target = AsyncClusterNode("127.0.0.1", 7001)
    manager.nodes_cache[raw_target.name] = raw_target
    error = MovedError("42 redis-shard-1:7001")
    seen: list[tuple[str, int]] = []

    async def fake_super_move_slot(
        self: AsyncNodesManager, e: AskError | MovedError
    ) -> None:
        seen.append((e.host, e.port))

    with patch.object(AsyncNodesManager, "move_slot", new=fake_super_move_slot):
        await manager.move_slot(error)

    assert seen == [("127.0.0.1", 7001)]
    assert error.node_addr == ("127.0.0.1", 7001)
    assert raw_target.__class__ is _AsyncClusterNode


def test_sync_redis_cluster_upgrades_manager_and_remaps_get_node() -> None:
    """_RedisCluster installs _NodesManager and remaps announced names in get_node."""
    cluster = object.__new__(_RedisCluster)
    raw_manager = MagicMock()
    raw_manager.remap_host_port = lambda host, port: ("127.0.0.1", port)
    target = ClusterNode("127.0.0.1", 7001)

    def fake_super_init(self: RedisCluster, *args, **kwargs) -> None:
        self.nodes_manager = raw_manager

    def fake_super_get_node(
        self: RedisCluster,
        host: str | None = None,
        port: int | None = None,
        node_name: str | None = None,
    ) -> ClusterNode | None:
        return target if (host, port) == ("127.0.0.1", 7001) else None

    with (
        patch.object(RedisCluster, "__init__", new=fake_super_init),
        patch.object(RedisCluster, "get_node", new=fake_super_get_node),
    ):
        cluster.__init__()
        found = cluster.get_node(node_name="redis-shard-1:7001")

    assert cluster.nodes_manager.__class__ is _NodesManager
    assert found is target


@pytest.mark.asyncio
async def test_async_redis_cluster_upgrades_manager_and_remaps_get_node() -> None:
    """_AsyncRedisCluster installs _AsyncNodesManager and returns _AsyncClusterNode."""
    cluster = object.__new__(_AsyncRedisCluster)
    raw_manager = MagicMock()
    raw_manager.remap_host_port = lambda host, port: ("127.0.0.1", port)
    raw_target = AsyncClusterNode("127.0.0.1", 7001)

    def fake_super_init(self: AsyncRedisCluster, *args, **kwargs) -> None:
        self.nodes_manager = raw_manager

    def fake_super_get_node(
        self: AsyncRedisCluster,
        host: str | None = None,
        port: int | None = None,
        node_name: str | None = None,
    ) -> AsyncClusterNode | None:
        return raw_target if (host, port) == ("127.0.0.1", 7001) else None

    with (
        patch.object(AsyncRedisCluster, "__init__", new=fake_super_init),
        patch.object(AsyncRedisCluster, "get_node", new=fake_super_get_node),
    ):
        cluster.__init__()
        found = cluster.get_node(node_name="redis-shard-1:7001")

    assert cluster.nodes_manager.__class__ is _AsyncNodesManager
    assert found is raw_target
    assert found.__class__ is _AsyncClusterNode
