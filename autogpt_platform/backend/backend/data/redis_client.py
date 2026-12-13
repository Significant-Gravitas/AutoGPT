import asyncio
import logging
import os
import socket
import threading
import time
from collections.abc import AsyncGenerator
from weakref import ReferenceType, WeakKeyDictionary, ref

from dotenv import load_dotenv
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from redis.asyncio.cluster import ClusterNode as AsyncClusterNode
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.asyncio.retry import Retry as AsyncRetry
from redis.backoff import ExponentialBackoff, NoBackoff
from redis.cluster import ClusterNode, RedisCluster
from redis.exceptions import ClusterDownError
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import MovedError, RedisError
from redis.exceptions import TimeoutError as RedisTimeoutError
from redis.retry import Retry

from backend.util.cache import cached
from backend.util.retry import conn_retry

load_dotenv()

# Prefer the cluster env vars so the cluster-only image can co-exist with
# old-image pods still reading REDIS_HOST during a rollout.
HOST = os.getenv("REDIS_CLUSTER_HOST") or os.getenv("REDIS_HOST", "localhost")
PORT = int(os.getenv("REDIS_CLUSTER_PORT") or os.getenv("REDIS_PORT", "6379"))
PASSWORD = os.getenv("REDIS_PASSWORD", None)

# Fail-fast on a wedged endpoint instead of blocking on no-response TCP.
SOCKET_TIMEOUT = float(os.getenv("REDIS_SOCKET_TIMEOUT", "30"))
SOCKET_CONNECT_TIMEOUT = float(os.getenv("REDIS_SOCKET_CONNECT_TIMEOUT", "5"))
# PING on idle sockets to detect half-open connections without waiting for
# the OS TCP keepalive (~2h default).
HEALTH_CHECK_INTERVAL = int(os.getenv("REDIS_HEALTH_CHECK_INTERVAL", "30"))
# A pub/sub subscription that has heard nothing for PUBSUB_PING_AFTER seconds
# PINGs its shard, and is reported lost when no reply comes within
# PUBSUB_PONG_TIMEOUT: a partitioned shard closes nothing, so only a missing
# reply gives it away (see ``sharded_pubsub``).
PUBSUB_PING_AFTER = float(os.getenv("REDIS_PUBSUB_PING_AFTER", "15"))
PUBSUB_PONG_TIMEOUT = float(os.getenv("REDIS_PUBSUB_PONG_TIMEOUT", "10"))

# Skip the HOST-pinning remap when each shard's announced hostname resolves
# directly (e.g. compose DNS names redis-0/redis-1/redis-2).
USE_ANNOUNCED_ADDRESS = os.getenv("REDIS_USE_ANNOUNCED_ADDRESS", "").lower() in (
    "1",
    "true",
    "yes",
)

# Per-node pool cap. redis-py 8.x lowered the default from 2**31 to 100 and
# raises MaxConnectionsError instead of waiting, so one wide graph fan-out on
# an executor's shared loop failed lock and publish calls. 10000 matches the
# server's default `maxclients`, so the server limit is the one that binds.
REDIS_MAX_CONNECTIONS = int(os.getenv("REDIS_MAX_CONNECTIONS", "10000"))

# Retry transient cluster errors internally so a rotation blip never surfaces
# as a graph-exec 500.
REDIS_RETRY_ATTEMPTS = int(os.getenv("REDIS_RETRY_ATTEMPTS", "5"))

# The shard lookup joins a cold client build that ``conn_retry`` retries for
# minutes while Redis is down; bound it like the rest of the stream open, so
# an outage fails the one open instead of holding it.
RESOLVE_SHARD_TIMEOUT_S = 15.0

# Errors that should trigger a per-command retry inside the redis-py client.
TRANSIENT_REDIS_ERRORS: tuple[type[RedisError], ...] = (
    RedisConnectionError,
    RedisTimeoutError,
    ClusterDownError,
)

logger = logging.getLogger(__name__)

# Aliases so call-sites don't care which class this is.
RedisClient = RedisCluster
AsyncRedisClient = AsyncRedisCluster


def _build_retry() -> Retry:
    """Per-command retry with exponential backoff (0.1s → 10s cap)."""
    return Retry(
        backoff=ExponentialBackoff(cap=10, base=0.1),
        retries=REDIS_RETRY_ATTEMPTS,
        supported_errors=TRANSIENT_REDIS_ERRORS,
    )


def _build_async_retry() -> AsyncRetry:
    """Async sibling of :func:`_build_retry` — redis-py ships separate sync
    and async ``Retry`` classes; passing the wrong one fails type checks."""
    return AsyncRetry(
        backoff=ExponentialBackoff(cap=10, base=0.1),
        retries=REDIS_RETRY_ATTEMPTS,
        supported_errors=TRANSIENT_REDIS_ERRORS,
    )


def _address_remap(addr: tuple[str, int]) -> tuple[str, int]:
    """Pin each shard to the seed `HOST`, keep its announced port.

    Set `REDIS_USE_ANNOUNCED_ADDRESS=true` when the announced shard FQDNs
    resolve directly (e.g. each pod has its own DNS).
    """
    if USE_ANNOUNCED_ADDRESS:
        return addr
    _, port = addr
    return HOST, port


@conn_retry("Redis", "Acquiring connection")
def connect() -> RedisClient:
    c = RedisCluster(
        startup_nodes=[ClusterNode(HOST, PORT)],
        password=PASSWORD,
        decode_responses=True,
        socket_timeout=SOCKET_TIMEOUT,
        socket_connect_timeout=SOCKET_CONNECT_TIMEOUT,
        socket_keepalive=True,
        health_check_interval=HEALTH_CHECK_INTERVAL,
        max_connections=REDIS_MAX_CONNECTIONS,
        address_remap=_address_remap,
        # Drives both per-command retries and the cluster-level retry counter.
        retry=_build_retry(),
    )
    # Close on PING failure so retries don't leak ClusterNodes (AUTOGPT-SERVER-8T1).
    try:
        c.ping()
    except Exception:
        try:
            c.close()
        except Exception:
            pass
        raise
    return c


def connect_once(timeout: float) -> RedisClient:
    """One attempt, short timeouts, no retries: for callers with a fallback of their own."""
    c = RedisCluster(
        startup_nodes=[ClusterNode(HOST, PORT)],
        password=PASSWORD,
        decode_responses=True,
        socket_timeout=timeout,
        socket_connect_timeout=timeout,
        socket_keepalive=True,
        health_check_interval=HEALTH_CHECK_INTERVAL,
        max_connections=REDIS_MAX_CONNECTIONS,
        address_remap=_address_remap,
        retry=Retry(NoBackoff(), 0),
    )
    try:
        c.ping()
    except Exception:
        try:
            c.close()
        except Exception:
            pass
        raise
    return c


@conn_retry("Redis", "Releasing connection")
def disconnect():
    get_redis().close()
    get_redis.cache_clear()


@cached(ttl_seconds=3600)
def get_redis() -> RedisClient:
    return connect()


@conn_retry("AsyncRedis", "Acquiring connection")
async def connect_async() -> AsyncRedisClient:
    c = AsyncRedisCluster(
        startup_nodes=[AsyncClusterNode(HOST, PORT)],
        password=PASSWORD,
        decode_responses=True,
        socket_timeout=SOCKET_TIMEOUT,
        socket_connect_timeout=SOCKET_CONNECT_TIMEOUT,
        socket_keepalive=True,
        health_check_interval=HEALTH_CHECK_INTERVAL,
        max_connections=REDIS_MAX_CONNECTIONS,
        address_remap=_address_remap,
        # redis-py 6.x AsyncRedisCluster ignores `retry_on_error` — the cluster
        # retry path uses a hardcoded {Timeout, Connection, ClusterDown} set.
        # Pass `retry` only to match the sync RedisCluster call above.
        retry=_build_async_retry(),
        # redis-py 8.1's default reinitialize_steps=5 aclose()s every node's
        # connections on every fifth MOVED — including sockets mid-command on
        # this shared client. Zero would end that churn, but the transaction
        # pipeline strategy refreshes its slot map only through this counter
        # (it never move_slots a MovedError), so a key written only through
        # pipeline(transaction=True) — the rate-limit counters — would retry
        # the dead shard until its retries ran out after a failover. Fifty
        # keeps that refresh path alive while the aclose() lands ten times
        # less often than the default; single MOVEDs still patch the slot.
        reinitialize_steps=50,
    )
    # Close on PING failure so retries don't leak ClusterNodes (AUTOGPT-SERVER-8V6/8V4/8V3).
    # BaseException: a cancelled PING (a bounded caller gave up) must close too.
    try:
        # Populate the slot map up front: 8.1 builds it lazily, and a fresh
        # client's first keyed command would route off an empty map.
        await c.initialize()
        await c.ping()
    except BaseException:
        try:
            await _force_close_async_cluster(c)
        except Exception:
            pass
        raise
    return c


async def _force_close_async_cluster(client: AsyncRedisClient) -> None:
    """Close an async cluster client and its node pools.

    redis-py 8.1's ``aclose()`` no-ops once a connection error flips the
    client back to uninitialized (``_initialize = True``), so a client
    discarded after a failed command keeps its node sockets. Close the
    nodes manager directly as well so the sockets are really released.
    """
    try:
        await client.aclose()
    finally:
        nodes_manager = getattr(client, "nodes_manager", None)
        if nodes_manager is not None:
            await nodes_manager.aclose()
            await nodes_manager.aclose("startup_nodes")


# Async Redis connections bind to the loop where they are first used.
_async_clients: WeakKeyDictionary[asyncio.AbstractEventLoop, AsyncRedisClient] = (
    WeakKeyDictionary()
)
_async_client_finalizers: WeakKeyDictionary[
    asyncio.AbstractEventLoop, AsyncGenerator[None, None]
] = WeakKeyDictionary()
_async_client_locks: WeakKeyDictionary[
    asyncio.AbstractEventLoop, ReferenceType[asyncio.Lock]
] = WeakKeyDictionary()


def _get_async_client_lock(loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
    lock_ref = _async_client_locks.get(loop)
    lock = lock_ref() if lock_ref is not None else None
    if lock is None:
        lock = asyncio.Lock()
        _async_client_locks[loop] = ref(lock)
    return lock


@conn_retry("AsyncRedis", "Releasing connection")
async def disconnect_async():
    loop = asyncio.get_running_loop()
    async with _get_async_client_lock(loop):
        client = _async_clients.pop(loop, None)
        finalizer = _async_client_finalizers.pop(loop, None)
        if finalizer is not None:
            await finalizer.aclose()
        elif client is not None:
            await _force_close_async_cluster(client)


async def get_redis_async() -> AsyncRedisClient:
    loop = asyncio.get_running_loop()
    async with _get_async_client_lock(loop):
        client = _async_clients.get(loop)
        if client is None:
            client = await connect_async()
            try:
                finalizer = _close_async_client_on_loop_shutdown(client)
                await anext(finalizer)
            except BaseException:
                # A cancelled caller leaves the connected client uncached;
                # close it rather than leak it.
                await _force_close_async_cluster(client)
                raise
            _async_clients[loop] = client
            _async_client_finalizers[loop] = finalizer
        return client


async def _close_async_client_on_loop_shutdown(
    client: AsyncRedisClient,
) -> AsyncGenerator[None, None]:
    """Close a loop-owned client during ``loop.shutdown_asyncgens()``."""
    try:
        yield
    finally:
        loop = asyncio.get_running_loop()
        if _async_clients.get(loop) is client:
            _async_clients.pop(loop, None)
            _async_client_finalizers.pop(loop, None)
        await _force_close_async_cluster(client)


# Sharded pub/sub only delivers on the keyslot-owning shard; subscribers
# need a plain (Async)Redis connection pinned to that node.


def resolve_shard_for_channel(channel: str) -> tuple[str, int]:
    """Return the ``(host, port)`` of the shard that owns the channel's keyslot.

    Applies the configured ``_address_remap`` so callers connect through the
    same address the cluster client uses.
    """
    cluster = get_redis()
    node = cluster.get_node_from_key(channel)
    if node is None:
        raise RuntimeError(f"No cluster node owns the keyslot for channel {channel!r}")
    return _address_remap((node.host, node.port))


async def resolve_shard_for_channel_async(channel: str) -> tuple[str, int]:
    """Async variant of :func:`resolve_shard_for_channel`.

    Reads the loop's async cluster client, so a cold slot map does cluster
    discovery with async I/O instead of blocking the event loop on the sync
    client's connect. The lookup is bounded like the rest of the stream
    open: a client that can't be built in time fails the one open, and the
    caller reports the stream lost and retries.
    """
    async with asyncio.timeout(RESOLVE_SHARD_TIMEOUT_S):
        cluster = await get_redis_async()
        # Never read the map of a client that hasn't initialized: 8.1 builds
        # the slot map lazily, and a fresh client's slots_cache is empty.
        # Idempotent no-op once the client is initialized.
        await cluster.initialize()
    node = cluster.get_node_from_key(channel)
    if node is None:
        raise RuntimeError(f"No cluster node owns the keyslot for channel {channel!r}")
    # The async ClusterNode types its port str | int; the remap wants int.
    return _address_remap((node.host, int(node.port)))


def follow_moved_slot(error: MovedError) -> None:
    """Point the cached slot map at the shard a MOVED reply named.

    ``resolve_shard_for_channel`` reads ``get_redis()``'s slot map, which only
    a command through that client corrects, and it stays cached for an hour:
    without this, a listener resubscribing after a reshard keeps dialling the
    shard that no longer owns its channel.
    """
    get_redis().nodes_manager.move_slot(error)


async def follow_moved_slot_async(error: MovedError) -> None:
    """Async variant of :func:`follow_moved_slot`, for the async client's map.

    redis-py 8.1's ``NodesManager.move_slot`` stores the host the redirect
    announces without running ``address_remap`` over it (only the CLUSTER
    SLOTS path applies the remap). CI's cluster announces docker hostnames
    the runner can't resolve, so the stored owner is rewritten through the
    remap here — matching what every other map read returns.
    """
    client = await get_redis_async()
    await client.nodes_manager.move_slot(error)
    _remap_moved_slot_owner(client.nodes_manager, error.slot_id)


def _remap_moved_slot_owner(nodes_manager, slot_id: int) -> None:
    """Rewrite a MOVED-patched slot owner through the client's address remap."""
    slot_nodes = nodes_manager.slots_cache.get(slot_id)
    if not slot_nodes:
        return
    node = slot_nodes[0]
    host, port = nodes_manager.remap_host_port(node.host, int(node.port))
    if host == "localhost":
        # ClusterNode resolves "localhost" on construction; keep the cache
        # key consistent with the CLUSTER SLOTS-discovered nodes.
        host = socket.gethostbyname(host)
    new_name = f"{host}:{port}"
    if new_name == node.name:
        return
    existing = nodes_manager.nodes_cache.get(new_name)
    if existing is not None:
        # Point the slot at the remap-consistent node CLUSTER SLOTS already
        # discovered, and drop the redirect's announced duplicate.
        slot_nodes[0] = existing
        nodes_manager.nodes_cache.pop(node.name, None)
        if nodes_manager.default_node is node:
            nodes_manager.default_node = existing
        return
    nodes_manager.nodes_cache.pop(node.name, None)
    node.host, node.port, node.name = host, port, new_name
    # redis-py 8.1 builds each new connection from connection_kwargs in
    # ClusterNode.acquire_connection(): leave the redirect's announced address
    # here and keyed commands keep dialling it until a full topology refresh.
    node.connection_kwargs["host"], node.connection_kwargs["port"] = host, port
    nodes_manager.nodes_cache[new_name] = node


def refresh_slot_map() -> None:
    """Re-read which shard owns which slot, at most every few seconds: a
    shard-pinned connection that can't reach its shard may be dialling one
    that failed over. Blocks on the network; call it off the event loop.
    Skipped while another refresh is running, so a long outage holds at most
    one worker thread here."""
    global _slot_map_refreshed_at
    if not _slot_map_refresh_lock.acquire(blocking=False):
        return
    try:
        now = time.monotonic()
        if now - _slot_map_refreshed_at < _SLOT_MAP_REFRESH_EVERY_S:
            return
        _slot_map_refreshed_at = now
        get_redis().nodes_manager.initialize()
    finally:
        _slot_map_refresh_lock.release()


_SLOT_MAP_REFRESH_EVERY_S = 5.0
_slot_map_refreshed_at = float("-inf")
_slot_map_refresh_lock = threading.Lock()


async def refresh_slot_map_async() -> None:
    """Async variant of :func:`refresh_slot_map`, for the async client's map.

    Each loop-owned client has its own cooldown. The check-and-set can't
    interleave between awaits on the client's loop.
    """
    client = await get_redis_async()
    now = _async_slot_map_clock()
    last_refresh = _async_slot_map_refreshed_at.get(client, float("-inf"))
    if now - last_refresh < _SLOT_MAP_REFRESH_EVERY_S:
        return
    _async_slot_map_refreshed_at[client] = now
    await client.nodes_manager.initialize()


_async_slot_map_refreshed_at: WeakKeyDictionary[AsyncRedisClient, float] = (
    WeakKeyDictionary()
)
_async_slot_map_clock = time.monotonic


@conn_retry("RedisShardedPubSub", "Acquiring connection")
def connect_sharded_pubsub(channel: str) -> Redis:
    """Open a plain ``Redis`` connection pinned to the channel's owning shard."""
    host, port = resolve_shard_for_channel(channel)
    # socket_timeout=None on purpose: a quiet subscription is healthy, so a
    # socket read timeout mustn't end it. ShardedSubscription checks liveness
    # above the socket instead: it bounds each read, PINGs a quiet stream, and
    # turns off redis-py's retry, so a lost connection is reported rather than
    # silently resubscribed.
    c = Redis(
        host=host,
        port=port,
        password=PASSWORD,
        decode_responses=True,
        socket_timeout=None,
        socket_connect_timeout=SOCKET_CONNECT_TIMEOUT,
        socket_keepalive=True,
        health_check_interval=HEALTH_CHECK_INTERVAL,
    )
    try:
        c.ping()
    except Exception:
        try:
            c.close()
        except Exception:
            pass
        raise
    return c


@conn_retry("AsyncRedisShardedPubSub", "Acquiring connection")
async def connect_sharded_pubsub_async(channel: str) -> AsyncRedis:
    """Async variant of :func:`connect_sharded_pubsub`."""
    host, port = await resolve_shard_for_channel_async(channel)
    # socket_timeout=None: see ``connect_sharded_pubsub``.
    c = AsyncRedis(
        host=host,
        port=port,
        password=PASSWORD,
        decode_responses=True,
        socket_timeout=None,
        socket_connect_timeout=SOCKET_CONNECT_TIMEOUT,
        socket_keepalive=True,
        health_check_interval=HEALTH_CHECK_INTERVAL,
    )
    try:
        await c.ping()
    except Exception:
        try:
            await c.close()
        except Exception:
            pass
        raise
    return c
