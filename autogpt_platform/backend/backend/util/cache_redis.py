"""The shared cache's Redis clients.

A coroutine uses its event loop's own client (``get_async_redis``), so the
loop serves everything else while Redis answers. A cache answers in
milliseconds or counts as absent, so the cache gives each of its commands at
most ``REDIS_OP_TIMEOUT_S``: a shard that stops answering costs a coroutine
that long, never a hang. The sync client (``get_redis``) waits for Redis and
blocks the thread that calls it: an invalidation it sends must be applied,
not dropped.
"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from functools import cache

from redis.asyncio.cluster import ClusterNode as AsyncClusterNode
from redis.asyncio.cluster import RedisCluster as AsyncRedisCluster
from redis.asyncio.retry import Retry as AsyncRetry
from redis.backoff import NoBackoff
from redis.cluster import ClusterNode, RedisCluster

from backend.data.redis_cluster import _AsyncNodesManager as _AsyncNodesManager
from backend.data.redis_cluster import _AsyncRedisCluster as _AsyncRedisCluster
from backend.data.redis_cluster import _RedisCluster
from backend.util.retry import conn_retry
from backend.util.settings import Settings

logger = logging.getLogger(__name__)
settings = Settings()

# Far above a healthy answer (a few ms), and short enough that a caller who
# gives up and computes the value itself is still quick.
REDIS_OP_TIMEOUT_S = 1.0
# One more try after a reset or refused connection (a restart, a failover).
_RETRIES = 1


@cache
@conn_retry("Redis", "Acquiring cache connection")
def get_redis() -> RedisCluster:
    """The sync client (singleton)."""
    # Local import breaks the redis_client <-> cache module cycle.
    from backend.data.redis_client import _address_remap

    c = _RedisCluster(
        startup_nodes=[
            ClusterNode(settings.config.redis_host, settings.config.redis_port)
        ],
        password=settings.config.redis_password or None,
        decode_responses=False,  # Binary mode for pickle
        max_connections=50,
        socket_keepalive=True,
        socket_connect_timeout=5,
        retry_on_timeout=True,
        address_remap=_address_remap,
    )
    c.ping()
    return c


# An asyncio connection belongs to the loop that opened it, so each loop gets
# a client of its own. Only the loop holds it, so nothing here keeps a loop
# alive, and loop owners must call ``shutdown_asyncgens()`` before
# ``loop.close()`` so the registered finalizer closes the client first.
_LOOP_ATTR = "_shared_cache_redis"
_LOOP_FINALIZER_ATTR = "_shared_cache_redis_finalizer"


async def _close_on_loop_shutdown(
    client: AsyncRedisCluster,
) -> AsyncGenerator[None, None]:
    """Close ``client`` when the owning loop runs ``shutdown_asyncgens()``."""
    try:
        yield
    finally:
        try:
            await _close(client)
        except Exception as e:
            logger.warning(f"Could not close the cache's Redis client: {e!r}")


async def get_async_redis() -> AsyncRedisCluster:
    """This event loop's client, with the cluster's slot map read: an
    uninitialized client sends its first command to any node, which then
    redirects it. Call it within the caller's bound, since it may read the
    map."""
    loop = asyncio.get_running_loop()
    client: AsyncRedisCluster | None = getattr(loop, _LOOP_ATTR, None)
    if client is None:
        client = _new_async_redis()
        finalizer = _close_on_loop_shutdown(client)
        await anext(finalizer)
        setattr(loop, _LOOP_ATTR, client)
        setattr(loop, _LOOP_FINALIZER_ATTR, finalizer)
    return await client.initialize()


async def _close(client: AsyncRedisCluster) -> None:
    """Close ``client``, then each of its node pools: ``aclose()`` skips a
    client that a connection error left due to read the slot map again,
    though its connections are still open. Each attempt is bounded and made
    whatever the one before did; the first failure is raised after all."""
    failures: list[Exception] = []
    for close in (
        client.aclose,
        client.nodes_manager.aclose,
        lambda: client.nodes_manager.aclose("startup_nodes"),
    ):
        try:
            async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                await close()
        except Exception as e:
            failures.append(e)
    if failures:
        raise failures[0]


def _new_async_redis() -> AsyncRedisCluster:
    # Local import breaks the redis_client <-> cache module cycle.
    from backend.data.redis_client import REDIS_MAX_CONNECTIONS, _address_remap

    return _AsyncRedisCluster(
        startup_nodes=[
            AsyncClusterNode(settings.config.redis_host, settings.config.redis_port)
        ],
        password=settings.config.redis_password or None,
        decode_responses=False,  # Binary mode for pickle
        # Each command in flight holds a connection, and past the cap redis-py
        # refuses one rather than waits for it.
        max_connections=REDIS_MAX_CONNECTIONS,
        socket_keepalive=True,
        socket_connect_timeout=REDIS_OP_TIMEOUT_S,
        retry=AsyncRetry(NoBackoff(), _RETRIES),
        address_remap=_address_remap,
        # redis-py 8.1 closes every connection on every fifth MOVED, failing
        # the other commands in flight on them: during a resharding, a stream
        # of reads computed instead. Follow each MOVED on its own, as redis-py
        # does after 8.1. A connection error still makes it read the map again.
        reinitialize_steps=0,
    )
