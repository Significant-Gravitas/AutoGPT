"""
Caching utilities for the AutoGPT platform.

Provides decorators for caching function results with support for:
- In-memory caching with TTL
- Shared Redis-backed caching across processes
- Thread-local caching for request-scoped data
- Thundering herd protection
- LRU eviction with optional TTL refresh
"""

import asyncio
import hashlib
import hmac
import inspect
import logging
import pickle
import threading
import time
import uuid
from collections.abc import Awaitable
from dataclasses import dataclass
from functools import cache, wraps
from typing import Any, Callable, ParamSpec, Protocol, TypeVar, cast, runtime_checkable

import sentry_sdk
from redis.cluster import RedisCluster
from redis.exceptions import MaxConnectionsError
from redis.exceptions import TimeoutError as RedisTimeoutError

from backend.util import tracing
from backend.util.cache_redis import REDIS_OP_TIMEOUT_S
from backend.util.cache_redis import get_async_redis as _get_async_redis
from backend.util.cache_redis import get_redis as _get_redis
from backend.util.settings import Settings

P = ParamSpec("P")
R = TypeVar("R")
R_co = TypeVar("R_co", covariant=True)
T = TypeVar("T")

logger = logging.getLogger(__name__)
settings = Settings()

# Length of the HMAC-SHA256 signature prefix on cached values.
_HMAC_SIG_LEN = 32

# Keys per SCAN call. MATCH filters after the walk, so a scan visits every key
# in the cluster, and Redis's default of 10 makes that one round trip per 10.
_SCAN_BATCH_SIZE = 1000

# RECOMMENDED REDIS CONFIGURATION FOR PRODUCTION:
# Configure Redis with the following settings for optimal caching performance:
#   maxmemory-policy allkeys-lru    # Evict least recently used keys when memory limit reached
#   maxmemory 2gb                   # Set memory limit (adjust based on your needs)
#   save ""                         # Disable persistence if using Redis purely for caching


class _MissingType:
    """Singleton sentinel type — distinct from ``None`` (a valid cached value).

    Using a dedicated class (instead of ``Any = object()``) lets mypy prove
    that comparisons ``result is _MISSING`` narrow the type correctly and
    prevents accidental use of the sentinel where a real value is expected.
    """

    _instance: "_MissingType | None" = None

    def __new__(cls) -> "_MissingType":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "<MISSING>"


# Sentinel returned by ``_get_from_memory`` / ``_get_from_redis`` to mean
# "no entry exists" — distinct from a cached ``None`` value, which is a
# valid result for callers that opt into caching it.
_MISSING = _MissingType()


class _UnreachableType:
    """Sentinel for a Redis read that got no answer in time, or failed. Unlike
    a miss, asking Redis again, or storing the value in it, would only wait
    again, so the caller computes the value and moves on."""

    def __repr__(self) -> str:
        return "<UNREACHABLE>"


_UNREACHABLE = _UnreachableType()


# Redis didn't answer in time, or this process has too many commands in flight
# to send one more: logged as a warning, since a stalled shard or a burst
# would otherwise turn every cached call into a Sentry event.
_NOT_NOW = (TimeoutError, RedisTimeoutError, MaxConnectionsError)

# A coroutine's misses of different keys call the decorated function
# concurrently, up to this many at once per function and event loop (per
# process for the API servers, which run one loop), so a flood of distinct
# keys, such as public store searches, can't flood the database behind them.
# ``cached(max_concurrent_misses=...)`` overrides it. A miss holds its turn
# while the function runs, so a cached coroutine must not call itself: each
# nested miss waits for a turn, and at this depth none is left. Nothing in the
# backend does.
MAX_CONCURRENT_MISSES = 8


def _is_hit(result: Any) -> bool:
    return result is not _MISSING and result is not _UNREACHABLE


class _InFlight:
    """The computation running for each key on one event loop. Callers that
    miss the key while it runs wait for it and share its result, stored or
    not, so one computation answers them all. A computation calls the cached
    function during one of ``turns``, at most ``max_concurrent`` at once. For
    one event loop: a future belongs to one."""

    def __init__(self, max_concurrent: int) -> None:
        self._flights: dict[Any, asyncio.Future[Any]] = {}
        self.turns = asyncio.Semaphore(max_concurrent)

    async def run_batch(self, key: str, compute: Callable[[], Awaitable[T]]) -> T:
        """Share an unversioned batch only until its database read starts.

        Without a generation, a later caller could arrive after another
        worker cleared the cache and must not join a read already in progress.
        """
        batch_key = (None, key)

        async def read() -> T:
            async with self.turns:
                # Admit concurrent misses even when Redis failed immediately.
                await asyncio.sleep(0)
                del self._flights[batch_key]
                return await compute()

        return await self.run(batch_key, read, _private_copies)

    async def run(
        self,
        key: Any,
        compute: Callable[[], Awaitable[T]],
        snapshot: Callable[[T], Callable[[], T]],
    ) -> T:
        """``compute()``'s result, or the running computation's for ``key``:
        each waiting caller gets one from ``snapshot``, taken when the value
        is computed, so whatever its own caller then does to it can't reach
        theirs. Its error is raised to every caller that waited for it; if
        its own caller is cancelled, a waiting one computes instead."""
        while (flight := self._flights.get(key)) is not None:
            try:
                copy = await asyncio.shield(flight)
            except asyncio.CancelledError:
                caller = asyncio.current_task()
                # Only the computation was cancelled, not this caller too.
                if flight.cancelled() and not (caller and caller.cancelling()):
                    # Yields before looking again, so a flight that is never
                    # replaced can't spin the loop past every bound.
                    await asyncio.sleep(0)
                    continue
                raise
            return copy()
        flight = self._flights[key] = asyncio.get_running_loop().create_future()
        try:
            value = await compute()
        except Exception as e:
            flight.set_exception(e)
            flight.exception()  # Retrieved: an error nobody waited for logs nothing.
            raise
        else:
            flight.set_result(snapshot(value))
            return value
        finally:
            if not flight.done():
                flight.cancel()
            if self._flights.get(key) is flight:
                del self._flights[key]


def _private_copies(value: T) -> Callable[[], T]:
    """Copies of a shared-cache value, one per waiting caller, who, as from
    Redis, each get their own: made from the bytes it pickles to now. A value
    that can't be pickled is shared."""
    try:
        pickled = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        return lambda: value
    return lambda: pickle.loads(pickled)


def _the_same(value: T) -> Callable[[], T]:
    """The value itself for every waiting caller, as the in-memory cache
    hands out on a hit."""
    return lambda: value


# Each loop keeps the coordinators of its misses, one per decorated function,
# so they live exactly as long as the loop: a map from loops elsewhere would
# keep each loop alive through the semaphore that binds to it.
_IN_FLIGHT_ATTR = "_shared_cache_in_flight"


def _in_flight_on(
    loop: asyncio.AbstractEventLoop, function: object, max_concurrent: int
) -> _InFlight:
    by_function: dict[object, _InFlight] | None = getattr(loop, _IN_FLIGHT_ATTR, None)
    if by_function is None:
        by_function = {}
        setattr(loop, _IN_FLIGHT_ATTR, by_function)
    in_flight = by_function.get(function)
    if in_flight is None:
        in_flight = by_function[function] = _InFlight(max_concurrent)
    return in_flight


async def coalesce_uncached_read(
    owner: object, key: str, read: Callable[[], Awaitable[T]]
) -> T:
    """*read()*, shared by the callers on this event loop that ask for *owner*'s
    *key* before it starts, as a cached function's misses are when its
    generation can't be read (``_InFlight.run_batch``): nothing is stored, and
    a caller that comes once the read has started makes its own. At most
    ``MAX_CONCURRENT_MISSES`` of *owner*'s reads run at once."""
    in_flight = _in_flight_on(asyncio.get_running_loop(), owner, MAX_CONCURRENT_MISSES)
    return await in_flight.run_batch(key, read)


@dataclass
class CachedValue:
    """Wrapper for cached values with timestamp to avoid tuple ambiguity."""

    result: Any
    timestamp: float


def _make_hashable_key(
    args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, ...]:
    """
    Convert args and kwargs into a hashable cache key.

    Handles unhashable types like dict, list, set by converting them to
    their sorted string representations.
    """

    def make_hashable(obj: Any) -> Any:
        """Recursively convert an object to a hashable representation."""
        if isinstance(obj, dict):
            # Sort dict items to ensure consistent ordering
            return (
                "__dict__",
                tuple(sorted((k, make_hashable(v)) for k, v in obj.items())),
            )
        elif isinstance(obj, (list, tuple)):
            return ("__list__", tuple(make_hashable(item) for item in obj))
        elif isinstance(obj, set):
            return ("__set__", tuple(sorted(make_hashable(item) for item in obj)))
        elif hasattr(obj, "__dict__"):
            # Handle objects with __dict__ attribute
            return ("__obj__", obj.__class__.__name__, make_hashable(obj.__dict__))
        else:
            # For basic hashable types (str, int, bool, None, etc.)
            try:
                hash(obj)
                return obj
            except TypeError:
                # Fallback: convert to string representation
                return ("__str__", str(obj))

    hashable_args = tuple(make_hashable(arg) for arg in args)
    hashable_kwargs = tuple(sorted((k, make_hashable(v)) for k, v in kwargs.items()))
    return (hashable_args, hashable_kwargs)


def _make_redis_key(key: tuple[Any, ...], func_name: str) -> str:
    """Convert a hashable key tuple to a Redis key string.

    Uses SHA-256 instead of Python's built-in ``hash()`` because ``hash()``
    is randomised per-process (``PYTHONHASHSEED``).  In a multi-pod
    deployment every pod must derive the **same** Redis key for the same
    arguments, otherwise cache lookups and invalidations silently miss.
    """
    key_bytes = repr(key).encode()
    digest = hashlib.sha256(key_bytes).hexdigest()
    return f"cache:{func_name}:{digest}"


@runtime_checkable
class CachedFunction(Protocol[P, R_co]):
    """Protocol for cached functions with cache management methods."""

    def cache_clear(self, pattern: str | None = None) -> None:
        """Clear cached entries. If pattern provided, clear matching entries only."""
        return None

    def cache_info(self) -> dict[str, int | None]:
        """Get cache statistics."""
        return {}

    def cache_delete(self, *args: P.args, **kwargs: P.kwargs) -> bool:
        """Delete a specific cache entry by its arguments. Returns True if entry existed."""
        return False

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R_co:
        """Call the cached function."""
        return None  # type: ignore


def cached(
    *,
    maxsize: int = 128,
    ttl_seconds: int,
    shared_cache: bool = False,
    versioned: bool = False,
    refresh_ttl_on_get: bool = False,
    cache_none: bool = True,
    max_concurrent_misses: int = MAX_CONCURRENT_MISSES,
) -> Callable[[Callable[P, R]], CachedFunction[P, R]]:
    """
    Thundering herd safe cache decorator for both sync and async functions.

    Uses double-checked locking to prevent multiple threads/coroutines from
    executing the expensive operation simultaneously during cache misses. For
    a coroutine, concurrent misses of one key share one computation, and
    misses of other keys compute alongside it, up to
    ``max_concurrent_misses`` at once.

    Args:
        maxsize: Maximum number of cached entries (only for in-memory cache)
        ttl_seconds: Time to live in seconds. Required - entries must expire.
        versioned: For async shared caches, isolate reads across full clears.
        shared_cache: If True, use Redis for cross-process caching. A
            coroutine's reads and writes never block its event loop, and are
            best effort: when Redis doesn't answer within
            ``REDIS_OP_TIMEOUT_S``, the value is computed instead.
        refresh_ttl_on_get: If True, refresh TTL when cache entry is accessed (LRU behavior)
        cache_none: If True (default) ``None`` is cached like any other value.
            Set to ``False`` for functions that return ``None`` to signal a
            transient error and should be re-tried on the next call without
            poisoning the cache (e.g. external API calls that may fail).
        max_concurrent_misses: For a coroutine, how many misses of different
            keys may compute at once on one event loop; the rest wait for a
            turn. Bounds the load a burst of distinct keys puts behind it.

    Returns:
        Decorated function with caching capabilities

    Example:
        @cached(ttl_seconds=300)  # 5 minute TTL
        def expensive_sync_operation(param: str) -> dict:
            return {"result": param}

        @cached(ttl_seconds=600, shared_cache=True, refresh_ttl_on_get=True)
        async def expensive_async_operation(param: str) -> dict:
            return {"result": param}

        @cached(ttl_seconds=300, cache_none=False)
        async def fetch_external(id: str) -> dict | None:
            # Returns None on transient error — won't be stored,
            # next call retries instead of returning the stale None.
            ...
    """

    if max_concurrent_misses < 1:
        # No miss could ever start computing.
        raise ValueError(
            f"max_concurrent_misses must be at least 1, not {max_concurrent_misses}"
        )

    def decorator(target_func: Callable[P, R]) -> CachedFunction[P, R]:
        func_name = target_func.__name__
        signature = inspect.signature(target_func)
        if versioned and not (
            shared_cache and inspect.iscoroutinefunction(target_func)
        ):
            raise ValueError("versioned requires an async shared cache")
        generation_key = f"cache-generation:{func_name}"

        async def _generation() -> bytes | str:
            # A fresh random token on eviction, too: never reuse a namespace
            # whose late writes could still be alive on another shard.
            async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                client = await _get_async_redis()
                current = await client.get(generation_key)
                if current is not None:
                    return current
                token = uuid.uuid4().hex.encode()
                previous = await client.set(generation_key, token, nx=True, get=True)
                return previous if isinstance(previous, (bytes, str)) else token

        def _namespace(token: bytes | str) -> str:
            generation = token.decode() if isinstance(token, bytes) else token
            return f"{func_name}:{generation}"

        cache_storage: dict[tuple, CachedValue] = {}
        # Names this function's coordinator on each loop.
        in_flight_token = object()

        def _get_from_redis(redis_key: str) -> Any:
            """Get value from Redis, optionally refreshing TTL.

            Returns the cached value (which may be ``None``) on a hit, or the
            module-level ``_MISSING`` sentinel on a miss / corrupt entry.
            Callers must compare with ``is _MISSING`` so cached ``None`` values
            are not mistaken for misses.
            """
            try:
                if refresh_ttl_on_get:
                    cached_bytes = _get_redis().getex(redis_key, ex=ttl_seconds)
                else:
                    cached_bytes = _get_redis().get(redis_key)
                return _decode(cached_bytes)
            except Exception as e:
                logger.error(f"Redis error during cache check for {func_name}: {e}")
            return _MISSING

        def _decode(cached_bytes: Any) -> Any:
            """The value a stored entry holds, or ``_MISSING``.

            Values are expected to carry an HMAC-SHA256 prefix for integrity
            verification.  Unsigned (legacy) or tampered entries are silently
            discarded and treated as cache misses, so the caller recomputes and
            re-stores them with a valid signature.
            """
            if not cached_bytes or not isinstance(cached_bytes, bytes):
                return _MISSING
            payload = _verify_and_strip(cached_bytes)
            if payload is None:
                if _get_hmac_key() is not None:
                    logger.warning(
                        "[SECURITY] Cache HMAC verification failed "
                        f"for {func_name}, discarding entry: "
                        "possible tampering or legacy unsigned value"
                    )
                return _MISSING
            return pickle.loads(payload)

        def _set_to_redis(redis_key: str, value: Any) -> None:
            """Set HMAC-signed pickled value in Redis with TTL."""
            try:
                pickled = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
                signed = _sign_payload(pickled)
                if signed is None:
                    return
                _get_redis().setex(redis_key, ttl_seconds, signed)
            except Exception as e:
                logger.error(f"Redis error storing cache for {func_name}: {e}")

        async def _aget_from_redis(redis_key: str) -> Any:
            """``_get_from_redis`` for a coroutine: the event loop runs others
            while Redis answers, and stops waiting after ``REDIS_OP_TIMEOUT_S``.
            Returns ``_UNREACHABLE`` when Redis didn't answer, or failed."""
            try:
                async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                    redis = await _get_async_redis()
                    if refresh_ttl_on_get:
                        cached_bytes = await redis.getex(redis_key, ex=ttl_seconds)
                    else:
                        cached_bytes = await redis.get(redis_key)
            except _NOT_NOW as e:
                logger.warning(
                    f"Cache check for {func_name} gave up on Redis ({e!r}); "
                    "computing it instead"
                )
                return _UNREACHABLE
            except Exception as e:
                logger.error(f"Redis error during cache check for {func_name}: {e}")
                return _UNREACHABLE
            try:
                return _decode(cached_bytes)
            except Exception as e:
                logger.error(f"Unreadable cache entry for {func_name}: {e}")
                return _MISSING

        async def _aset_to_redis(redis_key: str, value: Any) -> None:
            """``_set_to_redis`` for a coroutine, bounded the same way."""
            try:
                pickled = pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL)
                signed = _sign_payload(pickled)
                if signed is None:
                    return
                async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
                    redis = await _get_async_redis()
                    await redis.set(redis_key, signed, ex=ttl_seconds)
            except _NOT_NOW as e:
                logger.warning(f"Cache write for {func_name} gave up on Redis ({e!r})")
            except Exception as e:
                logger.error(f"Redis error storing cache for {func_name}: {e}")

        def _get_from_memory(key: tuple) -> Any:
            """Get value from in-memory cache, checking TTL.

            Returns the cached value (which may be ``None``) on a hit, or the
            ``_MISSING`` sentinel on a miss / TTL expiry. See
            ``_get_from_redis`` for the rationale.
            """
            if key in cache_storage:
                cached_data = cache_storage[key]
                if time.time() - cached_data.timestamp < ttl_seconds:
                    logger.debug(
                        f"Cache hit for {func_name} args: {key[0]} kwargs: {key[1]}"
                    )
                    return cached_data.result
            return _MISSING

        def _set_to_memory(key: tuple, value: Any) -> None:
            """Set value in in-memory cache with timestamp."""
            cache_storage[key] = CachedValue(result=value, timestamp=time.time())

            # Cleanup if needed
            if len(cache_storage) > maxsize:
                cutoff = maxsize // 2
                oldest_keys = list(cache_storage.keys())[:-cutoff] if cutoff > 0 else []
                for old_key in oldest_keys:
                    cache_storage.pop(old_key, None)

        if inspect.iscoroutinefunction(target_func):

            def _in_flight() -> _InFlight:
                return _in_flight_on(
                    asyncio.get_running_loop(), in_flight_token, max_concurrent_misses
                )

            @wraps(target_func)
            async def async_wrapper(*args: P.args, **kwargs: P.kwargs):
                key = _make_hashable_key(*_bind_arguments(signature, args, kwargs))
                namespace = func_name
                if versioned:
                    try:
                        namespace = _namespace(await _generation())
                    except Exception as exc:
                        logger.warning(
                            "Cannot read cache generation for %s: %r", func_name, exc
                        )
                        return await _in_flight().run_batch(
                            _make_redis_key(key, func_name),
                            lambda: target_func(*args, **kwargs),
                        )
                redis_key = _make_redis_key(key, namespace) if shared_cache else ""

                if shared_cache:
                    result = await _aget_from_redis(redis_key)
                else:
                    result = _get_from_memory(key)
                if _is_hit(result):
                    return result

                in_flight = _in_flight()

                async def compute() -> Any:
                    # Double-check: another coroutine might have populated
                    # cache. Not when Redis just went unanswered: asking it
                    # again, or storing the value, would only wait again.
                    found = result
                    if found is not _UNREACHABLE:
                        if shared_cache:
                            found = await _aget_from_redis(redis_key)
                        else:
                            found = _get_from_memory(key)
                        if _is_hit(found):
                            return found

                    # Cache miss - execute function, during a turn: only the
                    # call itself, so a Redis that stalls the reads and the
                    # write around it holds no turn from other keys' misses.
                    logger.debug(f"Cache miss for {func_name}")
                    async with in_flight.turns:
                        value = await target_func(*args, **kwargs)

                    # Store result (skip ``None`` if the caller opted out of
                    # caching it — used for transient-error sentinels).
                    if found is not _UNREACHABLE and (cache_none or value is not None):
                        if shared_cache:
                            await _aset_to_redis(redis_key, value)
                        else:
                            _set_to_memory(key, value)
                    return value

                # Slow path: one caller per key computes it, and the ones that
                # miss it meanwhile share its result; misses for other keys
                # don't wait for it.
                # The shared cache's own key: arguments Python counts as equal,
                # such as ``True`` and ``1``, are different entries in Redis.
                if shared_cache:
                    return await in_flight.run(redis_key, compute, _private_copies)
                return await in_flight.run(key, compute, _the_same)

            wrapper = async_wrapper

        else:
            # Sync function with threading.Lock
            cache_lock = threading.Lock()

            @wraps(target_func)
            def sync_wrapper(*args: P.args, **kwargs: P.kwargs):
                key = _make_hashable_key(*_bind_arguments(signature, args, kwargs))
                redis_key = _make_redis_key(key, func_name) if shared_cache else ""

                # Fast path: check cache without lock
                if shared_cache:
                    result = _get_from_redis(redis_key)
                    if result is not _MISSING:
                        return result
                else:
                    result = _get_from_memory(key)
                    if result is not _MISSING:
                        return result

                # Slow path: acquire lock for cache miss/expiry
                with cache_lock:
                    # Double-check: another thread might have populated cache
                    if shared_cache:
                        result = _get_from_redis(redis_key)
                        if result is not _MISSING:
                            return result
                    else:
                        result = _get_from_memory(key)
                        if result is not _MISSING:
                            return result

                    # Cache miss - execute function
                    logger.debug(f"Cache miss for {func_name}")
                    result = target_func(*args, **kwargs)

                    # Store result (skip ``None`` if the caller opted out of
                    # caching it — used for transient-error sentinels).
                    if cache_none or result is not None:
                        if shared_cache:
                            _set_to_redis(redis_key, result)
                        else:
                            _set_to_memory(key, result)

                    return result

            wrapper = sync_wrapper

        # Add cache management methods
        def cache_clear(pattern: str | None = None) -> None:
            """Clear cache entries. If pattern provided, clear matching entries."""
            if shared_cache:
                if versioned and not pattern:
                    # All processes switch keys, including for in-flight
                    # deduplication. Entries under the old token expire by TTL.
                    _get_redis().set(generation_key, uuid.uuid4().hex.encode())
                    return
                namespace = func_name
                if versioned:
                    namespace = _namespace(_get_redis().get(generation_key) or b"")
                # SCAN must fan out across every primary on a cluster — without
                # target_nodes the scan only walks the shard the client is
                # bound to, leaving stale keys on the other shards.
                match_pattern = (
                    f"cache:{namespace}:{pattern}"
                    if pattern
                    else f"cache:{func_name}:*"
                )
                # One span for the whole sweep: a span per SCAN page fills the
                # caller's transaction past the SDK's span limit.
                with (
                    sentry_sdk.start_span(op="db.redis", name="SCAN cache keys"),
                    tracing.suppress_child_spans(),
                ):
                    keys = list(
                        _get_redis().scan_iter(
                            match_pattern,
                            count=_SCAN_BATCH_SIZE,
                            target_nodes=RedisCluster.PRIMARIES,
                        )
                    )

                if keys:
                    pipeline = _get_redis().pipeline()
                    for key in keys:
                        pipeline.delete(key)
                    pipeline.execute()
            else:
                if pattern:
                    # For in-memory cache, pattern matching not supported
                    logger.warning(
                        "Pattern-based clearing not supported for in-memory cache"
                    )
                else:
                    cache_storage.clear()

        def cache_info() -> dict[str, int | None]:
            if shared_cache:
                namespace = func_name
                if versioned:
                    namespace = _namespace(_get_redis().get(generation_key) or b"")
                cache_keys = list(
                    _get_redis().scan_iter(
                        f"cache:{namespace}:*",
                        count=_SCAN_BATCH_SIZE,
                        target_nodes=RedisCluster.PRIMARIES,
                    )
                )
                return {
                    "size": len(cache_keys),
                    "maxsize": None,  # Redis manages its own size
                    "ttl_seconds": ttl_seconds,
                }
            else:
                return {
                    "size": len(cache_storage),
                    "maxsize": maxsize,
                    "ttl_seconds": ttl_seconds,
                }

        def cache_delete(*args, **kwargs) -> bool:
            """Delete a specific cache entry. Returns True if entry existed."""
            key = _make_hashable_key(*_bind_arguments(signature, args, kwargs))
            if shared_cache:
                namespace = func_name
                if versioned:
                    namespace = _namespace(_get_redis().get(generation_key) or b"")
                redis_key = _make_redis_key(key, namespace)
                deleted_count = cast(int, _get_redis().delete(redis_key))
                return deleted_count > 0
            else:
                if key in cache_storage:
                    del cache_storage[key]
                    return True
                return False

        setattr(wrapper, "cache_clear", cache_clear)
        setattr(wrapper, "cache_info", cache_info)
        setattr(wrapper, "cache_delete", cache_delete)

        return cast(CachedFunction[P, R], wrapper)

    return decorator


def _bind_arguments(
    signature: inspect.Signature, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Key a call by parameter name, so ``f("u1")``, ``f(user_id="u1")`` (how the
    service RPC calls) and an omitted default all share one entry. A call that
    doesn't bind raises its ``TypeError`` before any cache lookup."""
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    return (), dict(bound.arguments)


def _sign_payload(data: bytes) -> bytes | None:
    """Return *signature + data* (32-byte HMAC-SHA256 prefix), or `None` when
    there is no key, in which case the entry must not be stored."""
    key = _get_hmac_key()
    if key is None:
        return None
    sig = hmac.new(key, data, hashlib.sha256).digest()
    return sig + data


def _verify_and_strip(blob: bytes) -> bytes | None:
    """Verify the HMAC prefix and return the payload, or `None`.

    `None` whenever there is no key: nothing can be verified, so every entry
    counts as a miss rather than being trusted.

    During deployment, the cache may still contain unsigned (legacy) entries.
    These will fail verification and return `None`, causing callers to treat
    them as cache misses.  The value is then recomputed and stored with a valid
    HMAC signature.  This means the transition is fully automatic: no cache
    flush is required, and all entries self-heal on next access within their
    TTL window (max 1 hour for the longest-lived entries).
    """
    key = _get_hmac_key()
    if key is None or len(blob) <= _HMAC_SIG_LEN:
        return None
    sig, data = blob[:_HMAC_SIG_LEN], blob[_HMAC_SIG_LEN:]
    expected = hmac.new(key, data, hashlib.sha256).digest()
    if hmac.compare_digest(sig, expected):
        return data
    return None


@cache
def _get_hmac_key() -> bytes | None:
    """The key cached values are signed and verified with, or `None`.

    Uses `encryption_key` — a backend-only secret that Redis never sees, so a
    Redis writer cannot forge a signature. Unset, there is no key to sign or
    verify with, and the shared cache refuses both rather than trust what it
    cannot check.
    """
    secret = settings.secrets.encryption_key
    if not secret:
        logger.error(
            "[SECURITY] No encryption_key configured: the shared Redis cache is "
            "disabled, since its entries can be neither signed nor trusted. "
            "Set ENCRYPTION_KEY to enable it."
        )
        return None
    return hashlib.sha256(secret.encode()).digest()


def thread_cached(func):
    """
    Thread-local cache decorator for both sync and async functions.

    Each thread gets its own cache, which is useful for request-scoped caching
    in web applications where you want to cache within a single request but
    not across requests.

    Args:
        func: The function to cache

    Returns:
        Decorated function with thread-local caching

    Example:
        @thread_cached
        def expensive_operation(param: str) -> dict:
            return {"result": param}

        @thread_cached  # Works with async too
        async def expensive_async_operation(param: str) -> dict:
            return {"result": param}
    """
    thread_local = threading.local()

    def _clear():
        if hasattr(thread_local, "cache"):
            del thread_local.cache

    if inspect.iscoroutinefunction(func):

        @wraps(func)
        async def async_wrapper(*args, **kwargs):
            cache = getattr(thread_local, "cache", None)
            if cache is None:
                cache = thread_local.cache = {}
            key = _make_hashable_key(args, kwargs)
            if key not in cache:
                cache[key] = await func(*args, **kwargs)
            return cache[key]

        setattr(async_wrapper, "clear_cache", _clear)
        return async_wrapper

    else:

        @wraps(func)
        def sync_wrapper(*args, **kwargs):
            cache = getattr(thread_local, "cache", None)
            if cache is None:
                cache = thread_local.cache = {}
            key = _make_hashable_key(args, kwargs)
            if key not in cache:
                cache[key] = func(*args, **kwargs)
            return cache[key]

        setattr(sync_wrapper, "clear_cache", _clear)
        return sync_wrapper


def clear_thread_cache(func: Callable) -> None:
    """Clear thread-local cache for a function."""
    if clear := getattr(func, "clear_cache", None):
        clear()
