"""Shared Redis helpers for patterns that need client-side atomicity.

Redis is a wonderful key-value store but has ergonomic gaps that every
app ends up papering over the same way — usually as ad-hoc Lua EVALs or
raw pipelines scattered across the codebase.  This module collects the
patterns we actually use into a single place:

- :func:`incr_with_ttl` — atomic INCR + set TTL (Redis has no native
  "increment and set TTL on first bump" command).  Implemented with
  ``pipeline(transaction=True)`` (MULTI/EXEC) — no Lua needed.
- :func:`capped_rpush` — push to a bounded list (RPUSH + LTRIM + EXPIRE +
  LLEN) atomically.  Pipeline-based.
- :func:`hash_compare_and_set` — set a hash field only if its current
  value matches an expected one.  Genuinely needs Lua because the
  condition depends on the current value (pipeline can't branch).
- :func:`string_compare_and_set` — the same for a plain string key, with
  delete as the "new value" option (ownership-checked release/handover).

Everything sharable lives here.  If a new Lua script is tempting in
application code, add a helper here first — callers should not touch
``redis.eval`` / ``pipeline(transaction=True)`` directly for anything
this module can cover.
"""

import time
from enum import IntEnum
from typing import Any, cast

from redis.crc import key_slot
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from backend.data.redis_client import AsyncRedisClient, RedisClient

# ---------------------------------------------------------------------------
# Lua scripts — registered centrally so there is exactly ONE authoritative
# copy per pattern and ``SCRIPT LOAD`` can be amortised in future if needed.
# ---------------------------------------------------------------------------

# Compare-and-set on a hash field.  Returns 1 if swapped, 0 if the current
# value didn't match.  Needs Lua because the SET is conditional on a GET
# result (MULTI/EXEC cannot branch on intermediate replies).
#
#   KEYS[1]  hash key
#   ARGV[1]  hash field
#   ARGV[2]  expected current value
#   ARGV[3]  new value
#   ARGV[4]  optional guard field which, when set and non-empty, must equal ARGV[5]
#   KEYS[2]  optional companion string key (must share the hash's cluster slot)
#   ARGV[6]  companion string value
#   ARGV[7]  companion string TTL in seconds
#   ARGV[8:] companion field/value pairs written only on a successful swap
_HASH_CAS_LUA = """
if redis.call('HGET', KEYS[1], ARGV[1]) ~= ARGV[2] then
    return 0
end
if ARGV[4] and ARGV[4] ~= '' then
    local guard = redis.call('HGET', KEYS[1], ARGV[4])
    if guard and guard ~= '' and guard ~= ARGV[5] then
        return 0
    end
end
if #KEYS == 2 then
    redis.call('SET', KEYS[2], ARGV[6], 'EX', ARGV[7])
end
redis.call('HSET', KEYS[1], ARGV[1], ARGV[3])
for i = 8, #ARGV, 2 do
    redis.call('HSET', KEYS[1], ARGV[i], ARGV[i + 1])
end
return 1
"""

_HASH_FIELD_COMPARE_DELETE_LUA = """
if redis.call('HGET', KEYS[1], ARGV[1]) ~= ARGV[2] then
    return 0
end
return redis.call('HDEL', KEYS[1], ARGV[1])
"""


_HASH_COMPARE_DELETE_LUA = """
if redis.call('HGET', KEYS[1], ARGV[1]) ~= ARGV[2] then
    return 0
end
return redis.call('DEL', KEYS[1])
"""

# Compare-and-set on a string key.  Returns 1 if swapped, 0 otherwise.
#
#   KEYS[1]  key
#   ARGV[1]  expected current value
#   ARGV[2]  new value, or "" to delete the key
#   ARGV[3]  expiry value for the new value
#   ARGV[4]  "1" to also swap when the key is missing
#   ARGV[5]  "EX" for relative seconds or "PXAT" for an absolute millisecond deadline
_STRING_CAS_LUA = """
local current = redis.call('GET', KEYS[1])
if current ~= ARGV[1] and not (current == false and ARGV[4] == '1') then
    return 0
end
if ARGV[2] == '' then
    redis.call('DEL', KEYS[1])
else
    redis.call('SET', KEYS[1], ARGV[2], ARGV[5], ARGV[3])
end
return 1
"""

_POP_MATCHING_PREFIX_LUA = """
local current = redis.call('LRANGE', KEYS[1], 0, #ARGV - 1)
if #current ~= #ARGV then return {} end
for i = 1, #ARGV do
    if current[i] ~= ARGV[i] then return {} end
end
redis.call('LTRIM', KEYS[1], #ARGV, -1)
return current
"""

_TAKE_LIST_AND_HOLD_LUA = """
local guarded = redis.call('HGET', KEYS[1], ARGV[1]) == ARGV[2]
local items = redis.call('LRANGE', KEYS[2], 0, -1)
redis.call('DEL', KEYS[2])
if guarded then
    redis.call('HSET', KEYS[1], ARGV[3], ARGV[4])
end
return items
"""

# Push to a capped list only when a hash field currently matches the expected
# value, the list is not closed to the hash's current owner, and no hold
# deadline has yet to pass. Returns the list length, -1 on a failed guard, or
# -2 at capacity. A queued ID with an expired receipt restores that receipt
# from the list's PTTL.
#
#   KEYS[1]  hash key
#   KEYS[2]  list key
#   KEYS[3]  optional receipt key, retained after the list is drained
#   ARGV[1]  hash field
#   ARGV[2]  expected current value
#   ARGV[3]  list value
#   ARGV[4]  max list length
#   ARGV[5]  list TTL seconds
#   ARGV[6]  message ID used to recover an expired receipt
#   ARGV[7]  optional closed-by field (see _POP_OR_CLOSE_LUA), "" for none
#   ARGV[8]  owner field the closed-by field must match to refuse
#   ARGV[9]  hash field holding a hold deadline (unix seconds), "" for none
#   ARGV[10] the caller's current unix time; the push is refused before the deadline
_GATED_CAPPED_RPUSH_LUA = """
if #KEYS == 3 and redis.call('EXISTS', KEYS[3]) == 1 then
    return redis.call('LLEN', KEYS[2])
end
if #KEYS == 3 then
    for _, entry in ipairs(redis.call('LRANGE', KEYS[2], 0, -1)) do
        local ok, decoded = pcall(cjson.decode, entry)
        if ok and type(decoded) == 'table' and decoded.id == ARGV[6] then
            local remaining = redis.call('PTTL', KEYS[2])
            if remaining > 0 then
                redis.call('SET', KEYS[3], '1', 'PX', remaining)
            end
            return redis.call('LLEN', KEYS[2])
        end
    end
end
local current = redis.call('HGET', KEYS[1], ARGV[1])
if current ~= ARGV[2] then
    return -1
end
if ARGV[7] and ARGV[7] ~= '' then
    local closed_by = redis.call('HGET', KEYS[1], ARGV[7])
    if closed_by and closed_by ~= ''
        and closed_by == redis.call('HGET', KEYS[1], ARGV[8]) then
        return -1
    end
end
if ARGV[9] and ARGV[9] ~= '' then
    local until_ts = tonumber(redis.call('HGET', KEYS[1], ARGV[9]))
    if until_ts and until_ts > tonumber(ARGV[10]) then
        return -1
    end
end
if redis.call('LLEN', KEYS[2]) >= tonumber(ARGV[4]) then
    return -2
end
redis.call('RPUSH', KEYS[2], ARGV[3])
redis.call('EXPIRE', KEYS[2], tonumber(ARGV[5]))
if #KEYS == 3 then
    redis.call('SET', KEYS[3], '1', 'EX', tonumber(ARGV[5]))
end
return redis.call('LLEN', KEYS[2])
"""

# Pop up to ARGV[1] items off a list; when there are none, the hash's gate
# field still holds the expected value and the hash still names the caller as
# its owner, close the list to that owner instead, by writing the owner into
# the closed-by field. The gated push above then refuses that owner. A new
# owner value reopens it, and a caller that is no longer the owner changes
# nothing. Returns the popped items, empty when it closed or found nothing.
#
#   KEYS[1]  hash key
#   KEYS[2]  list key
#   ARGV[1]  max items to pop
#   ARGV[2]  hash gate field
#   ARGV[3]  expected gate value
#   ARGV[4]  closed-by field
#   ARGV[5]  owner field
#   ARGV[6]  the caller's owner value
_POP_OR_CLOSE_LUA = """
local items = redis.call('LPOP', KEYS[2], tonumber(ARGV[1]))
if items then
    return items
end
if ARGV[6] ~= ''
    and redis.call('HGET', KEYS[1], ARGV[2]) == ARGV[3]
    and redis.call('HGET', KEYS[1], ARGV[5]) == ARGV[6] then
    redis.call('HSET', KEYS[1], ARGV[4], ARGV[6])
end
return {}
"""

_BOUNDED_RPUSH_LUA = """
if redis.call('LLEN', KEYS[1]) >= tonumber(ARGV[2]) then
    return -2
end
local length = redis.call('RPUSH', KEYS[1], ARGV[1])
redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
return length
"""


class RedisListCapacityExceeded(Exception):
    """The list is at capacity; the new item was not admitted."""


# Exactly-once batch-dispatch claim. Used by the BatchExecutor's walk
# to transition a finished provider batch from ``pending → dispatched``
# in one indivisible step. Without this, the dispatch path is racy:
#
#   await _dispatch(entry, rows)       # side effects fire here
#   await remove_pending(batch_id)     # ← any crash / slow write here
#                                      #    leaves the batch in pending,
#                                      #    next walk re-dispatches.
#
# The atomic claim SETs a per-batch tombstone STRING key BEFORE the
# walker calls _dispatch, so a re-entry will be refused even when the
# pending hash hasn't been HDEL'd yet. One tombstone key per batch_id
# (``SET ... NX EX ttl``) means each tombstone self-expires its own
# TTL after its own dispatch. The previous design — one shared SET
# whose TTL was re-applied on every claim — never aged members out:
# as long as one batch dispatched within the window, the whole set
# lived forever and grew unbounded.
#
# Cluster safety: this script touches two keys (pending hash +
# tombstone), so both MUST share a Redis Cluster hash tag (e.g. both
# prefixed with ``{llm:batch}:``) to land on the same slot — required
# for multi-key Lua under cluster mode. The pending hash is a
# single-slot structure anyway, so colocating the small, self-expiring
# tombstones on its slot costs nothing and buys full claim+HDEL
# atomicity (no claimed-but-still-pending window for walkers to skip).
#
# Returns 1 when this caller won the claim (proceed with dispatch),
# 0 when another walker already dispatched (skip silently).
#
#   KEYS[1]  pending hash key
#   KEYS[2]  per-batch tombstone key
#   ARGV[1]  batch_id (field on the pending hash)
#   ARGV[2]  TTL seconds applied to the tombstone key
_CLAIM_BATCH_DISPATCH_LUA = """
if redis.call('SET', KEYS[2], '1', 'NX', 'EX', ARGV[2]) then
    redis.call('HDEL', KEYS[1], ARGV[1])
    return 1
end
return 0
"""


# Atomically: sweep stale slots, refresh an existing slot's claim or add
# a new slot iff the pool is under capacity, then set the pool key's TTL.
# Returns 1 when a NEW slot was admitted, 2 when an EXISTING slot's claim
# was refreshed (no change to slot count), 0 when reservation was refused
# (pool full and slot wasn't already held).
#
# The new-vs-refreshed distinction lets callers tell apart a "fresh
# admission" (caller now owns the slot's release) from a "re-entrant
# touch" (someone else owns the release, caller is just bumping the
# heartbeat). Without it, a refresh path would `release_turn_slot` on
# context-manager exit and prematurely free a slot held by another
# concurrent caller for the same session_id.
#
# Used for distributed per-actor concurrency caps. A "pool" is a Redis
# sorted set whose members are active slot ids and whose scores are the
# slot's reservation timestamp. Stale slots (owner crashed without
# release) are reclaimed by the sweep so a one-time leak cannot
# permanently consume capacity.
#
#   KEYS[1]  pool key (sorted set)
#   ARGV[1]  slot id (member)
#   ARGV[2]  reservation score (typically now)
#   ARGV[3]  stale-cutoff score (slots with score <= this are dropped)
#   ARGV[4]  capacity (max concurrent slots before reservation is refused)
#   ARGV[5]  TTL seconds applied to the pool key on every successful reserve
_TRY_ACQUIRE_CONCURRENCY_SLOT_LUA = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[3])
local existing = redis.call('ZSCORE', KEYS[1], ARGV[1])
if existing then
    redis.call('ZADD', KEYS[1], ARGV[2], ARGV[1])
    redis.call('EXPIRE', KEYS[1], ARGV[5])
    return 2
end
local count = redis.call('ZCARD', KEYS[1])
if count >= tonumber(ARGV[4]) then
    return 0
end
redis.call('ZADD', KEYS[1], ARGV[2], ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[5])
return 1
"""


_TRANSFER_HASH_ITEM_LUA = """
if redis.call('HGET', KEYS[1], ARGV[1]) ~= ARGV[2]
    or redis.call('EXISTS', KEYS[3]) == 1 then
    return 0
end
if redis.call('HSETNX', KEYS[2], ARGV[3], ARGV[4]) == 0 then
    return 0
end
redis.call('HDEL', KEYS[1], ARGV[1])
return 1
"""


_REGISTER_PENDING_ITEM_LUA = """
local record = redis.call('HGET', KEYS[3], KEYS[2])
if record and string.sub(record, 1, 9) ~= 'dispatch:' then
    if redis.call('EXISTS', KEYS[2]) == 0 then
        redis.call('ZADD', KEYS[1], ARGV[1], KEYS[2])
        redis.call('SET', KEYS[2], record)
    end
    redis.call('HDEL', KEYS[3], KEYS[2])
end
return 1
"""


_METER_CONTRIBUTION_LUA = """
if ARGV[1] == 'debit' then
    if redis.call('EXISTS', KEYS[3]) == 1 then return 0 end
    if redis.call('SADD', KEYS[2], ARGV[2]) == 1 then
        redis.call('INCRBYFLOAT', KEYS[1], ARGV[3])
        redis.call('EXPIRE', KEYS[1], ARGV[4])
        redis.call('EXPIRE', KEYS[2], ARGV[4])
    end
else
    -- Keep the cancellation across a counter reset and a late debit.
    redis.call('SET', KEYS[3], '1', 'EX', ARGV[4])
    if redis.call('SISMEMBER', KEYS[2], ARGV[2]) == 1 then
        if redis.call('EXISTS', KEYS[1]) == 1 then
            redis.call('INCRBYFLOAT', KEYS[1], ARGV[3])
        end
        redis.call('SREM', KEYS[2], ARGV[2])
    end
end
return 1
"""


def as_str(value: bytes | str | None) -> str | None:
    """Coerce a value read back from Redis to ``str``.

    Our clients decode responses, but redis-py types every read as
    ``bytes | str | None``; this keeps that knowledge in one place instead of
    an ``isinstance`` at every call site.
    """
    if value is None:
        return None
    return value if isinstance(value, str) else value.decode()


async def incr_with_ttl(
    redis: AsyncRedisClient,
    key: str,
    ttl_seconds: int,
    *,
    reset_ttl_on_bump: bool = False,
    amount: int = 1,
) -> int:
    """Atomically increment *key* by *amount* and set its TTL.

    Returns the new counter value.

    Args:
        redis: AsyncRedis client.
        key: Counter key.
        ttl_seconds: TTL to apply to the key.
        reset_ttl_on_bump: When ``False`` (default, fixed-window), the TTL is
            only set on the first bump in a window — subsequent bumps leave
            the existing TTL alone so the window genuinely expires
            ``ttl_seconds`` after the first push.  When ``True``
            (sliding-window), every bump refreshes the TTL.

    Atomicity: uses MULTI/EXEC so the counter can never end up without a
    TTL (the classic "process dies between INCR and EXPIRE" orphan).
    """
    pipe = redis.pipeline(transaction=True)
    pipe.incr(key, amount)
    # EXPIRE ... NX = "only set TTL if none exists" (Redis 7+).  In
    # reset_ttl_on_bump mode, unconditional EXPIRE refreshes every bump.
    if reset_ttl_on_bump:
        pipe.expire(key, ttl_seconds)
    else:
        pipe.expire(key, ttl_seconds, nx=True)
    results = await pipe.execute()
    return int(results[0])


def incr_with_ttl_sync(
    redis: RedisClient,
    key: str,
    ttl_seconds: int,
    *,
    reset_ttl_on_bump: bool = False,
) -> int:
    """Sync variant of :func:`incr_with_ttl` — same semantics."""
    pipe = redis.pipeline(transaction=True)
    pipe.incr(key)
    if reset_ttl_on_bump:
        pipe.expire(key, ttl_seconds)
    else:
        pipe.expire(key, ttl_seconds, nx=True)
    results = pipe.execute()
    return int(results[0])


async def capped_rpush(
    redis: AsyncRedisClient,
    key: str,
    value: str,
    *,
    max_len: int,
    ttl_seconds: int,
) -> int:
    """Atomically RPUSH *value*, trim to *max_len*, set TTL, and return LLEN.

    Returns the list length after the push+trim.

    Atomicity: MULTI/EXEC so a concurrent LPOP can never observe the
    list transiently over ``max_len``.

    Use this for bounded producer/consumer buffers where the newest
    entries matter most (LTRIM from the left, keeping the tail).
    """
    pipe = redis.pipeline(transaction=True)
    pipe.rpush(key, value)
    pipe.ltrim(key, -max_len, -1)
    pipe.expire(key, ttl_seconds)
    pipe.llen(key)
    results = cast("list[Any]", await pipe.execute())
    return int(results[-1])


async def bounded_rpush(
    redis: AsyncRedisClient,
    key: str,
    value: str,
    *,
    max_len: int,
    ttl_seconds: int,
) -> int:
    """Push without evicting accepted items; reject a full list atomically."""
    length = int(
        await cast(
            "Any", redis.eval(_BOUNDED_RPUSH_LUA, 1, key, value, max_len, ttl_seconds)
        )
    )
    if length == -2:
        raise RedisListCapacityExceeded("Pending buffer is at capacity")
    return length


async def capped_rpush_if_hash_field(
    redis: AsyncRedisClient,
    *,
    hash_key: str,
    hash_field: str,
    expected: str,
    list_key: str,
    value: str,
    max_len: int,
    ttl_seconds: int,
    receipt_key: str | None = None,
    message_id: str | None = None,
    closed_by_field: str | None = None,
    owner_field: str | None = None,
    hold_field: str = "",
) -> int | None:
    """Atomically RPUSH to a bounded list iff a hash field matches.

    Returns the new list length when the push happens, or ``None`` when the
    hash field does not currently match ``expected``, when
    ``closed_by_field`` holds the hash's current ``owner_field`` value (the
    owner closed the list with :func:`pop_or_close_list`), or when
    ``hold_field`` holds a deadline still to come. With a receipt
    key, retries return the current length without pushing. A matching JSON
    ``id`` in the list restores an expired receipt. Full lists raise
    ``RedisListCapacityExceeded`` without evicting an accepted item.
    All keys must share a Redis Cluster hash tag.
    """
    if (closed_by_field is None) != (owner_field is None):
        raise ValueError("closed_by_field and owner_field are checked together")
    keys = [hash_key, list_key]
    if receipt_key is not None:
        keys.append(receipt_key)
    result = await cast(
        "Any",
        redis.eval(
            _GATED_CAPPED_RPUSH_LUA,
            len(keys),
            *keys,
            hash_field,
            expected,
            value,
            str(max_len),
            str(ttl_seconds),
            message_id or "",
            closed_by_field or "",
            owner_field or "",
            hold_field,
            repr(time.time()),
        ),
    )
    length = int(result)
    if length == -2:
        raise RedisListCapacityExceeded("Pending buffer is at capacity")
    return None if length < 0 else length


async def pop_or_close_list(
    redis: AsyncRedisClient,
    *,
    hash_key: str,
    list_key: str,
    max_items: int,
    gate_field: str,
    expected: str,
    closed_by_field: str,
    owner_field: str,
    owner: str,
) -> list[Any]:
    """Atomically pop up to ``max_items`` off a list, or close it when empty.

    With nothing to pop, ``gate_field`` still equal to ``expected`` and
    ``owner_field`` still equal to ``owner``, ``owner`` is written into
    ``closed_by_field``, and :func:`capped_rpush_if_hash_field` given the
    same two fields refuses every push until the owner changes. A caller the
    hash no longer names as its owner closes nothing. One script, so no push
    can land between finding the list empty and closing it. Both keys must
    share a Redis Cluster hash tag.
    """
    result = await cast(
        "Any",
        redis.eval(
            _POP_OR_CLOSE_LUA,
            2,
            hash_key,
            list_key,
            str(max_items),
            gate_field,
            expected,
            closed_by_field,
            owner_field,
            owner,
        ),
    )
    return list(result or [])


async def take_list_and_hold(
    redis: AsyncRedisClient,
    *,
    hash_key: str,
    list_key: str,
    guard_field: str,
    expected: str,
    hold_field: str,
    hold_until: float,
) -> list[Any]:
    """Atomically empty a list and return it, setting ``hold_field`` to
    ``hold_until`` when ``guard_field`` matches ``expected``.

    Both keys must share a Redis Cluster slot. The script reads before it
    writes, so a failure leaves both as they were.
    """
    items = await cast(
        "Any",
        redis.eval(
            _TAKE_LIST_AND_HOLD_LUA,
            2,
            hash_key,
            list_key,
            guard_field,
            expected,
            hold_field,
            repr(hold_until),
        ),
    )
    return list(items)


async def claim_batch_dispatch_atomic(
    redis: AsyncRedisClient,
    *,
    pending_key: str,
    dispatched_key_prefix: str,
    batch_id: str,
    ttl_seconds: int,
) -> bool:
    """Atomically claim the right to dispatch results for ``batch_id``.

    Used by the BatchExecutor walk loop. The race we're closing:

        await _dispatch(entry, rows)        # side effects fire here
        await remove_pending(batch_id)      # gap → re-dispatch on
                                            #     crash / contention

    The tombstone is one STRING key per batch —
    ``f"{dispatched_key_prefix}:{batch_id}"`` — set with ``NX EX`` so
    each tombstone expires individually ``ttl_seconds`` after its own
    dispatch (a shared set with one refreshed TTL would never age
    members out and grow unbounded). The Lua script SETs the tombstone
    and, only when it won, HDELs the pending entry, all in one
    indivisible step. Returns ``True`` when this caller won the claim
    (proceed with dispatch), ``False`` when another walker already
    dispatched (skip silently).

    ``pending_key`` and ``dispatched_key_prefix`` MUST share a Redis
    Cluster hash tag (e.g. both prefixed with ``"{llm:batch}:"``) so
    the pending hash and every tombstone land on the same slot —
    required for multi-key Lua under cluster mode. Same-slot keys keep
    the claim + HDEL fully atomic, so a crash can never leave a
    claimed-but-still-pending entry.

    ``ttl_seconds`` should comfortably exceed the longest possible
    in-flight batch lifetime so stale tombstones cannot let a very
    late re-poll cause a re-dispatch. 7 days is fine today (Anthropic
    batch SLA is 24h, max batch lifetime cap is 24h); raise it if the
    provider window widens.
    """
    result = await cast(
        "Any",
        redis.eval(
            _CLAIM_BATCH_DISPATCH_LUA,
            2,
            pending_key,
            f"{dispatched_key_prefix}:{batch_id}",
            batch_id,
            str(ttl_seconds),
        ),
    )
    return bool(int(result))


class SlotAdmission(IntEnum):
    """Result of :func:`try_acquire_concurrency_slot`.

    Distinguishes a fresh admission from a re-entrant refresh so callers
    that automatically release on exit (e.g. context managers) only do
    so for slots they actually admitted, not slots they just touched.
    """

    REJECTED = 0  # pool was full and slot wasn't already held
    ADMITTED = 1  # slot newly added to the pool
    REFRESHED = 2  # slot was already in the pool; score bumped only


async def try_acquire_concurrency_slot(
    redis: AsyncRedisClient,
    *,
    pool_key: str,
    slot_id: str,
    score: float,
    capacity: int,
    stale_before_score: float,
    ttl_seconds: int,
) -> SlotAdmission:
    """Atomically reserve one of *capacity* slots in a Redis-backed pool.

    Use this whenever you need a distributed concurrency cap — "this
    actor may have at most N of X in flight at the same time". The pool
    is a sorted set whose members are active slot ids and whose scores
    are reservation timestamps; on every call we:

    1. Sweep slots with ``score <= stale_before_score`` — slots whose
       holder crashed without releasing don't permanently consume capacity.
    2. If ``slot_id`` is already in the pool, refresh its score
       (re-reservation is idempotent — same holder, same logical slot)
       and return :attr:`SlotAdmission.REFRESHED`.
    3. Otherwise, reserve only if the post-sweep slot count is below
       ``capacity`` and return :attr:`SlotAdmission.ADMITTED`.
    4. On a successful reserve, set ``ttl_seconds`` on the pool key as a
       belt-and-braces TTL for the case where the sweep ever stops.

    Returns the :class:`SlotAdmission` outcome — ``ADMITTED`` (newly
    added), ``REFRESHED`` (already held, score bumped), or ``REJECTED``
    (pool full).

    Why a Lua script: the reservation is conditional on the post-sweep
    count, and ``MULTI/EXEC`` cannot branch on intermediate replies.
    Without atomicity, two concurrent callers both read ``count =
    capacity - 1`` and both add, ending up over capacity.

    Redis Cluster: only ``KEYS[1]`` is touched, so callers are free to
    hash-tag *pool_key* (e.g. ``foo:{user_id}``) to colocate the pool
    on one shard without CROSSSLOT issues.
    """
    result = await cast(
        "Any",
        redis.eval(
            _TRY_ACQUIRE_CONCURRENCY_SLOT_LUA,
            1,
            pool_key,
            slot_id,
            str(score),
            str(stale_before_score),
            str(capacity),
            str(ttl_seconds),
        ),
    )
    return SlotAdmission(int(result))


async def hash_compare_and_set(
    redis: AsyncRedisClient,
    key: str,
    field: str,
    *,
    expected: str,
    new: str,
    guard: tuple[str, str] | None = None,
    updates: dict[str, str] | None = None,
    record: tuple[str, str, int] | None = None,
) -> bool:
    """Atomically set ``HSET key field new`` iff current value == *expected*
    (and, with ``guard=(field, value)``, that field is unset, empty or value).

    ``updates`` writes companion fields in the same atomic transition.
    ``record=(key, value, ttl_seconds)`` writes an expiring string alongside it.
    Its key must differ from the hash key and share its Redis Cluster slot.
    Returns ``True`` if the swap happened, ``False`` otherwise.

    Use this for idempotent state transitions (e.g. mark a task as
    ``completed`` only when it is still ``running``, so a late retry
    cannot clobber an earlier terminal state).  Genuinely needs Lua
    because the write is conditional on the read result — MULTI/EXEC
    cannot branch on intermediate replies.
    """
    if updates and field in updates:
        raise ValueError("Companion updates cannot replace the compared field")
    if record and (record[0] == key or record[2] <= 0):
        raise ValueError("Companion record requires a separate key and positive TTL")
    if record and key_slot(key.encode()) != key_slot(record[0].encode()):
        raise ValueError("Companion record must share the hash's Redis Cluster slot")
    companions = [item for pair in (updates or {}).items() for item in pair]
    keys = [key, record[0]] if record else [key]
    result = await cast(
        "Any",
        redis.eval(
            _HASH_CAS_LUA,
            len(keys),
            *keys,
            field,
            expected,
            new,
            *(guard or ("", "")),
            record[1] if record else "",
            str(record[2]) if record else "",
            *companions,
        ),
    )
    return int(result) == 1


async def hash_field_compare_and_delete(
    redis: AsyncRedisClient, key: str, field: str, *, expected: str
) -> bool:
    """Remove only the matching field in a shared hash."""
    result = await cast(
        "Any", redis.eval(_HASH_FIELD_COMPARE_DELETE_LUA, 1, key, field, expected)
    )
    return int(result) == 1


async def hash_compare_and_delete(
    redis: AsyncRedisClient, key: str, field: str, *, expected: str
) -> bool:
    """Delete a hash atomically only while the named field still identifies its owner."""
    result = await cast(
        "Any", redis.eval(_HASH_COMPARE_DELETE_LUA, 1, key, field, expected)
    )
    return int(result) == 1


async def pop_matching_list_prefix(
    redis: AsyncRedisClient, key: str, expected: list[str]
) -> list[str | bytes]:
    """Pop a previously inspected prefix only if it still matches atomically."""
    if not expected:
        return []
    result = await cast("Any", redis.eval(_POP_MATCHING_PREFIX_LUA, 1, key, *expected))
    return list(result or [])


async def string_compare_and_set(
    redis: AsyncRedisClient,
    key: str,
    *,
    expected: str,
    new: str | None,
    ttl_seconds: int = 0,
    or_missing: bool = False,
    expires_at_ms: int | None = None,
) -> bool:
    """Atomically replace *key* with *new* (``None`` deletes it) iff it still
    holds *expected*, or is missing and *or_missing* is set.

    Returns ``True`` if the swap happened.  Use it when a value names its
    owner, so a holder whose key expired and was taken over cannot overwrite
    or delete its successor's value. An absolute ``expires_at_ms`` overrides
    ``ttl_seconds`` without extending the deadline by the request latency.
    """
    result = await cast(
        "Any",
        redis.eval(
            _STRING_CAS_LUA,
            1,
            key,
            expected,
            new or "",
            expires_at_ms if expires_at_ms is not None else ttl_seconds,
            "1" if or_missing else "0",
            "PXAT" if expires_at_ms is not None else "EX",
        ),
    )
    return int(result) == 1


async def transfer_hash_item(
    redis: AsyncRedisClient,
    *,
    source: tuple[str, str, str],
    target: tuple[str, str, str],
    unless_exists: str,
) -> bool:
    """Atomically move ownership between hashes unless a final record exists.

    Source and target each carry a hash key, field and value. Match the source
    and require the destination field to be vacant before changing either.
    """
    keys = (source[0], target[0], unless_exists)
    if len({key_slot(k.encode()) for k in keys}) != 1:
        raise ValueError("Transfer keys must share a Redis slot")
    return bool(
        await cast(
            Any, redis.eval(_TRANSFER_HASH_ITEM_LUA, 3, *keys, *source[1:], *target[1:])
        )
    )


async def register_pending_item(
    redis: AsyncRedisClient,
    index: str,
    key: str,
    staging: str,
    *,
    due: float,
) -> None:
    """Move an encrypted acceptance into the scheduler without expiring outstanding work."""
    if len({key_slot(k.encode()) for k in (key, index, staging)}) != 1:
        raise ValueError("Pending keys must share a Redis slot")
    try:
        await cast(
            Any,
            redis.eval(_REGISTER_PENDING_ITEM_LUA, 3, index, key, staging, str(due)),
        )
    except (RedisTimeoutError, RedisConnectionError):
        if not await redis.exists(key):
            raise


def contribution_key(key: str) -> str:
    return f"{{{key}}}:contributions"


async def meter_contribution(
    redis: AsyncRedisClient, key: str, amount: int, *, operation_id: str, ttl: int
) -> None:
    """Refund a debit at most once and only while its original contribution exists."""
    contributions = contribution_key(key)
    if ttl <= 0 or key_slot(key.encode()) != key_slot(contributions.encode()):
        raise ValueError("Invalid counter TTL or Redis slot")
    await cast(
        Any,
        redis.eval(
            _METER_CONTRIBUTION_LUA,
            3,
            key,
            contributions,
            f"{contributions}:returned:{operation_id}",
            "debit" if amount > 0 else "refund",
            operation_id,
            str(amount),
            str(ttl),
        ),
    )
