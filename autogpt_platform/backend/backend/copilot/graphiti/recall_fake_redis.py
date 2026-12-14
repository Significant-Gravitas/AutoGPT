"""The recall tests' in-memory Redis. Not collected by pytest."""

from collections.abc import Iterable
from datetime import datetime

from backend.copilot.dream.locks import EXTEND_SCRIPT, UNLOCK_SCRIPT
from backend.copilot.graphiti import forget_marker


class FakeRedis:
    """Honours SET NX like Redis, for the memory-hit counter
    (``record_memory_hit``) and the graph write lock (``scope_lock.py``),
    and runs the lock's compare-and-delete and compare-and-extend scripts.
    Values are stored as strings, as the ``decode_responses`` client returns
    them; TTLs are recorded, not enforced."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        # The graphs noted as holding a pending dream record
        # (``provenance_pending.py``), by set.
        self.sets: dict[str, set[str]] = {}

    async def sadd(self, name: str, *values: object) -> int:
        bucket = self.sets.setdefault(name, set())
        added = {str(value) for value in values} - bucket
        bucket |= added
        return len(added)

    async def srem(self, name: str, *values: object) -> int:
        bucket = self.sets.get(name, set())
        removed = {str(value) for value in values} & bucket
        bucket -= removed
        return len(removed)

    async def srandmember(self, name: str, number: int) -> list[str]:
        return sorted(self.sets.get(name, set()))[:number]

    async def smembers(self, name: str) -> set[str]:
        return set(self.sets.get(name, set()))

    async def get(self, key: str) -> str | None:
        return self.values.get(key)

    async def set(
        self,
        key: str,
        value: object,
        *,
        nx: bool = False,
        ex: int | None = None,
        px: int | None = None,
    ) -> bool | None:
        if nx and key in self.values:
            return None
        self.values[key] = str(value)
        self.ttls[key] = ex if ex is not None else (px or 0) // 1000
        return True

    async def incr(self, key: str) -> int:
        self.values[key] = str(int(self.values.get(key, "0")) + 1)
        return int(self.values[key])

    async def expire(self, key: str, ttl_seconds: int) -> bool:
        self.ttls[key] = int(ttl_seconds)
        return key in self.values

    async def eval(self, script: str, numkeys: int, key: str, *args: object) -> int:
        token, *rest = (str(arg) for arg in args)
        if self.values.get(key) != token:
            return 0
        if script == UNLOCK_SCRIPT:
            del self.values[key]
            return 1
        if script == EXTEND_SCRIPT:
            self.ttls[key] = int(rest[0])
            return 1
        raise NotImplementedError("FakeRedis runs only the lock scripts")


def with_forget_record(
    redis: FakeRedis,
    user_id: str,
    *,
    began: datetime,
    ended: Iterable[datetime] = (),
    running: Iterable[datetime] = (),
) -> FakeRedis:
    """*redis* holding *user_id*'s forget record (``forget_marker.py``), begun
    at *began*, with forgets that ended and ones still running at those
    times."""
    members = {f"{forget_marker._SINCE}|{began.isoformat()}"}
    members |= {f"{forget_marker._ENDED}|{when.isoformat()}" for when in ended}
    members |= {f"{forget_marker._RUNNING}|{when.isoformat()}|test" for when in running}
    redis.sets[forget_marker._key(user_id)] = members
    return redis
