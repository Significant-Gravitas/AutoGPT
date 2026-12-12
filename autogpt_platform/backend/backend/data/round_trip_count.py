"""Count the database round trips code makes, for tests that pin how many a
request may take (the ``round_trips`` fixture in ``backend/conftest.py``).

Every Prisma query, raw statement, and transaction start, commit and rollback
is one HTTP call from the client to its query engine, and each costs the REST
process about a millisecond of CPU. A count doesn't flake on a slow runner the
way a time does, so the request-path budgets are counts.

Only calls made in the context that opened `count_round_trips` are counted:
that context's tasks, and the tasks they start.
"""

import json
import re
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from pydantic import BaseModel

ADVISORY_LOCK = "advisory lock"
TRANSACTION_START = "transaction start"
TRANSACTION_COMMIT = "transaction commit"
TRANSACTION_ROLLBACK = "transaction rollback"
UNPARSED = "unparsed"

_OPERATION = re.compile(r"result:\s*(\w+)")
_RAW_SQL = re.compile(r'query:\s*"(.*?)"\s*parameters:', re.DOTALL)
_RAW_PARAMETERS = re.compile(r'parameters:\s*"(.*?)"\s*\)', re.DOTALL)

EngineRequest = Callable[..., Awaitable[Any]]


class RoundTrips(BaseModel):
    """The engine calls counted, in order, each named for what it was."""

    calls: list[str] = []

    @property
    def total(self) -> int:
        return len(self.calls)

    @property
    def transactions(self) -> int:
        return self.calls.count(TRANSACTION_START)

    @property
    def lock_statements(self) -> int:
        return sum(call.startswith(ADVISORY_LOCK) for call in self.calls)

    @property
    def most_open_transactions(self) -> int:
        """The most transactions open at once: how many connections the code
        held at its peak, apart from the one each query outside them takes."""
        open_now = most = 0
        for call in self.calls:
            if call == TRANSACTION_START:
                open_now += 1
                most = max(most, open_now)
            elif call in (TRANSACTION_COMMIT, TRANSACTION_ROLLBACK):
                open_now -= 1
        return most

    def lock_statements_on(self, family: str) -> int:
        """The advisory-lock statements that take a lock of *family*:
        ``tenancy`` for the live-tenancy locks, ``agent-graph`` for a
        workflow's."""
        return sum(
            call.startswith(ADVISORY_LOCK)
            and any(
                taken == family or taken.startswith(f"{family}:")
                for taken in call.removeprefix(ADVISORY_LOCK).split()
            )
            for call in self.calls
        )

    def __str__(self) -> str:
        return "\n".join(f"{n:>3}. {call}" for n, call in enumerate(self.calls, 1))


_counting: ContextVar[RoundTrips | None] = ContextVar(
    "counting_round_trips", default=None
)


@contextmanager
def count_round_trips() -> Iterator[RoundTrips]:
    """Count the engine calls made in this context until the block ends.
    Needs `counting_engine_request` installed on the engine."""
    counted = RoundTrips()
    token = _counting.set(counted)
    try:
        yield counted
    finally:
        _counting.reset(token)


def counting_engine_request(request: EngineRequest) -> EngineRequest:
    """``AsyncHTTPEngine.request``, recording each call it makes while a
    `count_round_trips` block is open."""

    async def counted_request(self, method: str, path: str, **kwargs: Any) -> Any:
        counted = _counting.get()
        if counted is not None:
            counted.calls.append(describe_engine_call(path, kwargs.get("content")))
        return await request(self, method, path, **kwargs)

    return counted_request


def describe_engine_call(path: str, content: object) -> str:
    """What one engine call was: a transaction step, an advisory-lock
    statement with the family of each lock it takes (``advisory lock
    tenancy:org-user tenancy:org``), another raw statement or the Prisma
    operation it ran (``findUniqueOrgMember``)."""
    if path == "/transaction/start":
        return TRANSACTION_START
    if path.startswith("/transaction/"):
        return f"transaction {path.rsplit('/', 1)[-1]}"
    try:
        body = json.loads(content) if isinstance(content, (str, bytes)) else {}
    except ValueError:
        body = {}
    if "batch" in body:
        return "batch"
    query = str(body.get("query", ""))
    operation = _OPERATION.search(query)
    name = operation.group(1) if operation else "unknown"
    if name not in ("executeRaw", "queryRaw"):
        return name
    sql = _RAW_SQL.search(query)
    # The statement as the client escaped it: quotes and line breaks.
    statement = sql.group(1).replace('\\"', '"').replace("\\n", " ") if sql else ""
    if "pg_advisory" in statement:
        return " ".join([ADVISORY_LOCK, *_lock_families(query)])
    return f"{name} {' '.join(statement.split())[:60]}"


def _lock_families(query: str) -> list[str]:
    """The family of each lock key a statement passes: its first part, and
    its second for a live-tenancy lock (``tenancy:org``). ``unparsed`` when
    the keys can't be read, so a count by family can't pass by reading none."""
    found = _RAW_PARAMETERS.search(query)
    try:
        keys = json.loads(found.group(1).replace('\\"', '"')) if found else None
    except ValueError:
        keys = None
    if not keys:
        return [UNPARSED]
    parts = [str(key).split(":") for key in keys]
    return [":".join(p[:2]) if p[0] == "tenancy" else p[0] for p in parts]
