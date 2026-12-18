"""The database errors a retry can cure, told apart where the query engine
answers, so every query raises them, in a transaction or not.

Prisma raises the same ``DataError`` for a query the database rejected and for
one that failed because the connection was lost, refused or timed out, and the
database manager answers a ``DataError`` with a 400, which its RPC clients
never retry. ``RetryablePrisma`` raises ``DatabaseConnectionError``, still a
``DataError``, for the second kind; the database manager answers it with a 503,
which they retry. Nothing else is needed to recover: the query engine drops a
dead pooled connection when a query on it fails with P1017, and the next retry
opens a new one. A backend terminated mid-query takes two retries, because its
connection's next query gets that P1017.

A query that waited out the connection pool's timeout (P2024) raises
``DatabasePoolBusyError``, a ``DatabaseConnectionError`` too: nothing ran, and the
database manager, whose wait for a connection is short
(`backend.data.db.bound_pool_wait`), answers it as busy, which its clients ask
again on. Only inside a call the database manager answers tracking its writes
(`tracking_writes`), and only while nothing it wrote has landed: asked again
then, the call would write it twice. Anywhere else, a pool timeout raises
Prisma's own ``DataError``, which the database manager answers 400 and its
clients don't send again.

A statement timeout (SQLSTATE 57014) and an operation timeout (P1008) are left
as they were, on purpose: they mostly mean the database is overloaded, and the
database manager's client, asking again for up to five minutes, would keep
re-running the statement on it.
"""

import json
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import httpx
from prisma import Prisma
from prisma.engine import AsyncAbstractEngine, AsyncQueryEngine
from prisma.errors import DataError
from prisma.http_abstract import AbstractResponse
from prisma.utils import is_dict
from prometheus_client import Counter

# The server can't be reached (P1001), was reached but timed out (P1002), the
# server closed the connection (P1017).
CONNECTION_ERROR_CODES = frozenset({"P1001", "P1002", "P1017"})
# Postgres terminated the backend running the query (SQLSTATE 57P01), as
# pg_terminate_backend, a failover or a shutdown does. Only the SQLSTATE tells
# it: the message is in the server's language (lc_messages), and an error's
# message can quote the query's own values.
BACKEND_TERMINATED = "57P01"
# The query waited out the connection pool's timeout for a connection.
POOL_TIMEOUT = "P2024"

POOL_TIMEOUTS = Counter(
    "autogpt_db_pool_timeouts_total",
    "Queries that waited out the database connection pool's timeout (P2024)",
)
# Every query Prisma sends its engine as a mutation, so one that can write. A
# raw query is one, a SELECT or not: nothing tells a raw read from a raw write.
_WRITE_METHODS = frozenset(
    {
        "create",
        "create_many",
        "update",
        "update_many",
        "upsert",
        "delete",
        "delete_many",
        "execute_raw",
        "query_raw",
        "query_first",
    }
)
# A raw query reports a Postgres error as P2010, with the SQLSTATE in its meta.
# Any other query reports it as an error with no code, whose message embeds the
# error as Rust prints it. Every string in it is quoted, with its own quotes
# escaped (\"), so a value the error quotes can't fake the code field:
#   ...kind: QueryError(PostgresError { code: "57P01", message: "...", ... })...
_POSTGRES_ERROR = re.compile(r'\bPostgresError \{ code: "(?P<sqlstate>[0-9A-Z]{5})"')


class DatabaseConnectionError(DataError):
    """The connection to the database was lost, refused or timed out, rather
    than the database rejecting the query, so the same query can succeed when
    it is retried."""


class DatabasePoolBusyError(DatabaseConnectionError):
    """Every connection in the pool stayed taken for the pool's timeout: the
    query never ran, so it can run when it is asked again."""


class _Wrote:
    """Whether a write has been made, by a call (`tracking_writes`) or in one
    of its transactions (`transaction_writes`)."""

    def __init__(self) -> None:
        self.wrote = False


# Whether a write of the call being answered has landed (`tracking_writes`):
# outside a transaction, or in one that committed. None outside such a call.
_landed_in_the_call: ContextVar[_Wrote | None] = ContextVar(
    "db_landed_in_the_call", default=None
)
# Whether the transaction open here has written (`transaction_writes`).
_written_in_the_transaction: ContextVar[_Wrote | None] = ContextVar(
    "db_written_in_the_transaction", default=None
)


@contextmanager
def tracking_writes() -> Iterator[None]:
    """Track the writes of the one call answered inside: a pool timeout in it
    is answered busy, and asked again, only while none of them has landed.
    The database manager answers each call inside one
    (`backend.data.db_manager.DatabaseManager.answering_a_call`)."""
    token = _landed_in_the_call.set(_Wrote())
    try:
        yield
    finally:
        _landed_in_the_call.reset(token)


@contextmanager
def transaction_writes() -> Iterator[Callable[[], None]]:
    """Note the writes made in one transaction, which land when it commits:
    the call this yields says it committed (`backend.data.db.transaction`)."""
    written = _Wrote()
    token = _written_in_the_transaction.set(written)

    def committed() -> None:
        if written.wrote:
            _landed()

    try:
        yield committed
    finally:
        _written_in_the_transaction.reset(token)


def _landed() -> None:
    landed = _landed_in_the_call.get()
    if landed is not None:
        landed.wrote = True


def _wrote(in_a_transaction: bool) -> None:
    """A query that can write ran: it has landed, unless it ran in a
    transaction, whose writes land when it commits. One in a transaction
    opened some other way than `transaction_writes` counts as landed."""
    written = _written_in_the_transaction.get()
    if in_a_transaction and written is not None:
        written.wrote = True
    else:
        _landed()


def _asked_again_on_a_busy_pool() -> bool:
    """Whether a busy pool can be answered "ask again": inside a call that
    tracks its writes, while none of them has landed."""
    landed = _landed_in_the_call.get()
    return landed is not None and not landed.wrote


class RetryablePrisma(Prisma):
    """A Prisma client whose queries raise ``DatabaseConnectionError`` for the
    errors a retry can cure, and that notes each write of the call being
    answered (`tracking_writes`)."""

    def _create_engine(self, dml_path: Path | None = None) -> AsyncAbstractEngine:
        return _QueryEngine(
            dml_path=dml_path or self._packaged_schema_path,
            log_queries=self._log_queries,
            http_config=self._http_config,
        )

    async def _execute(self, **query: Any) -> Any:
        """Every query a model or a raw call sends goes through here, which is
        where it is told by its method (`_WRITE_METHODS`) whether it can
        write. Prisma keeps it private: `db_errors_test` pins its form."""
        answer = await super()._execute(**query)
        if query["method"] in _WRITE_METHODS:
            _wrote(self.is_transaction())
        return answer


class _QueryEngine(AsyncQueryEngine):
    def _process_response_data(
        self, *, data: object, response: AbstractResponse[httpx.Response]
    ) -> Any:
        # The engine can send its answer as a JSON string, which the base
        # method decodes before reading it; decoded here first, such an answer
        # gets the same treatment.
        if isinstance(data, str):
            data = json.loads(data)
        errors: Any = data.get("errors") if is_dict(data) else None
        for error in errors or ():
            user_facing = error.get("user_facing_error") or {}
            # The engine sends a null meta for an error with no fields, P1017's
            # among them, and prisma 0.15.0 then fails on meta.get() with an
            # AttributeError instead of raising the error's own class.
            if user_facing.get("meta", {}) is None:
                user_facing["meta"] = {}
            if user_facing.get("error_code") == POOL_TIMEOUT:
                POOL_TIMEOUTS.inc()
                if _asked_again_on_a_busy_pool():
                    raise DatabasePoolBusyError(error)
                # Raised below as Prisma raises it.
                continue
            if _cured_by_a_retry(user_facing):
                raise DatabaseConnectionError(error)
        return super()._process_response_data(data=data, response=response)


def _cured_by_a_retry(user_facing: dict[str, Any]) -> bool:
    return (
        user_facing.get("error_code") in CONNECTION_ERROR_CODES
        or _sqlstate(user_facing) == BACKEND_TERMINATED
    )


def _sqlstate(user_facing: dict[str, Any]) -> str | None:
    """The SQLSTATE of the Postgres error that failed the query, if the engine
    reports one."""
    code = user_facing.get("error_code")
    if code == "P2010":
        return user_facing.get("meta", {}).get("code")
    if code is None:
        found = _POSTGRES_ERROR.search(user_facing.get("message") or "")
        return found["sqlstate"] if found else None
    return None
