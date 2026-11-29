import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import TypeVar, overload
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from uuid import uuid4

from dotenv import load_dotenv
from prisma import Prisma
from pydantic import BaseModel, Field, field_validator

from backend.util.retry import conn_retry

load_dotenv()

PRISMA_SCHEMA = os.getenv("PRISMA_SCHEMA", "schema.prisma")
os.environ["PRISMA_SCHEMA_PATH"] = PRISMA_SCHEMA

_DEFAULTED_QUERY_PARAMS = {
    "channel_binding",
    "connection_limit",
    "connect_timeout",
    "host",
    "max_connection_lifetime",
    "max_idle_connection_lifetime",
    "pgbouncer",
    "pool_timeout",
    "schema",
    "socket_timeout",
    "sslaccept",
    "sslcert",
    "sslidentity",
    "sslmode",
    "statement_cache_size",
}


def add_param(url: str, key: str, value: str) -> str:
    try:
        p = urlparse(url)
    except ValueError:
        raise ValueError(
            "Invalid database URL; verify the host and "
            "percent-encode special characters in the password."
        ) from None
    qs = [
        (name, item)
        for name, item in parse_qsl(p.query, keep_blank_values=True)
        if name != key and (item or name not in _DEFAULTED_QUERY_PARAMS)
    ]
    qs.append((key, value))
    return urlunparse(p._replace(query=urlencode(qs)))


DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://localhost:5432")

# Session pooling reserves a server connection per pooled client connection.
# Size DB_CONNECTION_LIMIT accordingly; DB_STATEMENT_CACHE_SIZE=0 disables
# Prisma's prepared-statement cache.
TRANSACTION_POOLER_PORT = 6543
SESSION_POOLER_PORT = 5432


def session_pooler_url(url: str) -> str:
    """Change port 6543 to 5432 and remove pgbouncer on every port."""
    p = urlparse(url)
    qs = [
        (key, value)
        for key, value in parse_qsl(p.query, keep_blank_values=True)
        if key != "pgbouncer"
    ]
    netloc = p.netloc
    if p.port == TRANSACTION_POOLER_PORT:
        netloc = f"{netloc.rsplit(':', 1)[0]}:{SESSION_POOLER_PORT}"
    return urlunparse(p._replace(netloc=netloc, query=urlencode(qs)))


DB_POOL_MODE = os.getenv("DB_POOL_MODE", "")
SESSION_POOLER_PORT_REWRITTEN = False
if DB_POOL_MODE == "session":
    try:
        SESSION_POOLER_PORT_REWRITTEN = (
            urlparse(DATABASE_URL).port == TRANSACTION_POOLER_PORT
        )
        DATABASE_URL = session_pooler_url(DATABASE_URL)
    except ValueError:
        raise ValueError(
            "Invalid database URL for DB_POOL_MODE=session; verify the port and "
            "percent-encode special characters in the password."
        ) from None

CONN_LIMIT = os.getenv("DB_CONNECTION_LIMIT")
if CONN_LIMIT:
    DATABASE_URL = add_param(DATABASE_URL, "connection_limit", CONN_LIMIT)

CONN_TIMEOUT = os.getenv("DB_CONNECT_TIMEOUT")
if CONN_TIMEOUT:
    DATABASE_URL = add_param(DATABASE_URL, "connect_timeout", CONN_TIMEOUT)

POOL_TIMEOUT = os.getenv("DB_POOL_TIMEOUT")
if POOL_TIMEOUT:
    DATABASE_URL = add_param(DATABASE_URL, "pool_timeout", POOL_TIMEOUT)

STMT_CACHE_SIZE = os.getenv("DB_STATEMENT_CACHE_SIZE")
if STMT_CACHE_SIZE:
    DATABASE_URL = add_param(DATABASE_URL, "statement_cache_size", STMT_CACHE_SIZE)

HTTP_TIMEOUT = int(POOL_TIMEOUT) if POOL_TIMEOUT else None


class _ThreadBoundPrisma(Prisma):
    """A Prisma client that reports itself connected only on the thread that
    connected it.

    Its HTTP connection pool belongs to that thread's event loop. Code running
    on another thread's loop (direct block execution runs blocks on worker
    loops) sees it as disconnected and takes the database manager RPC path, as
    it does in the executor.
    """

    _connected_thread: int | None = None

    async def connect(self, *args, **kwargs) -> None:
        await super().connect(*args, **kwargs)
        self._connected_thread = threading.get_ident()

    def is_connected(self) -> bool:
        owner = self._connected_thread
        return super().is_connected() and owner in (None, threading.get_ident())


prisma = _ThreadBoundPrisma(
    auto_register=True,
    http={"timeout": HTTP_TIMEOUT},
    datasource={"url": DATABASE_URL},
)


logger = logging.getLogger(__name__)
RawQueryModelT = TypeVar("RawQueryModelT", bound=BaseModel)


def is_connected():
    return prisma.is_connected()


@conn_retry("Prisma", "Acquiring connection")
async def connect():
    if prisma.is_connected():
        return

    try:
        await prisma.connect()
    except Exception:
        # A failed connect leaves is_connected() True, so the retry would return at once.
        await prisma.disconnect(DISCONNECT_TIMEOUT)
        raise

    if not prisma.is_connected():
        raise ConnectionError("Failed to connect to Prisma.")

    # Log at connect, after logging is configured.
    if DB_POOL_MODE == "session":
        if SESSION_POOLER_PORT_REWRITTEN:
            logger.info(
                "DB_POOL_MODE=session: rewrote database port %s to %s "
                "and removed pgbouncer. Verify it supports session pooling.",
                TRANSACTION_POOLER_PORT,
                SESSION_POOLER_PORT,
            )
        else:
            logger.warning(
                "DB_POOL_MODE=session: database port was not %s; kept the configured "
                "endpoint and removed pgbouncer. Verify it supports session pooling. "
                "A transaction-mode endpoint can cause prepared-statement errors.",
                TRANSACTION_POOLER_PORT,
            )
    elif DB_POOL_MODE:
        logger.warning(
            f"Ignored DB_POOL_MODE={DB_POOL_MODE!r}: the only mode is 'session'"
        )

    # Connection acquired from a pool like Supabase somehow still possibly allows
    # the db client obtains a connection but still reject query connection afterward.
    # try:
    #     await prisma.execute_raw("SELECT 1")
    # except Exception as e:
    #     raise ConnectionError("Failed to connect to Prisma.") from e


# Prisma shuts the query engine down by sending it SIGINT and then calling
# ``subprocess.wait(timeout=...)``. Passing no timeout makes that wait
# unbounded, so an engine that does not act on the SIGINT wedges the caller
# forever — and because the wait is a blocking call inside an async function,
# it takes the event loop with it. The visible symptom is a test session that
# runs every test and then never prints its summary line. Bound the wait so
# an unresponsive engine is SIGKILLed instead of hung on.
DISCONNECT_TIMEOUT = timedelta(seconds=10)


@conn_retry("Prisma", "Releasing connection")
async def disconnect():
    if not prisma.is_connected():
        return

    await prisma.disconnect(DISCONNECT_TIMEOUT)

    if prisma.is_connected():
        raise ConnectionError("Failed to disconnect from Prisma.")


# Transaction timeout constant:
# increased from 15s to prevent timeout errors during graph creation under load.
TRANSACTION_TIMEOUT = timedelta(seconds=30)


@asynccontextmanager
async def transaction(timeout: timedelta = TRANSACTION_TIMEOUT):
    """
    Create a database transaction with optional timeout.

    Args:
        timeout: Transaction timeout as a timedelta.
            Defaults to `TRANSACTION_TIMEOUT` (30s).
    """
    async with prisma.tx(timeout=timeout) as tx:
        yield tx


@asynccontextmanager
async def bounded_transaction(statement_timeout_ms: int):
    """A transaction each of whose statements the database gives up on
    after *statement_timeout_ms* (``statement_timeout``, for this transaction
    only), cancelling it there, where a caller's own deadline only stops
    waiting for it."""
    async with transaction() as tx:
        await tx.query_raw(
            "SELECT set_config('statement_timeout', $1, true)",
            str(statement_timeout_ms),
        )
        yield tx


def get_database_schema() -> str:
    """Extract database schema from DATABASE_URL."""
    parsed_url = urlparse(DATABASE_URL)
    query_params = dict(parse_qsl(parsed_url.query))
    return query_params.get("schema", "public")


async def _raw_with_schema(
    query_template: str,
    *args,
    execute: bool = False,
    client: Prisma | None = None,
    model: type[RawQueryModelT] | None = None,
) -> list[dict] | list[RawQueryModelT] | int:
    """Internal: Execute raw SQL with proper schema handling.

    Use query_raw_with_schema() or execute_raw_with_schema() instead.

    Supports placeholders:
        - {schema_prefix}: Table/type prefix (e.g., "platform".)
        - {schema}: Raw schema name for application tables (e.g., platform)

    Note on pgvector types:
        Use unqualified ::vector and <=> operator in queries. PostgreSQL resolves
        these via search_path, which includes the schema where pgvector is installed
        on all environments (local, CI, dev).

    Args:
        query_template: SQL query with {schema_prefix} and/or {schema} placeholders
        *args: Query parameters
        execute: If False, executes SELECT query. If True, executes INSERT/UPDATE/DELETE.
        client: Optional Prisma client for transactions (only used when execute=True).

    Returns:
        - list[dict] if execute=False (query results)
        - int if execute=True (number of affected rows)

    Example with vector type:
        await execute_raw_with_schema(
            'INSERT INTO {schema_prefix}"Embedding" (vec) VALUES ($1::vector)',
            embedding_data
        )
    """
    schema = get_database_schema()
    schema_prefix = f'"{schema}".' if schema != "public" else ""

    formatted_query = query_template.format(
        schema_prefix=schema_prefix,
        schema=schema,
    )

    import prisma as prisma_module

    db_client = client if client else prisma_module.get_client()

    if execute:
        result = await db_client.execute_raw(formatted_query, *args)  # type: ignore
    else:
        result = await db_client.query_raw(formatted_query, *args, model=model)  # type: ignore

    return result


@overload
async def query_raw_with_schema(
    query_template: str, *args, client: Prisma | None = None
) -> list[dict]: ...


@overload
async def query_raw_with_schema(
    query_template: str,
    *args,
    model: type[RawQueryModelT],
    client: Prisma | None = None,
) -> list[RawQueryModelT]: ...


async def query_raw_with_schema(
    query_template: str,
    *args,
    model: type[RawQueryModelT] | None = None,
    client: Prisma | None = None,
) -> list[dict] | list[RawQueryModelT]:
    """Execute raw SQL SELECT query with proper schema handling.

    Args:
        query_template: SQL query with {schema_prefix} and/or {schema} placeholders
        *args: Query parameters

    Returns:
        List of result rows as dictionaries

    Example:
        results = await query_raw_with_schema(
            'SELECT * FROM {schema_prefix}"User" WHERE id = $1',
            user_id
        )
    """
    return await _raw_with_schema(
        query_template,
        *args,
        execute=False,
        model=model,
        client=client,
    )  # type: ignore


async def execute_raw_with_schema(
    query_template: str,
    *args,
    client: Prisma | None = None,
) -> int:
    """Execute raw SQL command (INSERT/UPDATE/DELETE) with proper schema handling.

    Args:
        query_template: SQL query with {schema_prefix} and/or {schema} placeholders
        *args: Query parameters
        client: Optional Prisma client for transactions

    Returns:
        Number of affected rows

    Example:
        await execute_raw_with_schema(
            'INSERT INTO {schema_prefix}"User" (id, name) VALUES ($1, $2)',
            user_id, name,
            client=tx  # Optional transaction client
        )
    """
    return await _raw_with_schema(query_template, *args, execute=True, client=client)  # type: ignore


class BaseDbModel(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))

    @field_validator("id", mode="before")
    def set_model_id(cls, id: str) -> str:
        # In case an empty ID is submitted
        return id or str(uuid4())
