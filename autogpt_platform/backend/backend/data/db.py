import logging
import os
import threading
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import TypeVar, overload
from urllib.parse import parse_qsl, urlparse
from uuid import uuid4

from dotenv import load_dotenv
from prisma import Prisma
from pydantic import BaseModel, Field, field_validator

from backend.data.db_config import (
    SESSION_POOLER_PORT,
    TRANSACTION_POOLER_PORT,
)
from backend.data.db_config import add_param as add_param
from backend.data.db_config import build_database_url
from backend.data.db_errors import RetryablePrisma, transaction_writes
from backend.util.retry import conn_retry

load_dotenv()

PRISMA_SCHEMA = os.getenv("PRISMA_SCHEMA", "schema.prisma")
os.environ["PRISMA_SCHEMA_PATH"] = PRISMA_SCHEMA

# Session pooling reserves a server connection per pooled client connection.
# Size DB_CONNECTION_LIMIT accordingly; DB_STATEMENT_CACHE_SIZE=0 disables
# Prisma's prepared-statement cache.
DATABASE_URL = build_database_url(os.environ)
DB_POOL_MODE = os.getenv("DB_POOL_MODE", "")
SESSION_POOLER_PORT_REWRITTEN = (
    DB_POOL_MODE == "session"
    and urlparse(os.getenv("DATABASE_URL", "postgresql://localhost:5432")).port
    == TRANSACTION_POOLER_PORT
)
POOL_TIMEOUT = os.getenv("DB_POOL_TIMEOUT")
HTTP_TIMEOUT = int(POOL_TIMEOUT) if POOL_TIMEOUT else None
# How long the database manager's queries wait for a pooled connection
# (`bound_pool_wait`): its callers ask again on a busy answer, where a long wait
# would end in an error they don't.
DATABASE_MANAGER_POOL_WAIT_SECONDS = 10


class _ThreadBoundPrisma(RetryablePrisma):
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


def bound_pool_wait(seconds: int) -> None:
    """This process's queries wait at most *seconds* for a pooled connection,
    whatever ``DB_POOL_TIMEOUT`` says, then raise `DatabasePoolBusyError`. For
    the database manager, whose callers ask again. The client reads its URL as
    it connects (`Prisma._prepare_connect_args`), so one already connected
    keeps its wait until it connects again.

    It sets the client's ``_datasource``, which Prisma keeps private: its
    ``connect`` takes no URL, and this shared client is built at import,
    before the process knows it is the database manager, so neither the
    constructor nor ``connect`` can be given the bounded URL. A Prisma that
    no longer has it fails here, as the database manager starts, rather
    than leave its queries' wait unbounded."""
    if not hasattr(prisma, "_datasource"):
        raise RuntimeError(
            "Prisma's client has no _datasource: the database manager's pool "
            "wait can't be bounded (backend.data.db.bound_pool_wait)"
        )
    prisma._datasource = {"url": add_param(DATABASE_URL, "pool_timeout", str(seconds))}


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
                f"DB_POOL_MODE=session: rewrote database port {TRANSACTION_POOLER_PORT} "
                f"to {SESSION_POOLER_PORT} and removed pgbouncer. "
                "Verify it supports session pooling."
            )
        else:
            logger.warning(
                "DB_POOL_MODE=session: database port was not "
                f"{TRANSACTION_POOLER_PORT}; kept the configured endpoint and removed "
                "pgbouncer. Verify it supports session pooling. A transaction-mode "
                "endpoint can cause prepared-statement errors."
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
    with transaction_writes() as committed:
        async with prisma.tx(timeout=timeout) as tx:
            yield tx
        # Committed: what it wrote for the call being answered has landed.
        committed()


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
