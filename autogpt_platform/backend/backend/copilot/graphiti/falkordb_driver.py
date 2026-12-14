from __future__ import annotations

import logging
import re
from asyncio import sleep as sleep
from typing import TYPE_CHECKING, Any

from .config import graphiti_config as graphiti_config
from .fact_attributes import merging_save as merging_save
from .falkordb_connect import build_off_loop
from .falkordb_connect import new_falkordb_client as new_falkordb_client
from .falkordb_origins import distinct_origins as distinct_origins
from .falkordb_projection import without_embeddings as without_embeddings
from .scope import MemoryScope

if TYPE_CHECKING:
    from ._falkordb_driver_impl import AutoGPTFalkorDriver as AutoGPTFalkorDriver

logger = logging.getLogger(__name__)

# graphiti-core's ``FalkorDriver.execute_query`` logs terminal query errors
# under this logger name. Our ``execute_query`` override no longer delegates to
# ``super()`` (so it can keep intermediate retries silent), so it re-emits
# terminal errors under the SAME logger to preserve Sentry grouping — and to
# keep the SENTRY-1387 benign-teardown filter, which keys on this logger,
# working on the query path.
_UPSTREAM_QUERY_LOGGER = logging.getLogger("graphiti_core.driver.falkordb_driver")

# FalkorDB sheds load with this message when its global pending-query queue is
# full. It is a *pre-execution* rejection — the query never ran — so retrying
# is side-effect-free and safe even for writes.
_PENDING_QUEUE_OVERFLOW = "max pending queries exceeded"

# Cap each retry's total wait (jitter included) so a mis-tuned high
# ``falkordb_query_max_attempts`` / ``falkordb_query_backoff_base`` can't balloon
# one wait into minutes. At default settings total backoff stays well within the
# warm-context timeout budget.
_MAX_RETRY_DELAY_SECONDS = 2.0


# Cypher clauses that mutate the graph. Deliberately CONSERVATIVE: anything
# matching takes the write path, so a false positive merely preserves today's
# behaviour, while a false negative would send a real write to RO_QUERY and
# fail it. The runtime fallback below covers that case anyway.
_WRITE_CLAUSE_RE = re.compile(
    r"\b(CREATE|MERGE|SET|DELETE|DETACH|REMOVE|DROP|FOREACH)\b", re.IGNORECASE
)

# FalkorDB's error when the graph key does not exist yet.
_EMPTY_KEY_ERROR = "invalid graph operation on empty key"

# FalkorDB's error when a write is attempted through GRAPH.RO_QUERY:
# "graph.RO_QUERY is to be executed only on read-only queries".
#
# Match the full phrase, not a bare "read-only" substring. A spurious match
# would send a genuine READ down the write path and materialize the graph —
# the exact bug this routing exists to prevent. Redis's own replica error says
# "read only" with no hyphen, so it cannot collide with this.
_RO_VIOLATION = "read-only quer"


# Quoted string literals, and // or /* */ comments. Stripped before clause
# detection so a value like ``{kind: 'CREATE'}`` in an otherwise read-only
# query is not mistaken for a write clause — that misread would send the query
# down the graph-materializing path and reintroduce the very bug this fixes.
_CYPHER_NOISE_RE = re.compile(
    r"'(?:[^'\\]|\\.)*'"  # single-quoted literal
    r"|\"(?:[^\"\\]|\\.)*\""  # double-quoted literal
    r"|`(?:[^`]|``)*`"  # back-quoted identifier
    r"|//[^\n]*"  # line comment
    r"|/\*.*?\*/",  # block comment
    re.DOTALL,
)


# Procedure calls that WRITE but contain no standalone clause keyword, so
# _WRITE_CLAUSE_RE alone misses them: `\bCREATE\b` does not match
# `createNodeIndex` — there is no word boundary between "create" and "Node".
# graphiti-core builds its three fulltext indices this way
# (graphiti_core/graph_queries.py), so every one of them was classified
# read-only and bounced off RO_QUERY on the first write for every new group.
_WRITE_PROCEDURE_RE = re.compile(
    r"\bdb\.idx\.fulltext\.(createNodeIndex|createRelationshipIndex|drop)\b"
    r"|\bdb\.create\.",
    re.IGNORECASE,
)


def _strip_cypher_noise(cypher_query_: str) -> str:
    """Blank out literals/comments so only real clause keywords remain."""
    return _CYPHER_NOISE_RE.sub(
        lambda match: " " * len(match.group()), cypher_query_ or ""
    )


def _is_read_only_cypher(cypher_query_: str) -> bool:
    """True when the query contains no mutating clause.

    Read-only queries go to ``GRAPH.RO_QUERY``. This matters far more than
    performance: ``GRAPH.QUERY`` MATERIALIZES THE GRAPH even for a pure MATCH,
    so routing reads through it silently creates an empty, permanently
    resident graph for every user merely looked at. That is what filled
    FalkorDB to its maxmemory ceiling twice (2026-08-16 and again 2026-08-23,
    the latter in a single weekly community-rebuild sweep: 91 -> 19,033
    graphs, 100% of sampled ones empty).
    """
    text = _strip_cypher_noise(cypher_query_)
    return not (_WRITE_CLAUSE_RE.search(text) or _WRITE_PROCEDURE_RE.search(text))


def _is_pending_queue_overflow(exc: Exception) -> bool:
    return _PENDING_QUEUE_OVERFLOW in str(exc).lower()


def _driver_class() -> type[AutoGPTFalkorDriver]:
    from ._falkordb_driver_impl import AutoGPTFalkorDriver

    return AutoGPTFalkorDriver


def __getattr__(name: str) -> Any:
    if name == "AutoGPTFalkorDriver":
        return _driver_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def open_driver(
    scope: MemoryScope, *, build_indices: bool = False
) -> AutoGPTFalkorDriver:
    """Open a Cypher driver on ``scope``'s graph; the caller must close it.

    The one place scope-level code constructs a driver. ``build_indices``
    stays False unless the caller is about to write — see
    ``AutoGPTFalkorDriver`` for why a bare construction must never create a
    graph. Opening one touches no network: its client is built on the
    connect pool when the first command needs it
    (``falkordb_connect.DeferredFalkorDB``), so
    it can be opened anywhere, the event loop included.
    """
    return open_graph_driver(scope.group_id, build_indices=build_indices)


def open_graph_driver(
    database: str, *, build_indices: bool = False
) -> AutoGPTFalkorDriver:
    """Open a Cypher driver on the graph named ``database``; the caller must
    close it. For code that knows a graph only by its name (an expert
    graph's name is a digest no scope can be rebuilt from): a migration, or
    a sweep over graphs noted in Redis. Opening one creates no graph."""
    return _driver_class()(database=database, build_indices=build_indices)


async def connect_driver(
    database: str, *, build_indices: bool = False
) -> AutoGPTFalkorDriver:
    """A driver on graph ``database``, its client already built.

    Where ``open_driver`` builds the client at the first command, this
    builds it before returning, on the connect pool
    (``falkordb_connect.build_off_loop``).
    The driver itself is made here, on the loop: its constructor schedules
    the index build, when asked for.
    """
    client = await build_off_loop(new_falkordb_client)
    return _driver_class()(
        falkor_db=client, database=database, build_indices=build_indices
    )
