from __future__ import annotations

import functools
import random
from collections.abc import Awaitable
from typing import Any, cast

from falkordb.asyncio import FalkorDB
from graphiti_core.driver.driver import GraphDriver, GraphDriverSession
from graphiti_core.driver.falkordb import STOPWORDS
from graphiti_core.driver.falkordb_driver import FalkorDriver
from graphiti_core.helpers import validate_group_ids
from graphiti_core.utils.datetime_utils import convert_datetimes_to_strings

from . import falkordb_driver as _driver
from .fact_attributes import EdgeMergingSession
from .falkordb_connect import DeferredFalkorDB


class AutoGPTFalkorDriver(FalkorDriver):
    """FalkorDriver subclass with seven AutoGPT-specific tweaks.

    1. ``build_fulltext_query`` adds the per-user ``group_id`` filter so
       multi-tenant searches don't cross user graphs.

    2. ``build_indices`` parameter (defaults **False**) opts out of the
       fire-and-forget ``build_indices_and_constraints`` background task
       that graphiti-core's ``FalkorDriver.__init__`` always spawns.

       ``CREATE INDEX`` is a *write*, and in FalkorDB a write
       **materializes the graph**. So letting that task run on every
       driver construction mints a fully-indexed, permanently-resident
       graph for any user we merely *look at* — a search that returns
       nothing, a warm-context read, a community-rebuild sweep, even the
       debugging cookbook in this package's AGENTS.md. In prod that
       produced 13,732 graphs of which ~99.7% held zero nodes, and their
       index scaffolding (~750KB accounted each) is what pinned FalkorDB
       at ``maxmemory`` and made it reject every write for 13 days.

       The default is therefore False: constructing a driver must never
       be able to create a graph. Paths that genuinely write call
       ``ensure_indices()`` explicitly, which is safe because the graph
       is about to exist anyway.

    3. ``execute_query`` retries FalkorDB's transient "Max pending queries
       exceeded" backpressure with bounded jittered backoff, so a load
       spike degrades into a slightly slower memory op instead of a
       dropped one plus a Sentry alert. (SENTRY-1384.)

    4. A driver made without a client never builds one on the calling
       thread. Upstream constructs ``FalkorDB(...)`` there, whose
       constructor probes the server synchronously; this one gets a
       ``falkordb_connect.DeferredFalkorDB``, which builds the real client on the connect
       pool when the first command needs it. ``host``, ``port`` and
       ``password`` default to graphiti config.
    5. graphiti's two saves of a fact, run through ``execute_query`` or
       ``session()`` (``add_episode``'s bulk save), merge graphiti's map
       into the stored properties instead of replacing them, so what
       the platform wrote on a fact survives graphiti saving it again,
       and save nothing on a forgotten fact but its episode list
       (``fact_attributes.py``).
    6. graphiti's reads return every property of a fact or entity but its
       embedding, which graphiti would drop unread after the read had sent
       and parsed it (``falkordb_projection.py``).
    7. A graphiti BFS read that returns distinct rows walks out from each of
       its origins once, where graphiti hands its second stage the same
       origin once per fact found (``falkordb_origins.py``).
    """

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        username: str | None = None,
        password: str | None = None,
        falkor_db: FalkorDB | None = None,
        database: str = "default_db",
        *,
        build_indices: bool = False,
    ):
        # Stash the flag BEFORE super().__init__ runs because
        # FalkorDriver.__init__ fires
        # ``loop.create_task(self.build_indices_and_constraints())``
        # synchronously; our override below reads this attribute when
        # the task actually ticks on the loop.
        self._build_indices_at_init = build_indices
        if falkor_db is None:
            falkor_db = DeferredFalkorDB(
                functools.partial(
                    _driver.new_falkordb_client,
                    host,
                    port,
                    username=username,
                    password=password,
                )
            )
        super().__init__(falkor_db=falkor_db, database=database)

    @property
    def graph_name(self) -> str:
        """The graph this driver reads and writes: a memory scope's
        ``group_id``, which also names the graph's write lock
        (``scope_lock.py``)."""
        return self._database

    async def build_indices_and_constraints(self) -> None:  # type: ignore[override]
        if not self._build_indices_at_init:
            # Default path. Suppresses graphiti-core's init-time task so a
            # bare driver construction cannot materialize an empty graph.
            return
        await super().build_indices_and_constraints()

    async def ensure_indices(self) -> None:
        """Build indices regardless of the ``build_indices`` init flag.

        For write paths only. Bypasses the ``__init__`` suppression above
        because the caller is about to write — the graph will exist either
        way, so the indices cost nothing extra and searches over it need
        them. Callers should invoke this once per graph, not per write.
        """
        await super().build_indices_and_constraints()

    def clone(self, database: str) -> GraphDriver:
        """Clone onto the SUBCLASS, never a plain upstream ``FalkorDriver``.

        Upstream's ``clone()`` constructs a bare ``FalkorDriver``, which would
        re-enable the init-time ``build_indices`` task (#14052) *and* route
        every read back through ``graph.query`` — resurrecting both mass
        graph-materialization bugs with no test covering it.

        Not exercised today: every AutoGPT call site passes a single group_id.
        graphiti-core clones only when ``group_id != driver._database`` or when
        a search spans 2+ groups, so this is one line of insurance against a
        future multi-group read.
        """
        if database == self._database:
            return self
        # Upstream also special-cases ``default_group_id`` ('\\_') and maps it to
        # a 'default_db' database. That branch is unreachable here: both
        # graphiti.py clone sites call validate_group_id() first, whose
        # ^[a-zA-Z0-9_-]+$ pattern rejects the backslash, and the group_id=None
        # path never clones. Noted rather than mirrored — if it ever did become
        # reachable, this would create a graph literally named '\\_'.
        return AutoGPTFalkorDriver(
            falkor_db=self.client, database=database, build_indices=False
        )

    async def execute_query(
        self, cypher_query_, **kwargs
    ) -> tuple[list[dict[str, Any]], list[str], None] | None:
        """Run a Cypher query, retrying transient pending-queue overflow.

        "Max pending queries exceeded" is FalkorDB backpressure: the shared
        server's pending-query queue is full under concurrent memory traffic
        (ingest fan-out, warm-context searches, community rebuilds). It clears
        within milliseconds, so the rejected query is retried with jittered
        exponential backoff. Only an exhausted retry budget reaches Sentry —
        intermediate attempts stay silent. Every other error (Cypher typo,
        missing graph, connection teardown) fails fast on the first attempt,
        exactly as upstream ``FalkorDriver.execute_query``.

        Reimplemented rather than delegating to ``super()`` so per-attempt
        logging is under our control; the result-shaping mirrors upstream.
        graphiti's saves of a fact run as merges (``merging_save``), and its
        reads leave the embeddings out of what they return
        (``without_embeddings``), and a BFS read walks each origin once
        (``distinct_origins``).
        """
        cypher_query_ = _driver.merging_save(cypher_query_)
        cypher_query_ = _driver.without_embeddings(
            cypher_query_, _driver._strip_cypher_noise(cypher_query_)
        )
        graph = self._get_graph(self._database)
        # falkordb's async ``Graph.query`` is typed as its sync counterpart in
        # the stubs (returns a bare ``QueryResult``, params typed narrowly);
        # cast to the real awaitable/param types rather than suppress. Same
        # runtime call upstream ``FalkorDriver.execute_query`` makes.
        params = cast(
            dict[str, object],
            convert_datetimes_to_strings(
                _driver.distinct_origins(cypher_query_, dict(kwargs))
            ),
        )
        attempts = max(1, _driver.graphiti_config.falkordb_query_max_attempts)
        read_only = _driver._is_read_only_cypher(cypher_query_)

        attempt = 0
        while attempt < attempts:
            try:
                return self._to_records(
                    await self._dispatch(graph, cypher_query_, params, read_only)
                )
            except Exception as e:
                message = str(e).lower()
                if read_only and _driver._EMPTY_KEY_ERROR in message:
                    # No graph for this group yet, which simply means no
                    # memories. Return an empty result rather than raising —
                    # and deliberately do NOT retry via ``graph.query``, since
                    # that would materialize the graph and reintroduce the bug
                    # this routing exists to prevent.
                    #
                    # CAVEAT: FalkorDB checks key existence BEFORE
                    # read-only-ness, so a MISCLASSIFIED WRITE against a
                    # missing graph lands here rather than in the RO-violation
                    # branch below, and is silently dropped. The classifier
                    # covers every write in graphiti-core and this repo today
                    # (clause keywords + write procedures), but log the query
                    # so a future novel write clause is traceable rather than
                    # invisible. Debug level because a genuine read against a
                    # group with no memories yet is entirely normal and common.
                    _driver.logger.debug(
                        "Read on a group with no graph yet; returning empty. "
                        "Query: %s",
                        cypher_query_,
                    )
                    return [], [], None
                if read_only and _driver._RO_VIOLATION in message:
                    # The classifier called a write read-only. Degrade to the
                    # write path and log the query so the missing clause or
                    # procedure can be added to _WRITE_CLAUSE_RE /
                    # _WRITE_PROCEDURE_RE.
                    #
                    # `read_only = False` + `continue` retries on the SAME
                    # attempt: the counter is not advanced here, so the write
                    # actually runs. Consuming an attempt instead would, on the
                    # final attempt or with max_attempts=1, skip the write
                    # entirely and fall through to the "unreachable" assertion.
                    _driver.logger.warning(
                        "Query classified read-only but rejected by RO_QUERY; "
                        "retrying as a write. Query: %s",
                        cypher_query_,
                    )
                    read_only = False
                    continue
                if "already indexed" in str(e):
                    _driver._UPSTREAM_QUERY_LOGGER.info(f"Index already exists: {e}")
                    return None
                if _driver._is_pending_queue_overflow(e) and attempt < attempts - 1:
                    delay = self._pending_queue_retry_delay(attempt)
                    _driver.logger.debug(
                        "FalkorDB pending-queue overflow; retry %s/%s in %.2fs",
                        attempt + 1,
                        attempts,
                        delay,
                    )
                    await _driver.sleep(delay)
                    attempt += 1
                    continue
                # ``params`` hold user memory content (names, facts) — omit them
                # from this Sentry-routed log to avoid leaking PII. The exception
                # and query text are enough to triage a genuine failure.
                _driver._UPSTREAM_QUERY_LOGGER.error(
                    f"Error executing FalkorDB query: {e}\n{cypher_query_}"
                )
                raise
        raise AssertionError("unreachable: loop returns or raises on every path")

    def session(self, database: str | None = None) -> GraphDriverSession:
        """graphiti's FalkorDB session, running its saves of a fact as
        merges (``fact_attributes.EdgeMergingSession``)."""
        return EdgeMergingSession(self._get_graph(database))

    @staticmethod
    async def _dispatch(graph, cypher_query_, params, read_only: bool) -> Any:
        """Issue one attempt on the read-only or writing transport.

        ``GRAPH.RO_QUERY`` cannot materialize a graph; ``GRAPH.QUERY`` does,
        even for a bare MATCH. Keeping the choice here means every caller goes
        through one place.
        """
        if read_only:
            return await cast(Awaitable[Any], graph.ro_query(cypher_query_, params))
        return await cast(Awaitable[Any], graph.query(cypher_query_, params))

    @staticmethod
    def _pending_queue_retry_delay(attempt: int) -> float:
        """Jittered exponential backoff (capped) so retries drain the queue over
        time and don't synchronize across concurrent callers."""
        base = _driver.graphiti_config.falkordb_query_backoff_base
        delay = base * (2**attempt) + random.uniform(0, base)
        return min(delay, _driver._MAX_RETRY_DELAY_SECONDS)

    @staticmethod
    def _to_records(result) -> tuple[list[dict[str, Any]], list[str], None]:
        """Mirror of upstream's list-of-lists → list-of-dicts result shaping."""
        header = [h[1] for h in result.header]
        records = [
            {name: (row[i] if i < len(row) else None) for i, name in enumerate(header)}
            for row in result.result_set
        ]
        return records, header, None

    def build_fulltext_query(
        self,
        query: str,
        group_ids: list[str] | None = None,
        max_query_length: int = 128,
    ) -> str:
        validate_group_ids(group_ids)

        group_filter = ""
        if group_ids:
            group_filter = f"(@group_id:{'|'.join(group_ids)})"

        sanitized_query = self.sanitize(query)
        query_words = sanitized_query.split()
        filtered_words = [word for word in query_words if word.lower() not in STOPWORDS]
        sanitized_query = " | ".join(filtered_words)

        if not sanitized_query:
            fulltext_query = group_filter
        elif not group_filter:
            fulltext_query = f"({sanitized_query})"
        else:
            fulltext_query = f"{group_filter} ({sanitized_query})"

        if len(fulltext_query) >= max_query_length:
            return ""

        return fulltext_query
