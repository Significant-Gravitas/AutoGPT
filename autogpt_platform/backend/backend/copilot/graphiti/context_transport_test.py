"""Warm context against a FalkorDB that is slow to answer, on real sockets.

Building a FalkorDB client sends a synchronous INFO (falkordb's cluster
probe). Built on the event loop, a server that does not answer stalls the
whole loop, deadline timers included, so a refresh overruns its budget and
every other coroutine on the loop waits with it. These run the real refresh
path against a server that holds its reply ten times the refresh's budget:
the refresh must return with no block while the reply is still held, which a
loop stalled on that reply could not do, and the build it gave up on must
still end (its transport deadlines) or, when the server does answer, serve
the next turn from the cache. A query slower than the refresh's budget ends
the read at the budget, not at the socket, and a write through the same
kind of client still completes.

Run the live case with FalkorDB reachable (see ``conftest.py``)::

    poetry run pytest -m integration backend/copilot/graphiti/context_transport_test.py
"""

import asyncio
import contextlib
import select
import socket
import threading
import time
from collections.abc import Iterator
from unittest.mock import AsyncMock

import pytest
from redis.exceptions import TimeoutError as RedisTimeoutError

from . import client, context, context_refresh
from .config import graphiti_config
from .falkordb_driver import open_driver
from .recall_integration_fixtures import ALICE, ingest_facts

# A refresh's budget, and how long each server below holds its reply: ten
# times longer, so only a runner stall over 2.7 s could put the reply first.
_BUDGET = 0.3
_HOLD = 10 * _BUDGET
# How long a test waits for what a held reply leads to; past every hold here.
_HANG = 10.0
_MESSAGE = "who works on the Atlas project now"


@contextlib.contextmanager
def _silent_server() -> Iterator[int]:
    """A TCP port that completes the handshake and never answers: the
    operating system accepts into the backlog, nothing reads or replies."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(16)
    try:
        yield listener.getsockname()[1]
    finally:
        listener.close()


@pytest.fixture
def silent_falkordb(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with _silent_server() as port:
        monkeypatch.setattr(graphiti_config, "falkordb_host", "127.0.0.1")
        monkeypatch.setattr(graphiti_config, "falkordb_port", port)
        monkeypatch.setattr(graphiti_config, "falkordb_socket_connect_timeout", _HOLD)
        monkeypatch.setattr(graphiti_config, "falkordb_socket_timeout", _HANG)
        monkeypatch.setattr(graphiti_config, "context_refresh_timeout", _BUDGET)
        yield


@pytest.mark.asyncio
async def test_a_silent_falkordb_neither_stalls_the_loop_nor_outlasts_the_budget(
    silent_falkordb: None,
) -> None:
    """The client build's probe waits on the silence until its deadline,
    ``_HOLD``. The refresh returns at its budget with the build still
    waiting, which a build on the loop would not allow; the build then ends
    at that deadline, with the silence as the error, and holds no thread."""
    loop = asyncio.get_running_loop()
    started = loop.time()
    block = await context_refresh.refresh_warm_context("user-silent", _MESSAGE)
    elapsed = loop.time() - started
    # A build that ended has already left ``building``.
    build = client._get_loop_state().building.get("user_user-silent")

    assert block is None
    assert (
        build is not None and not build.done()
    ), f"the refresh waited {elapsed:.3f}s, for the build"
    assert elapsed >= _BUDGET, f"the refresh ended before its budget: {elapsed:.3f}s"
    done, _ = await asyncio.wait({build}, timeout=_HANG)
    assert build in done, "the abandoned build is still waiting on the server"
    assert isinstance(build.exception(), RedisTimeoutError)


class _DelayingProxy:
    """A transparent TCP proxy that holds replies back.

    By default it holds the server's first reply (the first client build's
    probe); with ``queries_only`` it holds every reply to a graph query
    instead. ``released`` is set once a held reply is let go. Threads, not
    the event loop, so a stall on the loop cannot hide it.
    """

    def __init__(
        self, upstream: tuple[str, int], delay: float, *, queries_only: bool = False
    ) -> None:
        self.released = threading.Event()
        self._upstream = upstream
        self._delay = delay
        self._queries_only = queries_only
        self._delayed = False
        self._claim = threading.Lock()
        self._done = threading.Event()
        self._sockets: list[socket.socket] = []
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(16)
        self._listener.settimeout(0.2)
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def close(self) -> None:
        self._done.set()
        self._listener.close()
        for sock in self._sockets:
            sock.close()

    def _serve(self) -> None:
        while not self._done.is_set():
            try:
                downstream, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            upstream = socket.create_connection(self._upstream, timeout=2)
            self._sockets += [downstream, upstream]
            threading.Thread(
                target=self._relay, args=(downstream, upstream), daemon=True
            ).start()

    def _relay(self, downstream: socket.socket, upstream: socket.socket) -> None:
        query_sent = False
        try:
            while not self._done.is_set():
                ready, _, _ = select.select([downstream, upstream], [], [], 0.2)
                for source in ready:
                    data = source.recv(65536)
                    if not data:
                        return
                    if source is upstream:
                        if not self._queries_only:
                            self._hold_first_reply()
                        elif query_sent:
                            query_sent = False
                            self._hold()
                        downstream.sendall(data)
                    else:
                        query_sent = query_sent or _is_graph_query(data)
                        upstream.sendall(data)
        except OSError:
            return

    def _hold_first_reply(self) -> None:
        with self._claim:
            first, self._delayed = not self._delayed, True
        if first:
            self._hold()

    def _hold(self) -> None:
        time.sleep(self._delay)
        self.released.set()


def _is_graph_query(request: bytes) -> bool:
    return b"GRAPH.QUERY" in request or b"GRAPH.RO_QUERY" in request


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_slow_falkordb_reply_does_not_stall_the_loop_and_the_build_serves_the_next_turn(
    scope_graph, stub_graphiti_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first reply of the first connection (the client build's probe)
    comes back ``_HOLD`` late, inside the probe's deadline: the refresh gives
    up at its budget while the probe is still held, the build finishes behind
    it and caches the client, and the next refresh reads through it."""
    driver, scope = scope_graph
    body = "Quick note: Alice works on Atlas, she joined in March"
    await ingest_facts(driver, scope, stub_graphiti_client, [ALICE], body=body)
    proxy = _DelayingProxy(
        (graphiti_config.falkordb_host, graphiti_config.falkordb_port), delay=_HOLD
    )
    monkeypatch.setattr(graphiti_config, "falkordb_host", "127.0.0.1")
    monkeypatch.setattr(graphiti_config, "falkordb_port", proxy.port)
    monkeypatch.setattr(graphiti_config, "falkordb_socket_connect_timeout", _HANG)
    monkeypatch.setattr(graphiti_config, "context_refresh_timeout", _BUDGET)
    # The episode read goes through the proxied client; the fact search
    # would call the embedding API.
    monkeypatch.setattr(context, "search_facts", AsyncMock(return_value=[]))
    try:
        loop = asyncio.get_running_loop()
        started = loop.time()
        first = await context_refresh.refresh_warm_context(
            scope.owner_user_id, _MESSAGE
        )
        elapsed = loop.time() - started
        held = not proxy.released.is_set()
        build = client._get_loop_state().building.get(scope.group_id)

        assert held, f"the refresh waited {elapsed:.3f}s, for the held probe"
        assert build is not None
        await asyncio.wait_for(build, timeout=_HANG)
        assert first is None
        assert (
            elapsed >= _BUDGET
        ), f"the refresh ended before its budget: {elapsed:.3f}s"

        # The read through the cache is not the race: a stalled runner must
        # not time it out.
        monkeypatch.setattr(graphiti_config, "context_refresh_timeout", _HANG)
        second = await context_refresh.refresh_warm_context(
            scope.owner_user_id, _MESSAGE
        )
        assert second is not None and body in second
    finally:
        await client.evict_client(scope.group_id)
        proxy.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_query_slower_than_the_budget_ends_the_read_at_the_budget_and_a_write_still_completes(
    scope_graph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every graph query answers ``_HOLD`` (3 s) late: after a refresh's
    budget, and after the 2 s reply timeout the memory code used to have, but
    well inside the socket timeout now. The socket decides neither outcome.
    The refresh ends at its budget with no block while the read's reply is
    still held; a write through the same kind of client the writers use
    (``open_driver``: forget, the dream, the memory API routes) waits the
    reply out and completes."""
    _, scope = scope_graph
    proxy = _DelayingProxy(
        (graphiti_config.falkordb_host, graphiti_config.falkordb_port),
        delay=_HOLD,
        queries_only=True,
    )
    monkeypatch.setattr(graphiti_config, "falkordb_host", "127.0.0.1")
    monkeypatch.setattr(graphiti_config, "falkordb_port", proxy.port)
    monkeypatch.setattr(graphiti_config, "context_refresh_timeout", _BUDGET)
    # The episode read goes through the proxied client; the fact search
    # would call the embedding API.
    monkeypatch.setattr(context, "search_facts", AsyncMock(return_value=[]))
    try:
        # Built before the clock starts, so the read waits on the query and
        # not on the build (the build's probe is not a graph query).
        await client.get_graphiti_client(scope.group_id)
        loop = asyncio.get_running_loop()
        started = loop.time()
        block = await context_refresh.refresh_warm_context(
            scope.owner_user_id, _MESSAGE
        )
        read_took = loop.time() - started
        held = not proxy.released.is_set()

        writer = open_driver(scope)
        try:
            started = loop.time()
            written = await writer.execute_query(
                "MERGE (n:TransportProbe {name: $name}) RETURN n.name AS name",
                name="slow write",
            )
            write_took = loop.time() - started
        finally:
            await writer.close()

        assert block is None
        assert held, f"the refresh waited {read_took:.3f}s, for the held query"
        assert (
            read_took >= _BUDGET
        ), f"the refresh ended before its budget: {read_took:.3f}s"
        assert written is not None
        assert written[0] == [{"name": "slow write"}]
        assert write_took >= _HOLD - 0.1, f"the write took {write_took:.3f}s"
    finally:
        await client.evict_client(scope.group_id)
        proxy.close()
