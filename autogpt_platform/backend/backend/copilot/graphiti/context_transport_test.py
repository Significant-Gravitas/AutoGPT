"""Warm context against a FalkorDB that is slow to answer, on real sockets.

Building a FalkorDB client sends a synchronous INFO (falkordb's cluster
probe). Built on the event loop, a server that does not answer stalls the
whole loop, deadline timers included, so a refresh overruns its budget and
every other coroutine on the loop waits with it. These run the real refresh
path: it must return with no block while the server still hasn't answered,
which a stalled loop can't do, and the build it gave up on must still end
(its transport deadlines) or, when the server does answer, serve the next
turn from the cache. A query slower than the refresh's budget ends the read
at the budget, not at the socket, and a write through the same kind of
client still completes.

What a fault would wait for comes only when the test says so, or at a socket
deadline seconds away, so a runner that pauses for a second fails nothing.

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

from . import client, context, context_refresh
from .config import graphiti_config
from .falkordb_driver import open_driver
from .recall_integration_fixtures import ALICE, ingest_facts

_BUDGET = 0.3
# Socket deadlines: where a refresh that ignored its budget would end, and a
# client build on the loop would let go of it. The silent server's build is
# waited out, so its deadline is the shorter one.
_SILENT_DEADLINE = 5.0
_HELD_DEADLINE = 15.0
# Far above the budget and any pause of a runner, far below _HELD_DEADLINE.
_GAVE_UP_WITHIN = 7.0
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
        # The probe uses whichever of the two is shorter, so both are pinned.
        monkeypatch.setattr(
            graphiti_config, "falkordb_socket_connect_timeout", _SILENT_DEADLINE
        )
        monkeypatch.setattr(
            graphiti_config, "falkordb_socket_timeout", _SILENT_DEADLINE
        )
        monkeypatch.setattr(graphiti_config, "context_refresh_timeout", _BUDGET)
        yield


@pytest.mark.asyncio
async def test_a_silent_falkordb_neither_stalls_the_loop_nor_outlasts_the_budget(
    silent_falkordb: None,
) -> None:
    block = await context_refresh.refresh_warm_context("user-silent", _MESSAGE)
    build = _build_still_waiting("user_user-silent")

    assert block is None
    # The build the refresh stopped waiting for ends at its socket deadline,
    # with the server's silence as the error; it is not left holding a thread.
    done, _ = await asyncio.wait({build}, timeout=60)
    assert build in done, "the abandoned build is still waiting on the server"
    assert build.exception() is not None


def _build_still_waiting(group_id: str) -> asyncio.Task:
    """The group's client build, which the refresh must have left behind: one
    that has ended was waited for, on the loop or past the budget."""
    build = client._get_loop_state().building.get(group_id)
    assert (
        build is not None and not build.done()
    ), "the refresh returned only once the build had ended"
    return build


async def _drop_client(group_id: str) -> None:
    """Close the group's client, first waiting for one a failed test left
    building, which would be cached after this and never closed."""
    build = client._get_loop_state().building.get(group_id)
    if build is not None:
        await asyncio.wait({build}, timeout=30)
    await client.evict_client(group_id)


class _HoldingProxy:
    """A transparent TCP proxy that holds replies back until ``release``.

    By default it holds every reply; with ``queries_only`` only those to a
    graph query, each ``delay`` seconds longer than that. Threads, not the
    event loop, so a stall on the loop cannot hide it.
    """

    def __init__(
        self,
        upstream: tuple[str, int],
        *,
        queries_only: bool = False,
        delay: float = 0,
    ) -> None:
        self._upstream = upstream
        self._queries_only = queries_only
        self._delay = delay
        self._released = threading.Event()
        self._done = threading.Event()
        self._sockets: list[socket.socket] = []
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(16)
        self._listener.settimeout(0.2)
        self.port = self._listener.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def release(self) -> None:
        self._released.set()

    def close(self) -> None:
        self._done.set()
        self._released.set()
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
                        if query_sent or not self._queries_only:
                            query_sent = False
                            self._released.wait()
                            time.sleep(self._delay)
                        downstream.sendall(data)
                    else:
                        query_sent = query_sent or _is_graph_query(data)
                        upstream.sendall(data)
        except OSError:
            return


def _is_graph_query(request: bytes) -> bool:
    return b"GRAPH.QUERY" in request or b"GRAPH.RO_QUERY" in request


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_slow_falkordb_reply_does_not_stall_the_loop_and_the_build_serves_the_next_turn(
    scope_graph, stub_graphiti_client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reply to the client build's probe comes back long after the
    refresh's budget, inside the socket deadline: the refresh gives up at its
    budget without stalling the loop, the build finishes behind it and caches
    the client, and the next refresh reads through it."""
    driver, scope = scope_graph
    body = "Quick note: Alice works on Atlas, she joined in March"
    await ingest_facts(driver, scope, stub_graphiti_client, [ALICE], body=body)
    proxy = _HoldingProxy(
        (graphiti_config.falkordb_host, graphiti_config.falkordb_port)
    )
    monkeypatch.setattr(graphiti_config, "falkordb_host", "127.0.0.1")
    monkeypatch.setattr(graphiti_config, "falkordb_port", proxy.port)
    monkeypatch.setattr(
        graphiti_config, "falkordb_socket_connect_timeout", _HELD_DEADLINE
    )
    monkeypatch.setattr(graphiti_config, "falkordb_socket_timeout", _HELD_DEADLINE)
    monkeypatch.setattr(graphiti_config, "context_refresh_timeout", _BUDGET)
    # The episode read goes through the proxied client; the fact search
    # would call the embedding API.
    monkeypatch.setattr(context, "search_facts", AsyncMock(return_value=[]))
    try:
        started = time.perf_counter()
        first = await context_refresh.refresh_warm_context(
            scope.owner_user_id, _MESSAGE
        )
        elapsed = time.perf_counter() - started
        build = _build_still_waiting(scope.group_id)

        assert first is None
        assert elapsed < _GAVE_UP_WITHIN, f"the refresh took {elapsed:.3f}s"

        proxy.release()
        await asyncio.wait_for(build, timeout=30)
        second = await context_refresh.refresh_warm_context(
            scope.owner_user_id, _MESSAGE
        )
        assert second is not None and body in second
    finally:
        proxy.release()
        await _drop_client(scope.group_id)
        proxy.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_query_slower_than_the_budget_ends_the_read_at_the_budget_and_a_write_still_completes(
    scope_graph, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No graph query is answered until the refresh has ended: it ends at its
    budget, with no block, not at the socket timeout. A write through the same
    kind of client the writers use (``open_driver``: forget, the dream, the
    memory API routes) whose reply comes 2.5 s late waits it out and
    completes: a short reply timeout must not end it."""
    _, scope = scope_graph
    delay = 2.5
    proxy = _HoldingProxy(
        (graphiti_config.falkordb_host, graphiti_config.falkordb_port),
        queries_only=True,
        delay=delay,
    )
    monkeypatch.setattr(graphiti_config, "falkordb_host", "127.0.0.1")
    monkeypatch.setattr(graphiti_config, "falkordb_port", proxy.port)
    monkeypatch.setattr(graphiti_config, "context_refresh_timeout", _BUDGET)
    # The episode read goes through the proxied client; the fact search
    # would call the embedding API.
    monkeypatch.setattr(context, "search_facts", AsyncMock(return_value=[]))
    try:
        # Built before the clock starts, so the read waits on the query and
        # not on the build (the build's probe is not a graph query). Only its
        # client gets the test's deadline: the writer keeps the configured one,
        # which has to outlast the slow reply.
        with monkeypatch.context() as for_the_read:
            for_the_read.setattr(
                graphiti_config, "falkordb_socket_timeout", _HELD_DEADLINE
            )
            await client.get_graphiti_client(scope.group_id)
        started = time.perf_counter()
        block = await context_refresh.refresh_warm_context(
            scope.owner_user_id, _MESSAGE
        )
        read_took = time.perf_counter() - started

        assert block is None
        assert read_took < _GAVE_UP_WITHIN, f"the refresh took {read_took:.3f}s"

        proxy.release()
        writer = open_driver(scope)
        try:
            started = time.perf_counter()
            written = await writer.execute_query(
                "MERGE (n:TransportProbe {name: $name}) RETURN n.name AS name",
                name="slow write",
            )
            write_took = time.perf_counter() - started
        finally:
            await writer.close()

        assert written is not None
        assert written[0] == [{"name": "slow write"}]
        assert write_took >= delay - 0.1, f"the write took {write_took:.3f}s"
    finally:
        proxy.release()
        await _drop_client(scope.group_id)
        proxy.close()
