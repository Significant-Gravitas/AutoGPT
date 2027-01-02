"""Local conftest for copilot/graphiti tests.

Two responsibilities:

1. **Opt out of the full SpinTestServer.** Mirrors
   ``backend/copilot/tools/conftest.py`` — these tests don't need
   postgres + rabbitmq.

2. **Provide FalkorDB integration fixtures.** Tests marked
   ``@pytest.mark.integration`` use the ``clean_graph`` and
   ``seeded_graph`` fixtures to talk to a live FalkorDB. The
   ``falkordb_available`` session fixture skips the integration suite
   gracefully when FalkorDB is not reachable, so local unit-test runs
   stay fast.

3. **Stub the LLM boundary.** ``stub_graphiti_client`` builds a real
   ``Graphiti`` over a live FalkorDB driver with canned LLM responses,
   so a test can drive the genuine ``add_episode`` pipeline — entity /
   edge extraction, resolution, persistence — without an API key.

Run integration tests with the platform docker-compose stack up::

    cd autogpt_platform
    docker compose up -d falkordb
    cd backend
    poetry run pytest -m integration backend/copilot/graphiti

The fixtures connect using ``GraphitiConfig`` defaults
(``localhost:6380`` host-side) — override with the standard
``GRAPHITI_FALKORDB_*`` env vars to point at a different host.
"""

import socket
import uuid
from collections.abc import Awaitable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncIterator, cast
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from graphiti_core import Graphiti
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.embedder.client import EMBEDDING_DIM, EmbedderClient
from graphiti_core.llm_client.client import LLMClient
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.prompts.models import Message
from pydantic import BaseModel
from pytest_mock import MockerFixture
from redis.asyncio import Redis

from backend.copilot import database_manager_fixtures

from . import forget_marker, recall_forget, rollout, scope_lock
from .client import _build_graphiti
from .config import graphiti_config
from .falkordb_driver import AutoGPTFalkorDriver
from .recall_fake_redis import FakeRedis
from .scope import MemoryScope

# No database manager runs in the copilot-sdk shard (see sdk/conftest.py).
fake_database_manager_clients = database_manager_fixtures.fake_database_manager_clients
database_manager = database_manager_fixtures.database_manager


@pytest.fixture(autouse=True)
def _enable_shared_memory_rollout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shared-memory behavior tests turn on shared memory, which the rollout
    leaves out (`rollout.SHARED_MEMORY`), and opt into the organization
    rollout."""
    monkeypatch.setattr(rollout, "SHARED_MEMORY", True)
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    graphiti_dir = Path(__file__).parent
    for item in items:
        if not item.path.is_relative_to(graphiti_dir):
            continue
        if not pytest_asyncio.is_async_test(item):
            continue
        asyncio_marker = item.get_closest_marker("asyncio")
        if asyncio_marker and "loop_scope" in asyncio_marker.kwargs:
            continue
        item.add_marker(pytest.mark.asyncio(loop_scope="function"), append=False)


class ScriptedLLMClient(LLMClient):
    """Real ``LLMClient`` whose responses are canned per response model.

    Keyed by ``response_model.__name__`` so one instance can serve every
    prompt ``add_episode`` issues. Unlisted models get ``{}`` — graphiti's
    per-entity-type attribute models are all-optional, so an empty payload
    validates into defaults.
    """

    def __init__(self, responses: dict[str, dict] | None = None) -> None:
        super().__init__(config=None, cache=False)
        self.responses = responses or {}

    async def _generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int = 16384,
        model_size: ModelSize = ModelSize.medium,
    ) -> dict:
        name = response_model.__name__ if response_model else "raw"
        return self.responses.get(name, {})


class StubEmbedder(EmbedderClient):
    """Constant vectors — no integration test ranks by similarity."""

    async def create(
        self, input_data: str | list[str] | Iterable[int] | Iterable[Iterable[int]]
    ) -> list[float]:
        return [0.1] * EMBEDDING_DIM

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        return [[0.1] * EMBEDDING_DIM for _ in input_data_list]


class StubCrossEncoder(CrossEncoderClient):
    """Reranking is a search-path concern; ingestion never calls it."""

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        return [(passage, 1.0) for passage in passages]


@pytest.fixture
def stub_graphiti_client():
    """Factory building a ``Graphiti`` with only the LLM boundary stubbed.

    Call as ``stub_graphiti_client(driver, responses)``. Builds through the
    production factory ``client._build_graphiti``, overriding only the three
    boundaries that would otherwise make network calls, so the ingestion
    pipeline under test behaves as it does in production minus the API
    calls — and so a kwarg added to production wiring reaches these tests
    instead of drifting from a hand-mirrored copy.
    """

    def _build(driver: AutoGPTFalkorDriver, responses: dict[str, dict]) -> Graphiti:
        return _build_graphiti(
            # Unused: the driver below already carries the test database.
            group_id="",
            llm_client=ScriptedLLMClient(responses),
            embedder=StubEmbedder(),
            cross_encoder=StubCrossEncoder(),
            graph_driver=driver,
        )

    return _build


@pytest.fixture(autouse=True)
def lock_redis(mocker: MockerFixture) -> FakeRedis:
    """Every test's own in-memory Redis for the graph write lock
    (``scope_lock.py``) and the forget note (``forget_marker.py``), so no
    unit test reaches for a real one; the live tests' ``scope_graph`` swaps
    in FalkorDB's own for the lock (``live_lock``)."""
    redis = FakeRedis()
    for module in (scope_lock, forget_marker):
        mocker.patch.object(
            module, "get_redis_async", mocker.AsyncMock(return_value=redis)
        )
    return redis


@pytest.fixture(autouse=True)
def dream_copies(mocker: MockerFixture) -> AsyncMock:
    """No forget here reaches Postgres: a hard forget's blanking of the
    dream's copies (``dream/forget_copies.py``) does nothing and marks no
    pass. Tests of that step read or set this mock."""
    blank = mocker.AsyncMock(return_value=[])
    mocker.patch.object(recall_forget, "blank_dream_copies", blank)
    return blank


@pytest_asyncio.fixture(loop_scope="function")
async def live_lock(
    falkordb_available: bool, mocker: MockerFixture
) -> AsyncIterator[Redis]:
    """The FalkorDB server's own Redis as the graph write lock's backend,
    so the live tests take a real ``SET NX`` lock and run its scripts."""
    redis = Redis(
        host=graphiti_config.falkordb_host,
        port=graphiti_config.falkordb_port,
        password=graphiti_config.falkordb_password or None,
        decode_responses=True,
    )
    mocker.patch.object(
        scope_lock, "get_redis_async", mocker.AsyncMock(return_value=redis)
    )
    try:
        yield redis
    finally:
        await redis.aclose()


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def server():  # type: ignore[override]
    """No-op server stub — graphiti tests don't need the full backend."""
    return None


@pytest.fixture(scope="session")
def falkordb_available() -> bool:
    """Skip the calling integration suite if FalkorDB is unreachable.

    Resolves host + port from ``GraphitiConfig`` so a developer who has
    customized the env stays in sync. A 1-second TCP probe is enough to
    confirm the port is open — Graphiti's own client will surface any
    deeper protocol mismatch when the test actually runs.
    """
    host = graphiti_config.falkordb_host
    port = graphiti_config.falkordb_port
    try:
        with socket.create_connection((host, port), timeout=1.0):
            pass
    except OSError as exc:
        pytest.skip(
            f"FalkorDB not reachable at {host}:{port} ({exc.__class__.__name__}). "
            "Bring it up with `docker compose up -d falkordb` from autogpt_platform/, "
            "or set GRAPHITI_FALKORDB_HOST / GRAPHITI_FALKORDB_PORT to a reachable instance."
        )
    return True


@pytest.fixture
def patient_connects(falkordb_available: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """Gives a live test longer to open a connection than production allows.

    Ingestion opens several at once, and on a busy CI runner one can take
    longer than the 1-second default. A test about that deadline sets its own.
    """
    monkeypatch.setattr(graphiti_config, "falkordb_socket_connect_timeout", 10.0)


def _new_test_group_id() -> str:
    """Mint a unique group_id for the current test.

    The ``test_`` prefix matches the project convention for ephemeral
    Graphiti databases and is easy to grep / sweep. UUID is truncated
    to 16 chars to stay well under the 128-char limit enforced by
    ``derive_group_id``.
    """
    return f"test_{uuid.uuid4().hex[:16]}"


async def _drop_database(driver: AutoGPTFalkorDriver) -> None:
    """Best-effort full wipe of the test database via Cypher.

    DETACH DELETE everything covers entities, episodes, communities, and
    all edges between them. Falls back silently — if the wipe fails on
    cleanup we don't want to fail the test that already passed.
    """
    try:
        await driver.execute_query("MATCH (n) DETACH DELETE n")
    except Exception:
        pass


@pytest_asyncio.fixture(loop_scope="function")
async def clean_graph(
    patient_connects: None,
) -> AsyncIterator[tuple[AutoGPTFalkorDriver, str]]:
    """A per-test FalkorDB driver scoped to a fresh group_id.

    Yields ``(driver, group_id)``. After the test, every node + edge in
    the database is detach-deleted; the database itself is left
    in place (FalkorDB doesn't expose a "drop database" Cypher and the
    test FalkorDB is ephemeral anyway).

    Passes ``build_indices=False`` so the driver does NOT spawn the
    background ``build_indices_and_constraints`` task graphiti-core's
    ``FalkorDriver.__init__`` fires by default. That task runs many
    sequential ``CREATE INDEX`` statements that race the test's own
    queries — the integration tests hang indefinitely on the test
    runner with ``Connection closed by server`` retries piling up.
    Indexes are irrelevant to these tests anyway (they assert against
    Cypher we issue directly), so opting out is harmless. See the
    ``AutoGPTFalkorDriver`` docstring for the production rationale.
    """
    group_id = _new_test_group_id()
    driver = AutoGPTFalkorDriver(
        host=graphiti_config.falkordb_host,
        port=graphiti_config.falkordb_port,
        password=graphiti_config.falkordb_password or None,
        database=group_id,
        build_indices=False,
    )
    try:
        yield driver, group_id
    finally:
        await _drop_database(driver)
        await driver.close()


@pytest_asyncio.fixture(loop_scope="function")
async def scope_graph(
    patient_connects: None,
    live_lock: Redis,
) -> AsyncIterator[tuple[AutoGPTFalkorDriver, MemoryScope]]:
    """A fresh account scope and a driver on that scope's own database.

    For code that opens its own driver from a ``MemoryScope`` (the recall
    layer, ratification): ``clean_graph``'s standalone ``test_*`` database is
    not derivable from any scope, so such code would read an empty graph.
    Indices are built first, as the ingestion write path does, so graphiti's
    searches and ``add_episode`` work. The graph is dropped afterwards with a
    real ``GRAPH.DELETE``; ``DETACH DELETE`` would leave an empty
    ``user_test-*`` graph behind on a shared instance. Its writers lock
    through FalkorDB's own Redis (``live_lock``).
    """
    scope = MemoryScope.for_user(f"test-{uuid.uuid4().hex[:16]}")
    driver = AutoGPTFalkorDriver(
        host=graphiti_config.falkordb_host,
        port=graphiti_config.falkordb_port,
        password=graphiti_config.falkordb_password or None,
        database=scope.group_id,
        build_indices=False,
    )
    try:
        await driver.ensure_indices()
        yield driver, scope
    finally:
        try:
            # falkordb's async ``Graph.delete`` is typed as its sync twin;
            # the same cast ``falkordb_driver.py`` uses for ``query``.
            await cast(Awaitable[None], driver._get_graph(None).delete())
        except Exception as exc:
            if "empty key" not in str(exc).lower():
                raise
        finally:
            await driver.close()


@pytest_asyncio.fixture(loop_scope="function")
async def seeded_graph(
    clean_graph: tuple[AutoGPTFalkorDriver, str],
) -> tuple[AutoGPTFalkorDriver, str]:
    """A canonical small graph for tests that need preexisting state.

    Three entities, two ``:RELATES_TO`` edges, all with the new edge
    properties from ``MemoryFact`` already populated so tests that
    exercise post-P-1 behavior can run without a separate ingestion
    step. The shape::

        (Alice {uuid:'alice'})-[:RELATES_TO {uuid:'e1', status:'active'}]->(Atlas {uuid:'atlas'})
        (Bob   {uuid:'bob'})  -[:RELATES_TO {uuid:'e2', status:'active'}]->(Atlas {uuid:'atlas'})
    """
    driver, group_id = clean_graph
    # FalkorDB doesn't implement Cypher's no-arg ``datetime()`` function
    # (it errors with ``Unknown function 'datetime'``). Generate the
    # timestamp in Python and bind it as a parameter so the seed query
    # runs cleanly against FalkorDB — same workaround the production
    # ``dream/fetch.py`` and ``tools/graphiti_forget.py`` use against
    # the same backend.
    now_iso = datetime.now(timezone.utc).isoformat()
    await driver.execute_query(
        """
        CREATE
          (a:Entity {uuid: 'alice', name: 'Alice', group_id: $gid, created_at: $now}),
          (b:Entity {uuid: 'bob',   name: 'Bob',   group_id: $gid, created_at: $now}),
          (t:Entity {uuid: 'atlas', name: 'Atlas', group_id: $gid, created_at: $now}),
          (a)-[:RELATES_TO {
              uuid: 'e1',
              group_id: $gid,
              fact: 'Alice works on Atlas',
              name: 'works_on',
              status: 'active',
              confidence: 0.9,
              source_kind: 'user_asserted',
              scope: 'real:global',
              provenance: 'session:test#msg:1',
              created_at: $now
          }]->(t),
          (b)-[:RELATES_TO {
              uuid: 'e2',
              group_id: $gid,
              fact: 'Bob works on Atlas',
              name: 'works_on',
              status: 'active',
              confidence: 0.8,
              source_kind: 'user_asserted',
              scope: 'real:global',
              provenance: 'session:test#msg:2',
              created_at: $now
          }]->(t)
        """,
        gid=group_id,
        now=now_iso,
    )
    return driver, group_id


@pytest.fixture(autouse=True)
def memory_storage_boundary(request, monkeypatch):
    """Stand-ins for what the memory code reads from Postgres through the
    database manager, which no test here runs. Every test gets one for the
    memory registry (`backend.data.memory_scope`), in every module that reads
    it. An integration test reads and writes FalkorDB alone, so it also gets a
    stand-in for `has_live_resource_access` that always allows the read or
    write, the check that the owner may still reach where the memory lives.
    Both are tested against Postgres: `org_scope_integration_test` overrides
    this fixture, and `ingest_checked_db_test` keeps the real check."""
    from backend.copilot.dream import orchestrator
    from backend.copilot.graphiti import context, ingest, maintenance, scope_resolution
    from backend.data import db_accessors

    memory_store = MagicMock()
    memory_store.get_personal_memory_organization = AsyncMock(return_value="org-1")
    memory_store.register_memory_scope = AsyncMock()
    memory_store.list_memory_scopes = AsyncMock(return_value=[])
    for module in (scope_resolution, db_accessors, ingest, maintenance, orchestrator):
        monkeypatch.setattr(module, "memory_db", lambda: memory_store)
    if request.node.get_closest_marker("integration"):
        access = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
        for module in (scope_resolution, ingest, context):
            monkeypatch.setattr(module, "credit_db", lambda: access)


@pytest.fixture(autouse=True)
def memory_is_set_up(monkeypatch):
    """The keys memory needs are present and accepted, so a test that stores a
    memory reaches the queue. CI has no memory keys, and `store_memory` now
    refuses up front without them. A test of that refusal patches these names
    itself, as `tools/graphiti_store_setup_test` does."""
    from backend.copilot.tools import graphiti_store

    ok = MagicMock(status="ok", message=None)
    monkeypatch.setattr(graphiti_store, "user_setup_problem", lambda: None)
    monkeypatch.setattr(graphiti_store, "probe_embedder", AsyncMock(return_value=ok))
    monkeypatch.setattr(graphiti_store, "probe_llm", AsyncMock(return_value=ok))
