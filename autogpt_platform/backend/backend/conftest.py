import gc
import inspect
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from multiprocessing import get_all_start_methods, get_context, set_forkserver_preload
from threading import Thread
from unittest.mock import NonCallableMock
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
import redis.asyncio.cluster
import sentry_sdk
from dotenv import load_dotenv
from sentry_sdk.envelope import Envelope
from sentry_sdk.transport import Transport

from backend.data import redis_client, request_slots, versioned_cache
from backend.data.subscription_lookup_cache import ACTIVE_SUBSCRIPTIONS
from backend.data.subscription_lookup_unconfirmed import UnconfirmedInvalidations
from backend.data.subscription_pending_cache import PENDING_CHANGES
from backend.util import cache as shared_cache
from backend.util import cache_redis, posthog_client, tokenizer
from backend.util.httpx_client_guard import HttpxClientGuard, left_open_report
from backend.util.logging import configure_logging
from backend.util.platform_payment import settings as platform_payment_settings
from backend.util.redis_client_guard import RedisClientGuard
from backend.util.redis_client_guard import left_open_report as redis_left_open_report
from backend.util.settings import Settings
from backend.util.testing import unreachable_tcp_endpoints
from backend.util.tokenizer_download_guard import (
    TokenizerDownloadGuard,
    refused_report,
)
from backend.util.tracing import traces_sampler

load_dotenv()


def _with_query_param(url: str, key: str, value: str) -> str:
    parsed = urlparse(url)
    query = dict(parse_qsl(parsed.query))
    query[key] = value
    return urlunparse(parsed._replace(query=urlencode(query)))


# Every database connection this session opens, the server fixture's service
# processes included, carries this name, so no_leaked_db_transaction can tell
# them from any other client of the same database. Set before anything imports
# backend.data.db, which reads the URL once; the default is that module's own.
os.environ["DATABASE_URL"] = _with_query_param(
    os.environ.get("DATABASE_URL", "postgresql://localhost:5432"),
    "application_name",
    f"autogpt-tests-{uuid4().hex[:8]}",
)
# The server fixture's service processes refuse a task that asks for a request
# slot while its request holds one, as this process does (see
# nested_request_slot_waits_fail).
os.environ["FAIL_NESTED_REQUEST_SLOT_WAITS"] = "true"

#  NOTE: You can run tests like with the --log-cli-level=INFO to see the logs
# Set up logging
configure_logging()
logger = logging.getLogger(__name__)
_preload_started = False

# Reduce Prisma log spam unless PRISMA_DEBUG is set
if not os.getenv("PRISMA_DEBUG"):
    prisma_logger = logging.getLogger("prisma")
    prisma_logger.setLevel(logging.INFO)


def pytest_itemcollected(item: pytest.Function) -> None:
    global _preload_started
    if (
        _preload_started
        or os.getenv("CI")
        or item.config.getoption("collectonly")
        or "server" not in item.fixturenames
        or "forkserver" not in get_all_start_methods()
    ):
        return
    set_forkserver_preload(["scripts.server_preload"])
    Thread(target=_warm_test_forkserver, daemon=True).start()
    _preload_started = True


_HEAP_FROZEN = pytest.StashKey[bool]()


def pytest_collection_finish(session: pytest.Session) -> None:
    """Keep what importing the tests left behind, over two million objects in
    the big CI shards, out of the garbage collections made while tests run. Each
    full one stopped the whole process for one to two seconds there, and failed
    whichever test it fell in if that one had a shorter time limit. A test that
    calls ``gc.unfreeze()`` brings that back for every test after it."""
    # First, or garbage would be kept as well.
    gc.collect()
    gc.freeze()
    session.config.stash[_HEAP_FROZEN] = True


@pytest.fixture
def heap_frozen_for_session(pytestconfig: pytest.Config) -> bool:
    """Whether ``pytest_collection_finish`` froze the heap for this run."""
    return pytestconfig.stash.get(_HEAP_FROZEN, False)


def _warm_test_forkserver() -> None:
    process = get_context("forkserver").Process(target=os.getpid)
    process.start()
    process.join()


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def server():
    from backend.util.test import SpinTestServer

    await _require_test_stack()
    async with SpinTestServer() as server:
        async with _track_test_graphs(server):
            yield server


@pytest.fixture(autouse=True)
def no_org_access_grants(request: pytest.FixtureRequest, monkeypatch):
    """No account holds an admin's organization grant unless a test asks.

    The grant is a database read on the organization gate's path; a unit
    test without a database would wait on the DatabaseManager for it. A
    test marked ``real_org_access`` reads the real grants.
    """
    if request.node.get_closest_marker("real_org_access"):
        return
    # Imported here, like SpinTestServer above: the gate's modules read
    # DATABASE_URL on import, before load_dotenv has run at the top.
    from backend.api.features.orgs import rollout

    async def no_grant(_user_id: str) -> bool:
        return False

    monkeypatch.setattr(rollout, "org_access_granted", no_grant)
    monkeypatch.setattr(rollout, "org_access_granted_now", no_grant)
    monkeypatch.setattr(rollout, "own_org_access_granted", no_grant)


async def _require_test_stack() -> None:
    """Fail every test that needs the server at once, naming the service that
    is down, instead of leaving the server's clients retrying it forever. A
    failure, not a skip: a CI job that lost its services must stay red."""
    database = urlparse(os.environ["DATABASE_URL"])
    config = Settings().config
    missing = await unreachable_tcp_endpoints(
        {
            "Postgres (DATABASE_URL)": (
                database.hostname or "localhost",
                database.port or 5432,
            ),
            "Redis (REDIS_CLUSTER_HOST/PORT, else REDIS_HOST/PORT)": (
                redis_client.HOST,
                redis_client.PORT,
            ),
            "RabbitMQ (RABBITMQ_CLUSTER_HOST/PORT, else RABBITMQ_HOST/PORT)": (
                config.rabbitmq_host,
                config.rabbitmq_port,
            ),
        },
        within=30,
    )
    if missing:
        pytest.fail(
            "The backend test stack is unreachable: "
            + "; ".join(missing)
            + ". Start Postgres, Redis and RabbitMQ (backend/TESTING.md) and "
            "point those variables at them.",
            pytrace=False,
        )


@pytest_asyncio.fixture(autouse=True)
async def no_leaked_db_transaction(request: pytest.FixtureRequest):
    """Fail a test that leaves a database transaction open.

    A connection back in the pool inside an open transaction runs every later
    test's statements inside it: their writes are never committed, and the
    first one that fails aborts the rest. Checked while the session's client
    is connected, i.e. once a test has started the server.
    """
    started = datetime.now(timezone.utc)
    yield
    # Nothing can leak through a database layer this session never loaded,
    # and checking that keeps Prisma out of unit-only runs.
    if "backend.data.db" not in sys.modules:
        return
    from prisma import get_client

    from backend.data.db_transaction_guard import end_leaked_transactions

    # The registered client, not backend.data.db.prisma: a test's patch of that
    # attribute can still be in place while this teardown runs.
    client = get_client()
    if not client.is_connected():
        return
    report = await end_leaked_transactions(client)
    if not report.leaks:
        return
    pytest.fail(
        f"{request.node.nodeid} left a database transaction open (test began "
        f"{started.isoformat()}); every later test would have run inside it:\n"
        + "\n".join(
            f"  pid {leak.pid}, {leak.state}, opened {leak.xact_start.isoformat()},"
            f" last statement: {leak.last_query}"
            for leak in report.leaks
        )
        + (
            f"\nBackends {report.survivors} could not be confirmed ended, so "
            "later tests may still see their transactions."
            if report.survivors
            else ""
        ),
        pytrace=False,
    )


@pytest.fixture(autouse=True)
def fresh_block_definitions() -> None:
    """Give each test new shared block instances: a constructor can read
    settings a test patches, and the instance keeps what it read."""
    # Unit-only runs never load the blocks, so there is nothing to clear.
    if blocks := sys.modules.get("backend.blocks"):
        blocks._block_definitions.clear()


@pytest.fixture(autouse=True)
def patient_shared_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """In production the shared cache waits ``REDIS_OP_TIMEOUT_S`` (1 s) for
    each Redis command, each connect and each close of a loop's client, then
    gives up. A runner that pauses that long would turn a test's hit into a
    miss, or leave a client open for the guard to fail, so a test waits 30 s.
    A test of a bound sets its own."""
    monkeypatch.setattr(shared_cache, "REDIS_OP_TIMEOUT_S", 30.0)
    monkeypatch.setattr(cache_redis, "REDIS_OP_TIMEOUT_S", 30.0)


_HTTPX_CLIENTS = HttpxClientGuard()
_REDIS_CLIENTS = RedisClientGuard()
_TOKENIZER_DOWNLOADS = TokenizerDownloadGuard()
_TOLERATED_REDIS_LEAKS: list[str] = []


@pytest.fixture(scope="session", autouse=True)
def record_httpx_clients() -> Iterator[None]:
    """Shows ``pytest_runtest_teardown`` the LLM SDK clients and the async
    Redis Cluster clients each test used, and the tokenizer files it tried to
    download."""
    redis_cluster = redis.asyncio.cluster.RedisCluster
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            httpx.AsyncClient, "send", _HTTPX_CLIENTS.wrap(httpx.AsyncClient.send)
        )
        patch.setattr(
            redis_cluster,
            "execute_command",
            _REDIS_CLIENTS.wrap(redis_cluster.execute_command),
        )
        if os.getenv("CI") or os.getenv("TIKTOKEN_CACHE_DIR"):
            # tiktoken's module, reached through the one that sets its reader on
            # import: imported later, that would undo this patch.
            patch.setattr(
                tokenizer.tiktoken.load, "read_file", _TOKENIZER_DOWNLOADS.read_file
            )
        yield


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item: pytest.Item) -> Iterator[None]:
    _HTTPX_CLIENTS.start()
    _REDIS_CLIENTS.start()
    _TOKENIZER_DOWNLOADS.start()
    return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_teardown(item: pytest.Item) -> Iterator[None]:
    """Fail a test that leaves an OpenAI, Anthropic or Groq client, or an
    async Redis Cluster client, open on its closed event loop, so the test
    that leaked it fails instead of whichever one runs when the client is
    garbage-collected (``httpx_client_guard.py``, ``redis_client_guard.py``).
    Also fail one that made tiktoken download a file
    (``tokenizer_download_guard.py``). When teardown itself fails, its error
    stands, with these reports noted on it."""
    try:
        result = yield
    except BaseException as error:
        for report in _guard_reports(item.nodeid):
            error.add_note(report)
        raise
    if reports := _guard_reports(item.nodeid):
        pytest.fail("\n\n".join(reports), pytrace=False)
    return result


def _guard_reports(nodeid: str) -> list[str]:
    reports = []
    if left_open := _HTTPX_CLIENTS.stop():
        reports.append(left_open_report(nodeid, left_open))
    if left_open := _REDIS_CLIENTS.stop():
        reports.append(redis_left_open_report(nodeid, left_open))
    if refused := _TOKENIZER_DOWNLOADS.stop():
        reports.append(refused_report(nodeid, refused))
    if _REDIS_CLIENTS.tolerated:
        _TOLERATED_REDIS_LEAKS.append(
            redis_left_open_report(nodeid, _REDIS_CLIENTS.tolerated)
        )
    return reports


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if _TOLERATED_REDIS_LEAKS:
        terminalreporter.section(
            "async Redis clients left open, reported but not failed (#17087)"
        )
        for report in _TOLERATED_REDIS_LEAKS:
            terminalreporter.write_line(report)


@pytest.fixture(autouse=True)
def mocked_chats_say_whose_expert_they_have(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Fail a test in which code asks a mocked chat whether it is with a team's
    expert (``metadata.team_expert``) and the test never said. Any attribute of a
    mock counts as true, and such a chat is refused much, so the test may pass
    without reaching what it is about."""
    asked: list[str] = []
    answer = NonCallableMock.__getattr__

    def recorded(self: NonCallableMock, name: str) -> object:
        if name == "team_expert":
            asked.append(repr(self))
        return answer(self, name)

    monkeypatch.setattr(NonCallableMock, "__getattr__", recorded)
    yield
    if asked:
        pytest.fail(
            f"{request.node.nodeid} has a mocked chat that doesn't say whether it is "
            f"with a team's expert: {asked[0]}. Build it with `mock_session` "
            "(backend/copilot/tools/_test_data.py), or set its "
            "`metadata.team_expert`.",
            pytrace=False,
        )


@pytest.fixture(autouse=True)
def no_force_all_flags(monkeypatch: pytest.MonkeyPatch):
    """``load_dotenv()`` above copies ``.env`` into ``os.environ``, so a developer
    who turned on ``FORCE_ALL_FLAGS`` locally would otherwise fail every
    flag-off test. Tests that want the switch on set it themselves."""
    monkeypatch.delenv("FORCE_ALL_FLAGS", raising=False)
    monkeypatch.delenv("NEXT_PUBLIC_FORCE_ALL_FLAGS", raising=False)


@pytest.fixture(autouse=True)
def no_given_up_alerts(monkeypatch: pytest.MonkeyPatch):
    """A service call that gives up at its deadline posts a critical alert,
    from a thread of its own through a real notification client, and counts
    it in the process's alert limit (`backend.util.service._report_given_up`).
    A test leaves neither behind: its alerts go nowhere, and the limit starts
    fresh. Tests of the alerts collect them themselves."""
    from backend.util import retry, service

    monkeypatch.setattr(service, "_send_critical_alert", lambda _message: None)
    monkeypatch.setattr(retry, "_alert_rate_limiter", {})


@pytest.fixture(autouse=True)
def nested_request_slot_waits_fail(monkeypatch: pytest.MonkeyPatch):
    """A task that asks for a request slot while its request holds one fails
    its test (`backend.data.request_slots.nested_slot_wait`), where
    production only counts it."""
    monkeypatch.setattr(request_slots, "FAIL_NESTED_SLOT_WAITS", True)


@pytest.fixture(autouse=True)
def no_sandbox_limits(monkeypatch: pytest.MonkeyPatch):
    """The running-box limits list E2B and write Redis on every box start, so a
    test that fakes a create would reach both; ``sandbox_limits_test`` sets them."""
    monkeypatch.setenv("E2B_DEPLOYMENT_SANDBOX_LIMIT", "0")
    monkeypatch.setenv("E2B_ACCOUNT_SANDBOX_LIMIT", "0")


@pytest.fixture(autouse=True)
def platform_payment_off(set_platform_payment):
    """Payment is off unless a test turns it on, whatever this machine's ``.env`` sets."""
    set_platform_payment(False)


@pytest.fixture
def set_platform_payment(monkeypatch: pytest.MonkeyPatch):
    """Turn ``ENABLE_PLATFORM_PAYMENT`` on or off for one test."""

    def set_payment(enabled: bool) -> None:
        monkeypatch.setattr(
            platform_payment_settings.config, "enable_platform_payment", enabled
        )

    return set_payment


@pytest.fixture(autouse=True)
def isolated_versioned_caches(monkeypatch: pytest.MonkeyPatch):
    """Versioned caches live in Redis, which outlives a test and is shared by
    parallel runs: give every test keys of its own, empty process-local state,
    and a Redis that hasn't backed off after an earlier test's failure."""
    run = uuid4().hex
    monkeypatch.setattr(versioned_cache._backoff, "until", 0.0)
    for cache in (ACTIVE_SUBSCRIPTIONS, PENDING_CHANGES):
        monkeypatch.setattr(cache, "prefix", f"test:{run}:{cache.prefix}")
        monkeypatch.setattr(cache, "_in_flight", {})
        monkeypatch.setattr(cache, "_fallback", {})
        monkeypatch.setattr(
            cache,
            "_unconfirmed",
            UnconfirmedInvalidations(lifetime=cache.ttl_seconds + 1),
        )


@pytest.fixture
def round_trips(monkeypatch: pytest.MonkeyPatch):
    """Count a block's database round trips, as ``with round_trips() as
    counted:`` (`backend.data.round_trip_count`). Imported here, not at the
    top, to keep Prisma out of unit-only runs."""
    from prisma.engine._http import AsyncHTTPEngine

    from backend.data import round_trip_count

    # The counter reads each call's body from its `content` keyword; a
    # client that renamed it would leave every call unnamed.
    assert "content" in inspect.signature(AsyncHTTPEngine.request).parameters
    monkeypatch.setattr(
        AsyncHTTPEngine,
        "request",
        round_trip_count.counting_engine_request(AsyncHTTPEngine.request),
    )
    return round_trip_count.count_round_trips


@pytest.fixture
def test_user_id() -> str:
    """Test user ID fixture."""
    return "3e53486c-cf57-477e-ba2a-cb02dc828e1a"


@pytest.fixture
def admin_user_id() -> str:
    """Admin user ID fixture."""
    return "4e53486c-cf57-477e-ba2a-cb02dc828e1b"


@pytest.fixture
def target_user_id() -> str:
    """Target user ID fixture."""
    return "5e53486c-cf57-477e-ba2a-cb02dc828e1c"


@pytest.fixture(autouse=True)
def fresh_chat_blocked_window():
    """``chat_blocked`` drops a repeat sent within a minute; each test starts
    with none sent, so one test's events never hide another's."""
    if (
        limit_tracking := sys.modules.get("backend.copilot.limit_tracking")
    ) is not None:
        limit_tracking.forget_recent_events()


@pytest.fixture
def chat_blocked_events(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """Every ``chat_blocked`` PostHog event the test sends, as
    ``{"distinct_id": ..., **properties}``. Other events are dropped, as they
    are with no PostHog key."""
    events: list[dict] = []

    def capture(distinct_id, event, properties=None, **_kwargs) -> bool:
        if event == "chat_blocked":
            events.append({"distinct_id": distinct_id, **(properties or {})})
        return True

    monkeypatch.setattr(posthog_client, "capture", capture)
    return events


class _SentryTransactionCapture(Transport):
    """Keeps the transactions a test's Sentry client would have sent."""

    def __init__(self) -> None:
        super().__init__()
        self.transactions: list[dict] = []

    def capture_envelope(self, envelope: Envelope) -> None:
        for item in envelope.items:
            if item.type == "transaction" and item.payload.json is not None:
                self.transactions.append(item.payload.json)


@pytest.fixture
def sentry_transactions() -> Iterator[list[dict]]:
    """A live Sentry client for the test, sampling as production does. Every
    transaction it finishes is appended, as sent, to the yielded list."""
    capture = _SentryTransactionCapture()
    client = sentry_sdk.Client(
        dsn="https://key@o1.ingest.us.sentry.io/1",
        transport=capture,
        traces_sampler=traces_sampler,
        default_integrations=False,
        auto_enabling_integrations=False,
        send_client_reports=False,
    )
    global_scope = sentry_sdk.get_global_scope()
    previous = global_scope.client
    global_scope.set_client(client)
    try:
        yield capture.transactions
    finally:
        global_scope.set_client(previous)
        client.close()


async def _create_user_with_loop_retry(user_data: dict) -> None:
    """Create a user, retrying once on a transient ``Event loop is closed``.

    See ``retry_once_on_closed_loop`` for why this guard exists and when it
    can be removed.

    Uncached on purpose: the cached lookup is shared through Redis for five
    minutes, so on a fresh database it can return a user without writing the row.
    """
    from backend.data.user import get_or_create_user_with_status
    from backend.util.test import retry_once_on_closed_loop

    await retry_once_on_closed_loop(lambda: get_or_create_user_with_status(user_data))


@pytest.fixture
async def setup_test_user(server, test_user_id):
    """Create test user in database before tests."""
    user_data = {
        "sub": test_user_id,
        "email": "test@example.com",
        "user_metadata": {"name": "Test User"},
    }
    await _create_user_with_loop_retry(user_data)
    return test_user_id


@pytest.fixture
async def setup_admin_user(server, admin_user_id):
    """Create admin user in database before tests."""
    user_data = {
        "sub": admin_user_id,
        "email": "test-admin@example.com",
        "user_metadata": {"name": "Test Admin"},
    }
    await _create_user_with_loop_retry(user_data)
    return admin_user_id


@asynccontextmanager
async def _track_test_graphs(server):
    """Delete the graphs and store listings that tests created through the test
    server, at the end of the session, so they don't pile up in the test DB."""
    created_graphs: list[tuple[str, str]] = []
    created_listing_ids: list[str] = []
    agent_server = server.agent_server
    original_create_graph = agent_server.test_create_graph
    original_create_store_listing = agent_server.test_create_store_listing

    async def create_graph_wrapper(*args, **kwargs):
        created_graph = await original_create_graph(*args, **kwargs)
        # Callers pass user_id both positionally and by keyword.
        call = inspect.signature(original_create_graph).bind(*args, **kwargs)
        user_id = call.arguments["user_id"]
        created_graphs.extend(
            (graph.id, user_id) for graph in [created_graph, *created_graph.sub_graphs]
        )
        return created_graph

    async def create_store_listing_wrapper(*args, **kwargs):
        from fastapi.responses import JSONResponse

        store_listing = await original_create_store_listing(*args, **kwargs)
        if not isinstance(store_listing, JSONResponse):
            created_listing_ids.append(store_listing.listing_id)
        return store_listing

    try:
        agent_server.test_create_graph = create_graph_wrapper
        agent_server.test_create_store_listing = create_store_listing_wrapper
        yield  # This runs the test function
    finally:
        agent_server.test_create_graph = original_create_graph
        agent_server.test_create_store_listing = original_create_store_listing
        await _delete_test_graphs(agent_server, created_graphs, created_listing_ids)


async def _delete_test_graphs(
    agent_server, created_graphs: list[tuple[str, str]], listing_ids: list[str]
) -> None:
    from prisma.models import (
        AgentGraph,
        AgentGraphExecution,
        AgentNodeExecutionInputOutput,
        AgentPreset,
        LibraryAgent,
        StoreListing,
    )

    graph_ids = [graph_id for graph_id, _ in created_graphs]
    # The delete route refuses (409) while a store listing or another user's
    # library entry, preset or run references the graph, so those go first.
    # Deleting a listing cascades to its versions and their reviews; a
    # preset's saved inputs would only be orphaned, so they are deleted with
    # it. The owner's own library entries are left for the route to delete.
    await StoreListing.prisma().delete_many(where={"id": {"in": listing_ids}})
    for graph_id, user_id in created_graphs:
        others: dict = {"agentGraphId": graph_id, "userId": {"not": user_id}}
        await LibraryAgent.prisma().delete_many(where=others)
        await AgentGraphExecution.prisma().delete_many(where=others)
    presets = await AgentPreset.prisma().find_many(
        where={"agentGraphId": {"in": graph_ids}}
    )
    preset_ids = [preset.id for preset in presets]
    await AgentNodeExecutionInputOutput.prisma().delete_many(
        where={"agentPresetId": {"in": preset_ids}}
    )
    await AgentPreset.prisma().delete_many(where={"id": {"in": preset_ids}})
    for graph_id, user_id in created_graphs:
        await agent_server.test_delete_graph(graph_id, user_id)

    remaining = await AgentGraph.prisma().find_many(where={"id": {"in": graph_ids}})
    leftover = sorted({graph.id for graph in remaining})
    assert not leftover, f"Test graphs were not deleted: {leftover}"


@pytest.fixture(
    params=[
        "!!timestamp x",
        "!!bool maybe",
        "!!int ''",
        "!!float ''",
        "!!int '-'",
        r'"\UFFFFFFFF"',
    ]
)
def malformed_yaml_scalar(request: pytest.FixtureRequest) -> str:
    return request.param
