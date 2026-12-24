"""Local conftest for copilot/tools tests.

Overrides the session-scoped `server` fixture from
backend/conftest.py so that integration tests in this directory do not trigger
the full SpinTestServer startup (which requires Postgres + RabbitMQ).
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def server():  # type: ignore[override]
    """No-op server stub — tools tests don't need the full backend."""
    return None


@pytest.fixture(autouse=True)
def stub_user_lookup_in_helpers(monkeypatch):
    """Stub the ``user_db()`` accessor ONLY for the helpers.py-local binding.

    ``execute_block`` reads the user record via ``user_db().get_user_by_id``
    to plumb ``user_timezone`` into ``ExecutionContext``. ``user_db`` is the
    connection-aware accessor from ``db_accessors`` (a callable returning the
    direct module or the DatabaseManager RPC client). The existing tests don't
    need a real DB for that.

    ⚠️ We must patch the ``user_db`` name on the helpers module itself,
    NOT ``helpers.user_db().get_user_by_id`` — patching through the returned
    client would mutate the shared accessor target globally, which leaks into
    unrelated callers (e.g. ``rate_limit``'s ``user_db().get_user_by_id`` in
    ``run_agent_test``) and clobbers their real-DB test users with our
    MagicMock.
    """
    user = MagicMock()
    user.timezone = "UTC"
    client = MagicMock()
    client.get_user_by_id = AsyncMock(return_value=user)
    stub = MagicMock(return_value=client)
    monkeypatch.setattr("backend.copilot.tools.helpers.user_db", stub)


@pytest.fixture(autouse=True)
def stub_live_resource_access(monkeypatch):
    """A tool checks its user's live access to the session's workspace, a read
    of the membership tables; here every call may act."""
    scope_db = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    monkeypatch.setattr("backend.copilot.tools.base.credit_db", lambda: scope_db)


@pytest.fixture(autouse=True)
def stub_expert_chat_lookup(monkeypatch):
    """``has_chat_with`` lists the user's chats with an expert to tell a first
    turn from a later one. Without a connected Prisma client that read is the
    DatabaseManager RPC client, whose retries would stall every hire and
    delegation test; by default the expert has no chat yet. Tests that need
    one patch ``expert_delegation.chat_db`` themselves; the fixture's value is the
    stub, for tests that count the reads."""
    chats = MagicMock()
    chats.get_user_chat_sessions = AsyncMock(return_value=[])
    monkeypatch.setattr(
        "backend.copilot.tools.expert_delegation.chat_db", lambda: chats
    )
    return chats


@pytest.fixture(autouse=True)
def stub_background_task_store(monkeypatch):
    """``get_sub_session_result`` asks the background-task store whether a sub
    is a background child. Without a connected Prisma client that accessor is
    the DatabaseManager RPC client, whose connection retries would stall every
    sub-session test; the real-database handoff suite covers the store."""
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.background_task_db",
        lambda: MagicMock(background_child_result=AsyncMock(return_value=None)),
    )


@pytest.fixture(autouse=True)
def stub_learning_registry(monkeypatch):
    """Route the skill registry's learning hooks to an in-memory store.

    ``store_user_skill`` appends a version and ``list_all_skills`` /
    ``read_skill`` consult the learning registry through the
    ``skill_versions_db()`` accessor. Without a connected Prisma client that
    accessor is the DatabaseManager RPC client, whose connection retries
    would make every registry test crawl. Tests that need the store can
    request ``fake_learning_store``.
    """
    from backend.copilot.learning._fake_store import FakeLearningStore

    store = FakeLearningStore()
    seen: dict[str, str] = {}

    async def mark_seen(session_id, revision):
        seen[session_id] = revision

    monkeypatch.setattr(
        "backend.copilot.tools.skills.read_seen_index_revision",
        AsyncMock(side_effect=lambda session_id: seen.get(session_id)),
    )
    monkeypatch.setattr(
        "backend.copilot.tools.skills.mark_index_revision_seen", mark_seen
    )
    for target in (
        "backend.copilot.learning.content_approvals.skill_versions_db",
        "backend.copilot.learning.retrieval.skill_versions_db",
        "backend.copilot.learning.retrieval.skill_use_db",
        "backend.copilot.learning.history.skill_versions_db",
        "backend.copilot.learning.history.skill_publication_db",
        "backend.copilot.tools.skills.skill_versions_db",
        "backend.copilot.tools.skills.skill_deletion_db",
        # Resolves the organization a user's or expert's skills live in.
        "backend.copilot.tools.skills.skill_learning_db",
        "backend.copilot.learning.retrieval.skill_learning_db",
    ):
        monkeypatch.setattr(target, lambda: store)
    return store


@pytest.fixture
def fake_learning_store(stub_learning_registry):
    return stub_learning_registry


@pytest.fixture(autouse=True)
def login_chain_unchanged(request):
    """Sandbox doubles hold no login files; tests of that check opt out."""
    if request.node.get_closest_marker("real_login_chain"):
        yield
        return
    unchanged = AsyncMock(return_value={})
    with (
        patch("backend.util.sandbox_login.changed_login_files", unchanged),
        patch("backend.copilot.tools.bash_exec.changed_login_files", unchanged),
        patch("backend.copilot.tools.e2b_sandbox.take_baseline", AsyncMock()),
    ):
        yield


@pytest.fixture(autouse=True)
def memory_storage_boundary(monkeypatch):
    store = MagicMock()
    store.get_personal_memory_organization = AsyncMock(return_value="org-1")
    monkeypatch.setattr(
        "backend.copilot.graphiti.scope_resolution.memory_db", lambda: store
    )
