"""Tests for the connected-or-RPC database accessor helpers."""

from unittest.mock import MagicMock, patch

from backend.api.features.orgs import db as orgs_module
from backend.data import bot_installs as bot_installs_module
from backend.data import db_accessors
from backend.data import dream_pass as dream_pass_module
from backend.data import experiments as experiments_module
from backend.data import expert_tasks as expert_tasks_module
from backend.data.db_manager import DatabaseManagerAsyncClient
from backend.notifications import review_alerts as review_alerts_module


def test_orgs_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.orgs_db() is orgs_module


def test_orgs_db_falls_back_to_database_manager_client():
    # Services without their own Prisma connection (PlatformLinkingManager)
    # must route through the DatabaseManager's centralized pool.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ),
    ):
        assert db_accessors.orgs_db() is client


def test_bot_installs_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.bot_installs_db() is bot_installs_module


def test_bot_installs_db_falls_back_to_database_manager_client():
    # The copilot-bot bridge pod has no Prisma connection — Slack's
    # per-workspace token lookups must route through the DatabaseManager.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ),
    ):
        assert db_accessors.bot_installs_db() is client


def test_dream_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.dream_db() is dream_pass_module


def test_dream_db_falls_back_to_a_non_retrying_database_manager_client():
    # The scheduler (sync passes) and the batch executor (batch callbacks)
    # keep no Prisma connection, so the dream store's writes cross the RPC.
    # The store bounds each write itself; client retries would only keep
    # going on a request the store has already given up on.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ) as get_client,
    ):
        assert db_accessors.dream_db() is client
    get_client.assert_called_once_with(should_retry=False)


def test_experiments_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.experiments_db() is experiments_module


def test_experiments_db_falls_back_to_a_non_retrying_database_manager_client():
    # The copilot executor reads a user's tasks test arm before every task
    # hook; a database manager that is down answers "off" at once rather than
    # holding a turn for its retries.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ) as get_client,
    ):
        assert db_accessors.experiments_db() is client
    get_client.assert_called_once_with(should_retry=False)


def test_expert_tasks_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.expert_tasks_db() is expert_tasks_module


def test_expert_tasks_db_falls_back_to_a_non_retrying_database_manager_client():
    # The task keeper runs in the copilot executor after each turn; it must
    # never hold a turn while a database manager without these routes retries.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ) as get_client,
    ):
        assert db_accessors.expert_tasks_db() is client
    get_client.assert_called_once_with(should_retry=False)


def test_the_task_module_serves_every_task_function_the_client_does():
    """Connected or not, callers write ``expert_tasks_db().<name>(...)``."""
    for name in (
        "link_task",
        "update_task_link_state",
        "list_task_links",
        "find_task_by_link",
        "update_expert_task",
    ):
        assert hasattr(expert_tasks_module, name)
        assert hasattr(DatabaseManagerAsyncClient, name)


def test_review_alerts_db_uses_direct_module_when_connected():
    with patch("backend.data.db_accessors.db.is_connected", return_value=True):
        assert db_accessors.review_alerts_db() is review_alerts_module


def test_review_alerts_db_falls_back_to_a_non_retrying_database_manager_client():
    # The task keeper settles a chat's review alert from the copilot
    # executor, which has no Prisma; the alert engine settles it on its next
    # pass anyway, so one attempt is enough.
    client = MagicMock()
    with (
        patch("backend.data.db_accessors.db.is_connected", return_value=False),
        patch(
            "backend.util.clients.get_database_manager_async_client",
            return_value=client,
        ) as get_client,
    ):
        assert db_accessors.review_alerts_db() is client
    get_client.assert_called_once_with(should_retry=False)
    assert hasattr(review_alerts_module, "sync_chat_review_alert")
    assert hasattr(DatabaseManagerAsyncClient, "sync_chat_review_alert")
