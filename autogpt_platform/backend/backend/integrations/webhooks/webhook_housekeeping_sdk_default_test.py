"""Webhook housekeeping still loads a refused SDK default credential.

A webhook registered on a ``<provider>-default`` key before it was refused must
still be pinged, pruned and deregistered with that key. Each housekeeping path
runs against the real ``IntegrationCredentialsManager.get``, so dropping its
``allow_sdk_default=True`` makes the refusal fire and these tests fail.
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from autogpt_libs.auth.models import RequestContext
from prisma.enums import SubscriptionTier
from pydantic import SecretStr

from backend.api.features.integrations.router import (
    _cleanup_orphaned_webhook_for_graph,
    webhook_ping,
)
from backend.api.features.library.triggers import _prune_dangling_webhook
from backend.data.integrations import unlink_webhook_from_graph
from backend.data.model import APIKeyCredentials
from backend.data.pro_activation import UsageActivationState
from backend.integrations.credentials_store import IntegrationCredentialsStore
from backend.integrations.creds_manager import IntegrationCredentialsManager

USER_ID = "user-a"
# The request of the ping: the caller's personal scope, as the webhook's.
CONTEXT = RequestContext(
    user_id=USER_ID,
    org_id=None,
    team_id=None,
    is_org_owner=True,
    is_org_admin=True,
    is_org_billing_manager=False,
    is_team_admin=False,
    is_team_billing_manager=False,
    seat_status="ACTIVE",
)
REFUSED = APIKeyCredentials(
    id="linear-default",
    provider="linear",
    api_key=SecretStr("platform-key"),
    title="Linear API Key",
)


@pytest.fixture(autouse=True)
def store():
    with patch.object(
        IntegrationCredentialsStore,
        "get_creds_by_id",
        AsyncMock(
            side_effect=lambda _user, cid: REFUSED if cid == REFUSED.id else None
        ),
    ):
        yield


def _webhook(**fields) -> MagicMock:
    webhook = MagicMock(
        id="wh-1",
        user_id=USER_ID,
        provider="linear",
        credentials_id=REFUSED.id,
        organization_id=None,
        team_id=None,
        triggered_nodes=[],
        triggered_presets=[],
    )
    for key, value in fields.items():
        setattr(webhook, key, value)
    return webhook


def _webhook_manager() -> MagicMock:
    manager = MagicMock()
    manager.prune_webhook_if_dangling = AsyncMock(return_value=True)
    manager.trigger_ping = AsyncMock()
    return manager


def _pruned_with(manager: MagicMock) -> object:
    manager.prune_webhook_if_dangling.assert_awaited_once()
    return manager.prune_webhook_if_dangling.await_args.args[2]


def _held_lock(key: object) -> MagicMock:
    lock = MagicMock()
    lock.name = str(key)
    lock.timeout = 60
    lock.locked = AsyncMock(return_value=True)
    lock.owned = AsyncMock(return_value=True)
    lock.release = AsyncMock()
    return lock


def _redis_free_credential_locks():
    """The credential lease the pruning helper takes, without Redis."""
    mutex = MagicMock()
    mutex.acquire = AsyncMock(
        side_effect=lambda key, blocking_timeout=None: _held_lock(key)
    )
    return patch.object(
        IntegrationCredentialsManager, "locks", AsyncMock(return_value=mutex)
    )


@pytest.mark.asyncio
async def test_unlinking_a_graph_prunes_with_the_stored_key():
    # Pruning goes through prune_webhook_with_credential_lease, which leases
    # the key through the real IntegrationCredentialsManager.get.
    path = "backend.data.integrations"
    manager = _webhook_manager()
    no_rows = MagicMock(find_many=AsyncMock(return_value=[]))
    owned_webhook = MagicMock(find_first=AsyncMock(return_value=MagicMock()))
    with (
        patch(f"{path}.IntegrationWebhook.prisma", return_value=owned_webhook),
        patch(f"{path}.AgentNode.prisma", return_value=no_rows),
        patch(f"{path}.AgentPreset.prisma", return_value=no_rows),
        patch(
            f"{path}.get_webhook",
            AsyncMock(return_value=_webhook(organization_id=None)),
        ),
        patch(
            "backend.integrations.webhooks.utils.get_webhook_manager",
            return_value=manager,
        ),
        _redis_free_credential_locks(),
    ):
        await unlink_webhook_from_graph("wh-1", "graph-1", USER_ID)

    assert _pruned_with(manager) == REFUSED


@pytest.mark.asyncio
async def test_deleting_a_trigger_preset_prunes_with_the_stored_key():
    path = "backend.api.features.library.triggers"
    manager = _webhook_manager()
    with (
        patch(f"{path}.get_webhook", AsyncMock(return_value=_webhook())),
        patch(
            "backend.integrations.webhooks.utils.get_webhook_manager",
            return_value=manager,
        ),
        _redis_free_credential_locks(),
    ):
        await _prune_dangling_webhook(USER_ID, "wh-1")

    assert _pruned_with(manager) == REFUSED


@pytest.mark.asyncio
async def test_ping_uses_the_stored_key():
    path = "backend.api.features.integrations.router"
    manager = _webhook_manager()
    with (
        patch(f"{path}.get_webhook", AsyncMock(return_value=_webhook())),
        # The plan check runs as it is: the webhook is in the caller's
        # personal scope, where their own plan decides, and it is active.
        patch(
            "backend.copilot.usage_activation.pro_activation_db",
            return_value=SimpleNamespace(
                get_usage_activation_state=AsyncMock(
                    return_value=UsageActivationState(
                        user_id=USER_ID, tier=SubscriptionTier.PRO, ready=True
                    )
                )
            ),
        ),
        patch(f"{path}.get_webhook_manager", return_value=manager),
        patch(f"{path}.wait_for_webhook_event", AsyncMock(return_value=True)),
        _redis_free_credential_locks(),
    ):
        assert (
            await webhook_ping(webhook_id="wh-1", user_id=USER_ID, ctx=CONTEXT) is True
        )

    manager.trigger_ping.assert_awaited_once()
    assert manager.trigger_ping.await_args.args[1] == REFUSED


@pytest.mark.asyncio
async def test_orphan_cleanup_prunes_with_the_stored_key():
    path = "backend.data.integrations"
    manager = _webhook_manager()
    no_rows = MagicMock(find_many=AsyncMock(return_value=[]))
    with (
        patch(f"{path}.AgentNode.prisma", return_value=no_rows),
        patch(f"{path}.AgentPreset.prisma", return_value=no_rows),
        patch(
            f"{path}.IntegrationWebhook.prisma",
            return_value=MagicMock(find_first=AsyncMock(return_value=_webhook())),
        ),
        patch(f"{path}.get_webhook", AsyncMock(return_value=_webhook())),
        patch(
            "backend.integrations.webhooks.utils.get_webhook_manager",
            return_value=manager,
        ),
        _redis_free_credential_locks(),
    ):
        await _cleanup_orphaned_webhook_for_graph("graph-1", USER_ID, "wh-1")

    assert _pruned_with(manager) == REFUSED
