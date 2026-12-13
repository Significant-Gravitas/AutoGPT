"""A verdict email holds a lease on the workflow it is about and one on the
listing version while it is sent, and releases both once it is done."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import NotificationType

from backend.data import db_accessors
from backend.notifications import notifications as delivery
from backend.notifications.conftest import user_event
from backend.notifications.notifications import NotificationManager
from backend.util.testing import DroppedCancel


@pytest.fixture(scope="session")
def server() -> None:
    return None


@pytest.mark.asyncio
async def test_a_verdict_releases_its_leases_when_a_check_drops_the_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The email goes out while the listing version's lease is mid-check, and
    that check drops the cancel that stops it, as a service RPC opening a
    connection does. The delivery still ends and releases both leases. It used
    to hang there with both lease transactions open, the workflow and the
    listing version locked, until the consumer's five-minute limit cut it
    off."""
    monkeypatch.setattr(delivery.settings.config, "enable_user_notifications", True)
    monkeypatch.setattr(
        delivery,
        "agent_graph_attachment_lease",
        db_accessors.agent_graph_attachment_lease,
    )
    monkeypatch.setattr(
        delivery,
        "store_listing_version_delivery_lease",
        db_accessors.store_listing_version_delivery_lease,
    )
    version_check = DroppedCancel(armed=False)
    lease_db = MagicMock(
        acquire_agent_graph_attachment_lease=AsyncMock(return_value="workflow-lease"),
        acquire_store_listing_version_delivery_lease=AsyncMock(
            return_value="version-lease"
        ),
        is_agent_graph_attachment_lease_active=AsyncMock(return_value=True),
        is_store_listing_version_delivery_lease_active=version_check.call,
        release_agent_graph_attachment_lease=AsyncMock(return_value=True),
        release_store_listing_version_delivery_lease=AsyncMock(return_value=True),
    )
    manager = NotificationManager.__new__(NotificationManager)

    async def send(_event) -> bool:
        version_check.armed = True
        await version_check.in_flight.wait()
        return True

    with (
        patch.object(
            manager,
            "_parse_message",
            return_value=user_event(NotificationType.VERDICT),
        ),
        patch.object(manager, "_deliver_user_notification", send),
        patch.object(db_accessors, "credit_db", return_value=lease_db),
    ):
        assert await asyncio.wait_for(manager._process_user_notification("{}"), 10)

    assert version_check.dropped
    lease_db.release_store_listing_version_delivery_lease.assert_awaited_once_with(
        "version-lease"
    )
    lease_db.release_agent_graph_attachment_lease.assert_awaited_once_with(
        "workflow-lease"
    )
