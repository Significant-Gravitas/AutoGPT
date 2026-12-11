"""Emailing an invitation's link: once per call, tagged as an invitation, and
never failing the invitation when the mail can't go, or is slow to."""

import logging
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from backend.api.features.orgs import invitation_email
from backend.util import clients
from backend.util.exceptions import EmailUndeliverableError

FRONTEND = "https://platform.example.com"
JOIN_URL = f"{FRONTEND}/org/invite/tok-123"


def _invitation(**overrides):
    invitation = MagicMock()
    invitation.id = "inv-1"
    invitation.token = "tok-123"
    invitation.email = "sam@example.com"
    invitation.orgId = "org-1"
    invitation.invitedByUserId = "user-owner"
    invitation.isAdmin = False
    invitation.isBillingManager = False
    invitation.expiresAt = datetime.now(timezone.utc) + timedelta(days=7)
    for key, value in overrides.items():
        setattr(invitation, key, value)
    return invitation


@pytest.fixture
def mailer(mocker):
    org, inviter = MagicMock(), MagicMock(email="jane@acme.test")
    org.name, inviter.name = "Acme Inc", "Jane Doe"
    prisma = MagicMock()
    prisma.organization.find_unique = AsyncMock(return_value=org)
    prisma.user.find_unique = AsyncMock(return_value=inviter)
    mocker.patch.object(invitation_email, "prisma", prisma)
    client = MagicMock()
    mocker.patch.object(
        invitation_email, "get_quick_notification_manager_client", lambda: client
    )
    return client.send_email_or_raise


def test_the_link_is_built_on_the_frontends_address(monkeypatch):
    monkeypatch.setattr(
        invitation_email.settings.config, "frontend_base_url", f"{FRONTEND}/"
    )

    assert invitation_email.invitation_join_url("tok-123") == JOIN_URL


def test_without_a_frontend_address_there_is_no_link(monkeypatch):
    monkeypatch.setattr(invitation_email.settings.config, "frontend_base_url", "")

    assert invitation_email.invitation_join_url("tok-123") is None


@pytest.mark.asyncio
async def test_it_emails_the_link_to_the_invitations_address_once(mailer):
    sent = await invitation_email.send_invitation_email(_invitation(), JOIN_URL, 7)

    assert sent is True
    mailer.assert_called_once()
    to, subject, html, text = mailer.call_args.args
    assert to == "sam@example.com"
    assert subject == "Jane Doe invited you to join Acme Inc on AutoGPT"
    assert JOIN_URL in text
    assert f'href="{JOIN_URL}"' in html
    assert mailer.call_args.kwargs == {"tag": "org_invitation"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        EmailUndeliverableError("refused"),
        RuntimeError("Postmark is not configured; cannot send email"),
        ConnectionError("notification service sam@example.com unreachable"),
        httpx.ReadTimeout("timed out waiting on sam@example.com"),
    ],
)
async def test_a_failed_send_is_reported_not_raised_and_the_address_not_logged(
    mailer, caplog, failure
):
    mailer.side_effect = failure

    with caplog.at_level(logging.INFO):
        sent = await invitation_email.send_invitation_email(_invitation(), JOIN_URL, 7)

    assert sent is False
    assert "inv-1" in caplog.text
    assert "sam@example.com" not in caplog.text


@pytest.mark.asyncio
async def test_without_a_link_nothing_is_sent(mailer):
    assert await invitation_email.send_invitation_email(_invitation(), None, 7) is False
    mailer.assert_not_called()


def test_the_inviter_waits_seconds_on_the_send_not_minutes():
    """Create and resend wait on the send, so its calls give up after a few
    seconds, well inside the RPC default, and the invitation then answers
    that the email didn't go."""
    client = clients.get_quick_notification_manager_client.__wrapped__()
    default = clients.get_notification_manager_client.__wrapped__()
    try:
        quick, usual = client.sync_client.timeout, default.sync_client.timeout
    finally:
        client.sync_client.close()
        default.sync_client.close()

    seconds = clients.QUICK_NOTIFICATION_CALL_TIMEOUT_SECONDS
    assert quick == httpx.Timeout(seconds)
    assert usual.read is not None and seconds < usual.read
