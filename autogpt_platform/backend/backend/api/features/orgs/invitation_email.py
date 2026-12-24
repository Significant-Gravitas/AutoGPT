"""Email an organization invitation's link to the address it was sent to.

Sent once the invitation is saved, on create and on every resend, which mints
a new token so the earlier email's link stops working. A failed send never
undoes the invitation: the inviter is told, and can copy the link instead.
The inviter waits on the send, so it gives up after a few seconds rather than
the notification service's usual minutes.
"""

import asyncio
import logging

from prisma.models import OrgInvitation

from backend.data.db import prisma
from backend.notifications.email import ORG_INVITATION_EMAIL_TAG
from backend.notifications.org_invitation import (
    OrgInvitationEmail,
    render_org_invitation_email,
)
from backend.notifications.renderer import RenderedEmail
from backend.util.clients import get_quick_notification_manager_client
from backend.util.exceptions import EmailUndeliverableError
from backend.util.settings import Settings

logger = logging.getLogger(__name__)
settings = Settings()

JOIN_PATH = "/org/invite/"


def invitation_join_url(token: str) -> str | None:
    """The page an invitation's link opens, or None when this server doesn't
    know where its frontend is."""
    base = settings.config.frontend_base_url.rstrip("/")
    if not base:
        return None
    return f"{base}{JOIN_PATH}{token}"


async def send_invitation_email(
    invitation: OrgInvitation, join_url: str | None, ttl_days: int
) -> bool:
    """Email *invitation*'s link, *join_url*, to its address. True once the
    mailer took it; False when it couldn't be sent, or there is no link
    because this server doesn't know where its frontend is. Never raises,
    and never logs the address."""
    if join_url is None:
        logger.warning(
            f"Invitation {invitation.id} not emailed: FRONTEND_BASE_URL is not set"
        )
        return False
    try:
        email = await _render(invitation, join_url, ttl_days)
        await asyncio.to_thread(
            get_quick_notification_manager_client().send_email_or_raise,
            invitation.email,
            email.subject,
            email.html,
            email.text,
            tag=ORG_INVITATION_EMAIL_TAG,
        )
    except EmailUndeliverableError:
        logger.warning(
            f"Invitation {invitation.id} not emailed: the mail provider won't "
            "deliver to its address"
        )
        return False
    except Exception as e:
        # The type alone: a mailer's message can name the address.
        logger.warning(f"Invitation {invitation.id} not emailed: {type(e).__name__}")
        return False
    logger.info(f"Emailed invitation {invitation.id}")
    return True


async def _render(
    invitation: OrgInvitation, join_url: str, ttl_days: int
) -> RenderedEmail:
    org = await prisma.organization.find_unique(where={"id": invitation.orgId})
    inviter = await prisma.user.find_unique(where={"id": invitation.invitedByUserId})
    return render_org_invitation_email(
        OrgInvitationEmail(
            recipient=invitation.email,
            org_name=org.name if org is not None else "an organization",
            inviter_name=inviter.name if inviter is not None else None,
            inviter_email=inviter.email if inviter is not None else None,
            join_url=join_url,
            is_admin=invitation.isAdmin,
            is_billing_manager=invitation.isBillingManager,
            expires_in_days=ttl_days,
        )
    )
