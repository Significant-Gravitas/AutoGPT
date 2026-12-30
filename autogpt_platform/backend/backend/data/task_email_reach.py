"""Whether Otto's task email can reach a person, for the chat's task card to
promise it only when it can (``GET /api/tasks/chat/{session_id}``).

The notification service drops a task email it was handed when the server's
``enable_user_notifications`` is off, the account has no address or the
address is not proven or has bounced, the Alerts switch is off, the account
is outside the product mail audience, its daily limit is zero or used up, or
the address is a preview one, and it sends no email at all when Postmark is
not configured (``notifications._process_user_notification``,
``EmailSender._send``). This asks the same functions, from one read of the
account, for every one of those that can be known before an email exists.

It runs in the REST server and reads that process's settings, so the REST
server needs the same ``ENABLE_USER_NOTIFICATIONS``,
``USER_NOTIFICATIONS_AUDIENCE`` and ``USER_NOTIFICATIONS_ALLOWLIST`` as the
notification service, and outside hosted production its Postmark token.
"""

import logging
from datetime import datetime

from prisma.enums import NotificationType
from prisma.models import User

from backend.data.product_mail_audience import (
    is_product_mail_recipient,
    product_mail_standing,
)
from backend.data.user import email_verification_of, preference_from_user
from backend.notifications.email import is_preview_address, sends_email
from backend.notifications.preferences import wants_notification
from backend.util.settings import Settings

logger = logging.getLogger(__name__)
settings = Settings()


async def task_email_reachable(user_id: str, now: datetime) -> bool:
    """True only when every gate on the task email's send path that can be
    known in advance passes for this account as of *now*.

    The daily cap counts the day's sends as they go, so a limit above zero
    can still be used up by the time the email is due; the email waits
    while the person writes in a chat; and a task that turns Stuck is not
    emailed at all. None of these can be known in advance.
    Never raises: a read that fails answers False, so the card never
    promises an email that may not come."""
    if not settings.config.enable_user_notifications or not sends_email():
        return False
    try:
        user = await User.prisma().find_unique(
            where={"id": user_id}, include={"subscriptionTrial": True}
        )
        if user is None:
            return False
        preference = preference_from_user(user)
        if (
            not preference.email
            or is_preview_address(preference.email)
            or not wants_notification(preference, NotificationType.TASK_UPDATE)
            or preference.daily_limit <= 0
            or not is_product_mail_recipient(product_mail_standing(user), now)
        ):
            return False
        # Last: the proof of the address is a cached lookup of the auth
        # identity, and only an account that passed the rest needs it.
        return await email_verification_of(user)
    except Exception:
        logger.warning(
            f"Could not tell whether the task email reaches user {user_id}",
            exc_info=True,
        )
        return False
