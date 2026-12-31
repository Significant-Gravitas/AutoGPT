"""Who invited somebody, and where to, before they sign in: for whoever has the
invitation's link and knows the address it went to. Every other answer is one and the
same, so that it says nothing about the invitation or the address."""

import hashlib
import hmac

from pydantic import BaseModel, Field

from backend.api.utils.rate_limit import RateLimiter
from backend.data.db import prisma
from backend.util.exceptions import NotFoundError
from backend.util.sql import escape_like
from backend.util.text_limits import MAX_EMAIL_LENGTH

from .invitation_routes import invitation_expired, sender_label
from .rollout import org_collaboration_open_to_invited

NOT_OPENED = (
    "This invitation can't be opened with that address. Check the address, or ask for "
    "a new invitation."
)

# The limits are what keeps an address from being guessed, so they refuse what they
# can't count. Documented in docs/platform/rate-limits.md: change both together.
_tries_by_visitor = RateLimiter(
    "invitation:who:ip", max_requests=20, window_seconds=3600, refuses_uncounted=True
)
_tries_for_link = RateLimiter(
    "invitation:who:link", max_requests=5, window_seconds=3600, refuses_uncounted=True
)


class InvitedAddress(BaseModel):
    """Sent in the body, as an address in the URL would reach the access logs."""

    email: str = Field(max_length=MAX_EMAIL_LENGTH, repr=False)


class WhoInvited(BaseModel):
    org_name: str
    invited_by: str | None = Field(
        description="Their name, or else their address. Null once their account is gone."
    )


async def who_invited(token: str, email: str, visitor_ip: str) -> WhoInvited:
    """Raises:
    NotFoundError: the address isn't the invited one, or there is nothing to open.
    HTTPException: too many tries (429), or they can't be counted (503).
    """
    # Before anything is read, so that a refusal says nothing about the link either.
    # The visitor first: whoever is over their own limit uses up no link's tries.
    await _tries_by_visitor.check(visitor_ip)
    await _tries_for_link.check(hashlib.sha256(token.encode()).hexdigest())

    # All of it is read before anything is compared: the time it takes is the same for
    # the right address and a wrong one.
    invitation = await prisma.orginvitation.find_unique(
        # Postgres can't be asked for a NUL. Left out instead, it would open the link
        # without it, past that one's limit.
        where={"token": "" if "\x00" in token else token},
        include={"Org": {"include": {"Access": True}}},
    )
    invited = invitation.email if invitation else ""
    sender = await prisma.user.find_unique(
        where={"id": invitation.invitedByUserId if invitation else ""}
    )
    account = await prisma.user.find_first(
        where={"email": {"equals": escape_like(invited), "mode": "insensitive"}}
    )
    org = invitation.Org if invitation else None
    is_open = await org_collaboration_open_to_invited(
        account.id if account else None,
        org_is_on=org is not None
        and org.Access is not None
        and not org.isPersonal
        and org.archivedAt is None,
    )
    is_theirs = hmac.compare_digest(
        email.strip().lower().encode(), invited.lower().encode()
    )
    if (
        invitation is None
        or org is None
        or org.deletedAt is not None
        or invitation.acceptedAt is not None
        or invitation.revokedAt is not None
        or invitation_expired(invitation)
        or not is_open
        or not is_theirs
    ):
        raise NotFoundError(NOT_OPENED)
    return WhoInvited(org_name=org.name, invited_by=sender_label(sender))
