"""Owner-bound, encrypted links for E2B desktop streams.

A desktop's live URL carries its VNC password, so anyone holding the URL
controls the desktop and every login in it.  The URL therefore never leaves
the backend: callers get a link to ``/api/desktop-preview`` carrying an
encrypted, owner-bound, expiring token, and the endpoint redirects the owner
to the real URL with ``Cache-Control: no-store``.  A chat message, a share
link or a copied card holds the token, never the credential.

A link also names the stream it was issued for.  The turn-end pause stops
that stream, yet a request to its URL would still wake the paused box
through E2B, outside the backend: no stream, no proxy login, nothing to
show.  So a link whose stream is no longer the owner's current one is not
redirected (``stream_is_current``).
"""

import hmac
import logging
from typing import Literal, Optional
from urllib.parse import urlencode

from cryptography.fernet import InvalidToken
from pydantic import BaseModel, ValidationError

from backend.data.redis_client import get_redis_async
from backend.util.encryption import JSONCryptor

logger = logging.getLogger(__name__)

# The token is bound to the owner and only redeemable with the owner's
# session, so its lifetime is about how long a stored chat card keeps
# working, not about limiting exposure of the credential behind it.
PREVIEW_LINK_TTL = 86400


class DesktopPreview(BaseModel):
    purpose: Literal["e2b-desktop-preview"]
    user_id: str
    url: str
    # Where the owner's current stream password is kept, and the one this
    # link's stream started under (the encrypted token already carries it in
    # *url*).  None on legacy links, which ``stream_is_current`` takes as current.
    stream_key: Optional[str] = None
    stream_password: Optional[str] = None
    # The chat, where it is with an expert a team owns: whoever redeems the link
    # has to be able to go on with it still.
    team_chat: Optional[str] = None
    # Its expert: the chat's id can be another chat's by then.
    teams_expert: Optional[str] = None


def create_preview_link(
    user_id: str,
    live_url: str,
    *,
    stream_key: Optional[str] = None,
    password: Optional[str] = None,
    team_chat: Optional[str] = None,
    teams_expert: Optional[str] = None,
) -> str:
    """An owner-bound link to *live_url* that discloses nothing about it.

    Origin-relative: the owner redeems it on whatever origin they are on, so
    a preview deployment, a custom domain or a plain-http local stack still
    sends the session cookie, and the link never leaks the platform's host.
    """
    if not user_id:
        raise ValueError("Live view requires an authenticated user")
    token = JSONCryptor().encrypt(
        DesktopPreview(
            purpose="e2b-desktop-preview",
            user_id=user_id,
            url=live_url,
            stream_key=stream_key,
            stream_password=password or None,
            team_chat=team_chat,
            teams_expert=teams_expert,
        ).model_dump()
    )
    return f"/api/proxy/api/desktop-preview?{urlencode({'token': token})}"


def resolve_preview_link(user_id: str, token: str) -> DesktopPreview | None:
    """The preview behind *token*, only for the user it was issued to."""
    try:
        data = JSONCryptor().fernet.decrypt(token.encode(), ttl=PREVIEW_LINK_TTL)
        preview = DesktopPreview.model_validate_json(data)
    except (InvalidToken, ValidationError):
        return None
    if not user_id or preview.user_id != user_id:
        return None
    return preview


async def stream_is_current(preview: DesktopPreview) -> bool:
    """Whether *preview*'s stream is still the one its box serves.

    The owner's stream password is dropped or blanked when the stream stops
    and expires with the box's running time, so any other value means the
    stream behind this link is gone.  A link from before streams were named
    cannot tell, and is taken as current.  When Redis cannot be read the
    stream is taken as gone: the viewer is told so instead of seeing an error.
    """
    if preview.stream_key is None or preview.stream_password is None:
        return True
    try:
        redis = await get_redis_async()
        raw = await redis.get(preview.stream_key)
    except Exception:
        logger.warning("Could not read the desktop stream state", exc_info=True)
        return False
    current = raw.decode() if isinstance(raw, bytes) else raw
    if not current:
        return False
    return hmac.compare_digest(current.encode(), preview.stream_password.encode())
