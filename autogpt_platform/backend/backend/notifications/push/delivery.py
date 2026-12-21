"""Where a phone push goes while the person is using the web app.

A finished reply shows on the web app, so it skips the phone. Something that
waits on the person (a question, an approval) still reaches the phone, but
only once it has waited NEEDS_YOU_DELAY with no answer.
"""

from asyncio import sleep
from collections.abc import Awaitable, Callable
from datetime import timedelta

from backend.notifications.push.expo_sender import send_to_user
from backend.notifications.push.models import PushMessage
from backend.notifications.push.web_presence import is_active_on_web

NEEDS_YOU_DELAY = timedelta(minutes=3)

# Rebuilds the push after the wait from what is true then, or None when the
# request no longer waits or the person turned its expert off meanwhile.
Refresh = Callable[[], Awaitable[PushMessage | None]]


async def deliver_finished(user_id: str, message: PushMessage) -> None:
    """Ring the phone for a finished reply unless the web app is in use."""
    if await is_active_on_web(user_id):
        return
    await send_to_user(user_id, message)


async def deliver_needs_you(
    user_id: str, message: PushMessage, refresh: Refresh
) -> None:
    """Ring the phone for something waiting on the person: at once, or, while
    the web app is in use, after NEEDS_YOU_DELAY with what `refresh` builds
    then, and not at all when it builds nothing.

    The wait lives in the caller's fire-and-forget task, so a restart in
    those minutes drops this push; the web app already showed the request.
    """
    if await is_active_on_web(user_id):
        await sleep(NEEDS_YOU_DELAY.total_seconds())
        later = await refresh()
        if later is None:
            return
        message = later
    await send_to_user(user_id, message)
