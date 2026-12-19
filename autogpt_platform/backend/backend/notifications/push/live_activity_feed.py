"""One running turn's steps, pushed to the Live Activities that follow its
chat, at most once per ``MIN_INTERVAL_SECONDS``.

Apple budgets Live Activity updates, so changes inside the interval fold into
the next push, which carries the latest state. The turn's last state is not
sent from here: ``live_activity_push.finish_live_activities`` always sends it
when the turn ends.
"""

import asyncio
import logging
import time
from asyncio import sleep
from collections.abc import Callable

from backend.copilot.response_model import StreamBaseResponse
from backend.data.mobile_live_activity import LiveActivityDTO
from backend.notifications.push.apns_sender import ApnsCredentials, apns_credentials
from backend.notifications.push.live_activity_content import (
    ActivityContent,
    StepTracker,
)
from backend.notifications.push.live_activity_push import (
    UNFOLLOWED_TURNS,
    push_content,
)
from backend.util.clients import get_database_manager_async_client

logger = logging.getLogger(__name__)

MIN_INTERVAL_SECONDS = 5.0
# A phone sends its token a moment after the message; until a lookup finds
# one, look again this often, and only this long into the turn.
LOOKUP_RETRY_SECONDS = 10.0
LOOKUP_WINDOW_SECONDS = 120.0


class LiveActivityFeed:
    def __init__(
        self,
        credentials: ApnsCredentials,
        user_id: str,
        session_id: str,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._credentials = credentials
        self._user_id = user_id
        self._session_id = session_id
        self._clock = clock
        self._tracker = StepTracker()
        self._sent = ActivityContent()
        self._started_at = clock()
        self._last_push_at: float | None = None
        self._followed = False
        self._stopped_looking = False
        self._task: asyncio.Task | None = None

    @classmethod
    def for_turn(
        cls, user_id: str | None, session_id: str, turn_origin: str | None
    ) -> "LiveActivityFeed | None":
        """A feed for a turn someone may follow, or None when nobody can."""
        if not user_id or turn_origin in UNFOLLOWED_TURNS:
            return None
        credentials = apns_credentials()
        if credentials is None:
            return None
        return cls(credentials, user_id, session_id)

    def observe(self, chunk: StreamBaseResponse) -> None:
        """Never raises: a lock screen must not fail the turn it follows."""
        try:
            if not self._tracker.observe(chunk):
                return
            if self._task is None or self._task.done():
                self._task = asyncio.create_task(self._run())
        except Exception:
            logger.exception(f"Live Activity step failed for {self._session_id}")

    async def aclose(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()

    async def _run(self) -> None:
        try:
            while self._tracker.content != self._sent:
                if self._last_push_at is not None:
                    wait = self._last_push_at + MIN_INTERVAL_SECONDS - self._clock()
                    if wait > 0:
                        await sleep(wait)
                activities = await self._activities()
                if activities is None:
                    self._sent = self._tracker.content
                    return
                if not activities:
                    # The phone's token is on its way: the step stays pending
                    # and goes once it lands, even if no other step follows.
                    await sleep(LOOKUP_RETRY_SECONDS)
                    continue
                content = self._tracker.content
                self._last_push_at = self._clock()
                outcome = await push_content(
                    self._credentials, self._user_id, activities, content, "update"
                )
                # When Apple could take none of them just now, the step stays
                # pending and goes again once the interval has passed.
                if outcome.delivered or not outcome.busy:
                    self._sent = content
        except Exception:
            logger.exception(f"Live Activity update failed for {self._session_id}")

    async def _activities(self) -> list[LiveActivityDTO] | None:
        """The activities to push to: empty while one may still register,
        None once none will, after which nothing is looked up again."""
        if self._stopped_looking:
            return None
        db = get_database_manager_async_client()
        activities = await db.get_live_activities(self._user_id, self._session_id)
        if activities:
            self._followed = True
            return activities
        # Followed until now and ended since, or never registered in time.
        if self._followed or self._clock() - self._started_at > LOOKUP_WINDOW_SECONDS:
            self._stopped_looking = True
            return None
        return []
