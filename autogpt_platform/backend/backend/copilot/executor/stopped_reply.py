"""Marks a reply that a Stop ended, where its engine didn't.

The SDK engine saves the "Task stopped" marker only when the Stop cancels one of
its waits. One that lands between two events just closes it, as for any reader
that goes away. The baseline engine saves what it has and never a marker. The
executor knows it was a Stop, so it adds the marker once the engine is done.

A tool call the Stop left open stays open. An empty result would read as one the
tool gave, while an open call can still be told apart: a request to a model says
it was interrupted (``session_cleanup.with_paired_tool_results``).
"""

import logging

from backend.copilot.markers import append_error_marker, has_trailing_marker
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    ChatSession,
    extend_saved_session,
)
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamFinish,
    StreamStart,
)
from backend.copilot.stream_registry import CANCELLED_MESSAGE, get_session
from backend.data.acting_for import acting_for
from backend.data.db_accessors import chat_db

logger = logging.getLogger(__name__)


class StoppedReply:
    """Watches one reply's events, to tell a stopped one from a finished one.

    *session* has to share its list of messages with the engine's: what the
    engine added there, with the sequence its save gave it, is what the turn read
    (``_ends_on_a_newer_message``).
    """

    def __init__(self, session: ChatSession, turn_id: str) -> None:
        self._session = session
        self._turn_id = turn_id
        self._finished = False
        # The marker step ran but could not look at the saved reply.
        self._missed = False
        # An attempt looked at it: the marker is saved, or none is owed.
        self._seen = False

    def observe(self, event: StreamBaseResponse) -> None:
        if isinstance(event, StreamStart):
            self._finished = False
        elif isinstance(event, StreamFinish):
            self._finished = True

    async def save_marker(self) -> None:
        """Mark the saved reply as stopped, unless it finished or already ends
        on a marker. Never raises: the turn still has to end, and a reply left
        unmarked only looks finished. Refused, like the engine's own writes,
        once the user's access to the workspace is gone."""
        if self._finished:
            return
        chat = self._session
        try:
            with acting_for(
                chat.user_id, chat.organization_id, chat.team_id, "execute"
            ):
                written = await extend_saved_session(chat.session_id, self._add_marker)
            # Overlapping retries can end in any order: one that missed the
            # lock after another looked must not report the marker owed.
            self._seen = self._seen or written is not False
            self._missed = not self._seen
        except Exception as e:
            self._missed = not self._seen
            logger.warning(
                f"Failed to mark the reply in {chat.session_id} as stopped: {e}"
            )

    @property
    def marker_missed(self) -> bool:
        """The marker is still owed: its step could not look at the reply."""
        return self._missed

    async def retry_missed_marker(self) -> None:
        """Try the marker again after a save that may have held the chat's
        lock through the first attempt. A reader told the turn is saved must
        not find it unmarked."""
        if self._missed:
            await self.save_marker()

    async def _add_marker(self, saved: ChatSession) -> None:
        if has_trailing_marker(saved):
            return
        # Past the worker's grace for a Stop the chat's next turn can start
        # before this one is cleaned up, and the last rows are then its own.
        # A send that fails to start takes its own turn out of the registry again,
        # which leaves the chat without any.
        turn = await get_session(saved.session_id)
        if turn is None or turn.turn_id != self._turn_id:
            return
        # A send takes the chat before it saves its message, and registers its
        # turn only after that. The stopped turn's own hold on the chat reads the
        # same until it is released, a moment after its status changes: nothing is
        # added then either. A turn without a user never took the chat, which is
        # idle.
        if turn.status != "running":
            status = await chat_db().get_chat_session_status(saved.session_id)
            if status != CHAT_STATUS_IDLE:
                return
        if self._ends_on_a_newer_message(saved):
            return
        append_error_marker(saved, CANCELLED_MESSAGE, retryable=False)

    def _ends_on_a_newer_message(self, saved: ChatSession) -> bool:
        """Whether *saved* ends on a user message this turn never read: one whose
        send was refused before it registered a turn left the chat idle again.
        The turn's own session holds its message and each follow-up it read."""
        last = saved.messages[-1] if saved.messages else None
        if last is None or last.role != "user":
            return False
        return last.sequence not in {row.sequence for row in self._session.messages}
