"""Finishes saving a reply that a Stop closed between two of its events.

A Stop that lands while the SDK engine waits cancels that wait, and the engine
saves the "Task stopped" marker, with a result for each open tool call. One that
lands between two events only closes the engine, which then saves what it has,
as for any reader that goes away. The executor knows it was a Stop, so it adds
what is missing once the engine is done.
"""

import logging

from backend.copilot.markers import append_error_marker, has_trailing_marker
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    ChatMessage,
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
    """Watches one reply's events, to tell a stopped one from a finished one."""

    def __init__(self, session: ChatSession, turn_id: str) -> None:
        self._session = session
        self._turn_id = turn_id
        # The reply's rows come after this one: a user row can't tell where it
        # starts, as a follow-up read mid-reply is saved in the middle of it.
        self._last_row_before = max(
            (row.sequence for row in session.messages if row.sequence is not None),
            default=-1,
        )
        self._finished = False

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
                await extend_saved_session(chat.session_id, self._add_what_is_missing)
        except Exception as e:
            logger.warning(
                f"Failed to mark the reply in {chat.session_id} as stopped: {e}"
            )

    async def _add_what_is_missing(self, saved: ChatSession) -> None:
        if has_trailing_marker(saved):
            return
        # Past the worker's grace for a Stop the chat's next turn can start
        # before this one is cleaned up, and the last rows are then its own.
        turn = await get_session(saved.session_id)
        if turn is not None and turn.turn_id != self._turn_id:
            return
        # A send takes the chat before it saves its message, and registers its
        # turn only after that. The stopped turn's own hold on the chat reads the
        # same until it is released, a moment after its status changes: nothing is
        # added then either. A turn without a user never took the chat, which is
        # idle.
        if turn is not None and turn.status != "running":
            status = await chat_db().get_chat_session_status(saved.session_id)
            if status != CHAT_STATUS_IDLE:
                return
        reply = [
            row
            for row in saved.messages
            if row.sequence is None or row.sequence > self._last_row_before
        ]
        saved.messages.extend(_results_of_open_calls(reply))
        append_error_marker(saved, CANCELLED_MESSAGE, retryable=False)


def _results_of_open_calls(reply: list[ChatMessage]) -> list[ChatMessage]:
    """An empty result for each of the reply's tool calls that has none, as the
    engine gives them: a model request with an unanswered call is refused."""
    answered = {row.tool_call_id for row in reply}
    return [
        ChatMessage(
            role="tool",
            content="",
            tool_call_id=call["id"],
            name=call["function"]["name"],
        )
        for row in reply
        for call in row.tool_calls or []
        if call["id"] not in answered
    ]
