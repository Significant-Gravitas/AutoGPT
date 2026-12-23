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
    ChatMessage,
    ChatSession,
    get_chat_session,
    upsert_chat_session,
)
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamFinish,
    StreamStart,
)
from backend.copilot.stream_registry import CANCELLED_MESSAGE
from backend.data.acting_for import acting_for

logger = logging.getLogger(__name__)


class StoppedReply:
    """Watches one reply's events, to tell a stopped one from a finished one."""

    def __init__(self, session: ChatSession) -> None:
        self._session = session
        self._finished = False

    def observe(self, event: StreamBaseResponse) -> None:
        if isinstance(event, StreamStart):
            self._finished = False
        elif isinstance(event, StreamFinish):
            self._finished = True

    async def save_marker(self) -> None:
        """Mark the saved reply as stopped, unless it finished or already ends
        on a marker. Never raises: the turn still has to end. Refused, like the
        engine's own writes, once the user's access to the workspace is gone."""
        if self._finished:
            return
        chat = self._session
        try:
            with acting_for(
                chat.user_id, chat.organization_id, chat.team_id, "execute"
            ):
                saved = await get_chat_session(chat.session_id)
                if saved is None or has_trailing_marker(saved):
                    return
                saved.messages.extend(_results_of_open_calls(saved.messages))
                append_error_marker(saved, CANCELLED_MESSAGE, retryable=False)
                await upsert_chat_session(saved)
        except Exception as e:
            logger.error(
                f"Failed to mark the reply in {chat.session_id} as stopped: {e}"
            )


def _results_of_open_calls(messages: list[ChatMessage]) -> list[ChatMessage]:
    """An empty result for each of the reply's tool calls that has none, as the
    engine gives them: a model request with an unanswered call is refused."""
    answered: set[str | None] = set()
    open_calls: list[dict] = []
    for row in reversed(messages):
        if row.role == "user":
            break
        answered.add(row.tool_call_id)
        open_calls.extend(
            call
            for call in reversed(row.tool_calls or [])
            if call["id"] not in answered
        )
    return [
        ChatMessage(
            role="tool",
            content="",
            tool_call_id=call["id"],
            name=call["function"]["name"],
        )
        for call in reversed(open_calls)
    ]
