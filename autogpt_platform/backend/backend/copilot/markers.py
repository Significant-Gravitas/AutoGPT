"""Error markers persisted into a chat so a failure survives the stream.

A stream error lives only on the wire. When the SSE connection ends the
message is gone, and a reloaded chat shows the user's question followed by
nothing at all -- no answer, no error, no sign anything happened. The SDK
path solved this by appending a marker row; the baseline path never did.

The prefixes are a frontend rendering contract, not decoration:
``COPILOT_ERROR_PREFIX`` renders an error card, and
``COPILOT_RETRYABLE_ERROR_PREFIX`` renders one that also offers Try Again.
Choosing between them is a claim about whether trying again can work, so it
is made from the typed failure rather than assumed.
"""

from itertools import takewhile
from typing import Any

from backend.copilot.constants import (
    CANCELLED_MESSAGE,
    COPILOT_ERROR_PREFIX,
    COPILOT_RETRYABLE_ERROR_PREFIX,
    COPILOT_SYSTEM_PREFIX,
    STREAM_ERROR_MARKER,
    STREAM_INCOMPLETE_MARKER,
)
from backend.copilot.continuation import KICKOFF_NOTES
from backend.copilot.model import ChatMessage, ChatSession


def is_error_marker(message: ChatMessage) -> bool:
    """True when this row is a marker rather than something the model said. A
    row with tool calls is the model's own, even when its text starts like one."""
    if message.role != "assistant" or not message.content or message.tool_calls:
        return False
    return message.content.startswith(
        (COPILOT_ERROR_PREFIX, COPILOT_RETRYABLE_ERROR_PREFIX)
    )


def is_stopped_marker(message: ChatMessage) -> bool:
    """True for the marker of a Stop. An error can mention a cancel too, so its
    text has to match in full."""
    return is_error_marker(message) and (
        message.content == f"{COPILOT_ERROR_PREFIX} {CANCELLED_MESSAGE}"
    )


def is_failure_marker(message: ChatMessage) -> bool:
    """True for every row that says a turn ended without its answer: an error or
    stop marker, or the notice of a stream that broke off."""
    return is_error_marker(message) or (
        message.role == "assistant"
        and message.content in (STREAM_ERROR_MARKER, STREAM_INCOMPLETE_MARKER)
    )


def has_trailing_marker(session: ChatSession | None) -> bool:
    """True when the last row is already a marker.

    Several guards can fire on one failed turn. Without this check a single
    failure stacks two or three error cards on the same chat.
    """
    if session is None or not session.messages:
        return False
    last = session.messages[-1]
    if last.role != "assistant" or not last.content:
        return False
    if last.content in KICKOFF_NOTES:
        return False
    return is_failure_marker(last) or last.content.startswith(COPILOT_SYSTEM_PREFIX)


# Key under which the typed failure rides on the marker row's metadata bag.
# Namespaced because the bag is shared with the dispatcher's submit-time
# payload and anything else that lands there later.
PROVIDER_FAILURE_KEY = "provider_failure"


def append_error_marker(
    session: ChatSession | None,
    display_message: str,
    *,
    retryable: bool,
    failure: dict[str, Any] | None = None,
) -> bool:
    """Record a failure in the chat itself. Returns whether a row was added.

    ``retryable`` decides which card the user sees, so it must come from
    something that actually knows -- offering Try Again on an expired login
    or a spent quota costs the user a retry to learn it cannot work.

    ``failure`` is the typed envelope, stored on the row so a chat reopened
    tomorrow can still say *which* connection failed and what would fix it.
    Without it the prefix is all that survives, which distinguishes only
    "retry" from "do not retry" -- enough for a button, not enough to offer
    the switch-connection or reconnect the failure actually calls for.
    """
    if session is None or has_trailing_marker(session):
        return False
    prefix = COPILOT_RETRYABLE_ERROR_PREFIX if retryable else COPILOT_ERROR_PREFIX
    session.messages.append(
        ChatMessage(
            role="assistant",
            content=f"{prefix} {display_message}",
            metadata={PROVIDER_FAILURE_KEY: failure} if failure else None,
        )
    )
    return True


def provider_failure_of(message: ChatMessage) -> dict[str, Any] | None:
    """The typed failure recorded on a marker row, if it carries one.

    ``None`` for every marker written before this existed, and for a failure
    the classifier declined to name. Callers fall back to the prefix, which
    is what they had before.
    """
    if not is_error_marker(message) or not message.metadata:
        return None
    failure = message.metadata.get(PROVIDER_FAILURE_KEY)
    return failure if isinstance(failure, dict) else None


def this_turn(session: ChatSession) -> list[ChatMessage]:
    """The rows after the message that started the last turn, newest first."""
    return list(takewhile(lambda m: not starts_a_turn(m), reversed(session.messages)))


def starts_a_turn(message: ChatMessage) -> bool:
    # "Keep going" and the resume at a budget reset run as a turn whose
    # message is a note rather than the user's; a report starts none.
    return message.is_typed_by_user() or (
        message.role == "assistant" and message.content in KICKOFF_NOTES
    )


def closing_text(turn: list[ChatMessage]) -> str:
    """The last words of *turn*, given newest first. Of our own marker rows, only
    the one for a turn that never finished counts."""
    return next(
        (
            m.content
            for m in turn
            if m.role == "assistant"
            and m.content
            and m.content.strip()
            and (
                not m.content.startswith(COPILOT_SYSTEM_PREFIX)
                or m.content == STREAM_INCOMPLETE_MARKER
            )
        ),
        "",
    )
