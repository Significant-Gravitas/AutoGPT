"""The tuned judge's copy of the chat before the call it judges, in shadow mode or
not: what the user typed and what the assistant wrote and called, cut before the
message making the call, as the offline benchmark cut its transcripts."""

from backend.copilot.hidden_rows import visible_to_model
from backend.copilot.legacy_first_turn_memory import without_stored_first_turn_memory
from backend.copilot.model import ChatMessage

from . import held
from .arms.prompt import TRANSCRIPT_ROWS, Row, assistant_rows, user_text


def rows_before(
    messages: list[ChatMessage], tool_name: str, tool_call_id: str
) -> tuple[Row, ...]:
    """The last ``TRANSCRIPT_ROWS`` messages before the one making the call,
    copied as rows. Tool results are left out, as the judges never read them."""
    # Deferred: copilot.service imports the tool registry, which imports the gate.
    from backend.copilot.service import strip_injected_context_for_display

    messages = without_stored_first_turn_memory(messages)
    end = _making_call(messages, tool_name, tool_call_id)
    rows: list[Row] = []
    for message in visible_to_model(messages[max(0, end - TRANSCRIPT_ROWS) : end]):
        if message.role == "assistant":
            rows.extend(assistant_rows(message.content, message.tool_calls))
        elif (
            message.role == "user"
            and message.content
            and not held.is_answer_row(message)
        ):
            typed = strip_injected_context_for_display(message.content)
            if typed.strip():
                rows.append(Row(role="user", text=user_text(typed)))
    return tuple(rows)


def _making_call(messages: list[ChatMessage], tool_name: str, tool_call_id: str) -> int:
    """Where the message making the call is, or the end while it is not stored.

    Only the baseline engine passes the stored id; the SDK engine's tools and
    the MCP seam's calls carry a stand-in. Without a stored match, the call is
    in the newest assistant message if that holds a call to this tool that no
    result answers yet, as none answers a call still being judged."""
    indexes = range(len(messages) - 1, -1, -1)
    stored = next((i for i in indexes if _makes_call(messages[i], tool_call_id)), None)
    if stored is not None:
        return stored
    newest = next((i for i in indexes if messages[i].role == "assistant"), None)
    if newest is not None and _awaits_result(messages, newest, tool_name):
        return newest
    return len(messages)


def _awaits_result(messages: list[ChatMessage], index: int, tool_name: str) -> bool:
    answered = {
        message.tool_call_id
        for message in messages[index + 1 :]
        if message.role == "tool"
    }
    return any(
        (call.get("function") or {}).get("name") == tool_name
        and call.get("id") not in answered
        for call in messages[index].tool_calls or []
    )


def _makes_call(message: ChatMessage, tool_call_id: str) -> bool:
    return bool(tool_call_id) and any(
        call.get("id") == tool_call_id for call in message.tool_calls or []
    )
