"""Pre-turn cleanup of transient markers left on ``session.messages`` by
prior turns (user-initiated Stop, cancelled tool calls, etc.), and the repair
of the tool calls in a history sent to a model provider.

Shared by both the SDK and baseline chat entry points so both code paths
start every new turn from a well-formed message list.
"""

import logging

from backend.copilot.constants import (
    STOPPED_BY_USER_MARKER,
    STREAM_ERROR_MARKER,
    STREAM_INCOMPLETE_MARKER,
)
from backend.copilot.model import ChatMessage

logger = logging.getLogger(__name__)


def prune_orphan_tool_calls(
    messages: list[ChatMessage],
    log_prefix: str | None = None,
) -> int:
    """Pop trailing orphan tool-use blocks from *messages* in place.

    A Stop mid-tool-call leaves the session ending on an assistant message
    whose ``tool_calls`` have no matching ``role="tool"`` row — the tool
    never produced output because the executor was cancelled.  Feeding that
    tail to the next ``--resume`` turn would hand the Claude CLI a
    ``tool_use`` with no paired ``tool_result`` and the SDK raises a
    generic error.

    Also strips trailing ``STOPPED_BY_USER_MARKER``,
    ``STREAM_INCOMPLETE_MARKER``, and ``STREAM_ERROR_MARKER`` assistant rows
    so the next turn's transcript starts clean — these synthetic notices
    must not leak into the next ``--resume`` turn's history.

    If *log_prefix* is given, emits an INFO log with the prefix whenever
    something was actually popped so the turn-start cleanup is visible.

    In-memory only — the DB write path is append-only via
    ``start_sequence`` so no delete is needed; the same rows are popped
    again on the next session load.
    """
    cut_index: int | None = None
    resolved_ids: set[str] = set()

    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]

        if msg.role == "tool" and msg.tool_call_id:
            resolved_ids.add(msg.tool_call_id)
            continue

        if msg.role == "assistant" and msg.content in (
            STOPPED_BY_USER_MARKER,
            STREAM_INCOMPLETE_MARKER,
            STREAM_ERROR_MARKER,
        ):
            cut_index = i
            continue

        if msg.role == "assistant" and msg.tool_calls:
            pending_ids = {
                tc.get("id")
                for tc in msg.tool_calls
                if isinstance(tc, dict) and tc.get("id")
            }
            if pending_ids and not pending_ids.issubset(resolved_ids):
                cut_index = i
            break

        break

    if cut_index is None:
        return 0

    removed = len(messages) - cut_index
    del messages[cut_index:]
    if log_prefix:
        logger.info(
            "%s Dropped %d trailing orphan tool-use/stop row(s) "
            "before starting new turn",
            log_prefix,
            removed,
        )
    return removed


INTERRUPTED_TOOL_RESULT = (
    "This tool call was interrupted before its result was saved. "
    "It may have run in part or in full."
)


def with_paired_tool_results(messages: list[ChatMessage]) -> list[ChatMessage]:
    """*messages* as a model provider accepts them: right after each message
    with tool calls, one result for each call and no other.

    A provider refuses the whole request otherwise, and as the chat's next
    message sends the same history, the chat would stay broken. A Stop, a crash
    or a follow-up read between two results can leave the saved rows that way.

    A call without a result gets ``INTERRUPTED_TOOL_RESULT``, a late result
    moves up to its call, and one with no call, or a repeated one, is left out.
    A history in order comes back as it was. The saved rows are not touched.
    """
    # By a message's place in the history: the results of its calls, as saved. A
    # result answers the last message before it that made its call.
    results: dict[int, dict[str, ChatMessage]] = {}
    made_by: dict[str, int] = {}
    for index, row in enumerate(messages):
        if row.role == "tool":
            if row.tool_call_id in made_by:
                answered = results[made_by[row.tool_call_id]]
                answered.setdefault(row.tool_call_id, row)
        elif calls := _call_ids(row):
            results[index] = {}
            made_by.update(dict.fromkeys(calls, index))

    paired: list[ChatMessage] = []
    for index, row in enumerate(messages):
        if row.role == "tool":
            continue
        answered = results.get(index, {})
        paired += [row, *answered.values()]
        paired += [
            ChatMessage(role="tool", content=INTERRUPTED_TOOL_RESULT, tool_call_id=call)
            for call in _call_ids(row)
            if call not in answered
        ]
    return paired


def _call_ids(message: ChatMessage) -> list[str]:
    return [call["id"] for call in message.tool_calls or [] if call.get("id")]
