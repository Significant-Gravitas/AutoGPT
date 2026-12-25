"""How a turn ended, read off the rows it left in its chat.

An error or stop marker says it, as does the note of a turn refused in the queue. But
a marker isn't always the last row: an engine can save the turn's text after it, or
the chat's next turn can begin before it is saved. So both engines also note on the
last row a turn wrote that it broke off there. Whoever writes that note and whoever
reads it look for the last row in one way (``last_said``).
"""

from typing import Literal

from backend.copilot.hidden_rows import is_hidden_from_model
from backend.copilot.markers import is_failure_marker, is_stopped_marker
from backend.copilot.model import ChatMessage
from backend.copilot.turn_queue import is_refusal_note

_BROKE_OFF_KEY = "broke_off"

# "unknown" for rows of before the note, and a turn whose last rows weren't saved.
TurnEnding = Literal["well", "broke off", "stopped", "refused", "unknown"]


def how_it_ended(rows: list[ChatMessage]) -> TurnEnding:
    """How the turn ended that the last of *rows* are of."""
    last = last_said(rows)
    if is_stopped_marker(last):
        return "stopped"
    if is_failure_marker(last) or (last.metadata or {}).get(_BROKE_OFF_KEY):
        return "broke off"
    if is_refusal_note(last):
        return "refused"
    # A turn that ended without an error gets its duration, on its last reply row. What
    # it waits for can follow as the result of a call.
    spoke = (row for row in reversed(rows) if row.role in ("assistant", "user"))
    reply = next(spoke, last)
    if last.role in ("assistant", "tool") and reply.duration_ms is not None:
        return "well"
    return "unknown"


def has_no_answer(ending: TurnEnding) -> bool:
    return ending in ("broke off", "stopped")


def last_said(rows: list[ChatMessage]) -> ChatMessage:
    """The last of *rows* that says or does something. What a model thought and what
    the platform tells the user are rows for the page only, and can come after it."""
    said = [
        row
        for row in rows
        if row.role != "reasoning" and not is_hidden_from_model(row.metadata)
    ]
    return next((r for r in reversed(said) if r.content or r.tool_calls), rows[-1])


def note_broke_off(written: list[ChatMessage]) -> None:
    """Note on the last of *written*, the rows of a turn that ends without having
    finished, that it broke off there. The save of the turn takes the note along, also
    to a row that was saved before."""
    last = last_said(written) if written else None
    if last is None or last.role not in ("assistant", "tool"):
        return
    if is_failure_marker(last):
        return
    last.metadata = {**(last.metadata or {}), _BROKE_OFF_KEY: True}
    if last.sequence is not None:
        last.stamps_pending_save = True
