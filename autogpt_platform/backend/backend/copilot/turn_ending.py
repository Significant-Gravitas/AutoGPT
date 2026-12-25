"""How a turn ended, read off the rows it left in its chat.

An error or stop marker says it, as does the note of a turn refused in the queue. But
a marker isn't always the last row: an engine can save the turn's text after it, or
the chat's next turn can begin before it is saved. So both engines also note on the
last row of a turn, whoever wrote it, that the turn broke off. What a model thought
and what the platform tells the user (``last_said``) can follow and change nothing.
"""

from typing import Literal

from backend.copilot.hidden_rows import is_hidden_from_model
from backend.copilot.markers import is_failure_marker, is_stopped_marker
from backend.copilot.model import ChatMessage
from backend.copilot.pending_messages import is_report_row
from backend.copilot.turn_queue import is_refusal_note

_BROKE_OFF_KEY = "broke_off"

# "unknown" for rows of before the note, and a turn whose last rows weren't saved.
TurnEnding = Literal["well", "broke off", "stopped", "refused", "unknown"]


def how_it_ended(rows: list[ChatMessage]) -> TurnEnding:
    """How the turn ended that the last of *rows* are of."""
    last = last_said(rows)
    if is_stopped_marker(last):
        return "stopped"
    since = next(i for i, row in enumerate(rows) if row is last)
    if is_failure_marker(last) or any(_is_noted(row) for row in rows[since:]):
        return "broke off"
    if is_refusal_note(last):
        return "refused"
    # A turn that ended without an error gets its duration, on its last reply row. What
    # it waits for can follow as the result of a call.
    reply = next((row for row in reversed(_said(rows)) if row.role != "tool"), last)
    return "well" if reply.duration_ms is not None else "unknown"


def has_no_answer(ending: TurnEnding) -> bool:
    return ending in ("broke off", "stopped")


def last_said(rows: list[ChatMessage]) -> ChatMessage:
    """The last of *rows* that says or does something. What a model thought, what the
    platform tells the user and another chat's report can come after it."""
    return next(reversed(_said(rows)), rows[-1])


def note_broke_off(written: list[ChatMessage]) -> None:
    """Note on the last of *written*, the rows of a turn that ends without having
    finished, that it broke off there. That can be a message of the user's the turn had
    taken up. The save of the turn takes the note along, also to a row that was saved
    before."""
    if not written or is_failure_marker(last := last_said(written)):
        return
    last.metadata = {**(last.metadata or {}), _BROKE_OFF_KEY: True}
    if last.sequence is not None:
        last.metadata_to_add = {_BROKE_OFF_KEY: True}
        last.stamps_pending_save = True


def _said(rows: list[ChatMessage]) -> list[ChatMessage]:
    return [
        row
        for row in rows
        if row.role != "reasoning"
        and not is_hidden_from_model(row.metadata)
        and not is_report_row(row.metadata)
        and (row.content or row.tool_calls)
    ]


def _is_noted(row: ChatMessage) -> bool:
    return bool((row.metadata or {}).get(_BROKE_OFF_KEY))
