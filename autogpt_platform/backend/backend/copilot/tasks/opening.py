"""The rows a task's start and title are read from: a chat's first row the
customer typed, and the work in a row another chat sent."""

import re

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.signals import ask_text, is_typed_by_customer
from backend.data.db_accessors import chat_db

# The handed-over message is a child chat's first row; a few cover a kickoff.
_FIRST_ROWS = 5
# A blank line, spaces allowed: what ends a note and splits paragraphs.
_BLANK_LINE = re.compile(r"[ \t]*\n[ \t]*\n")


async def first_typed_row(session_id: str, user_id: str) -> ChatMessage | None:
    """The first row the customer typed in the chat, among its first few."""
    page = await chat_db().get_chat_messages_paginated(
        session_id,
        limit=_FIRST_ROWS,
        user_id=user_id,
        after_sequence=0,
        before_sequence=_FIRST_ROWS,
    )
    if page is None:
        return None
    return next((row for row in page.messages if is_typed_by_customer(row)), None)


def work_text(row: ChatMessage) -> str:
    """The work in a row another chat sent, without the bracketed notes the
    platform puts in front of it ("[Delegated task from Otto, ...]",
    "[Context: ...]"), however many paragraphs a note runs to; the row's own
    words when nothing else is left."""
    work = ask_text(row)
    while (rest := _after_note(work)) is not None:
        work = rest
    return work


def _after_note(text: str) -> str | None:
    """*text* after the bracketed note it opens with, when a blank line and
    more words follow the note; else None. The note ends at its matching
    bracket, so it may hold brackets and blank lines of its own (Otto's
    background often does). One whose brackets do not pair up is read as
    before: its first paragraph, when that ends with "]"."""
    if not text.startswith("["):
        return None
    for end in (_matching_bracket(text), _first_paragraph_end(text)):
        if end is None:
            continue
        gap = _BLANK_LINE.match(text, end + 1)
        rest = text[gap.end() :].strip() if gap else ""
        if rest:
            return rest
    return None


def _matching_bracket(text: str) -> int | None:
    """Where the "[" that opens *text* closes; None when it never does."""
    depth = 0
    for at, char in enumerate(text):
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth == 0:
                return at
    return None


def _first_paragraph_end(text: str) -> int | None:
    """Where *text*'s first paragraph ends, when it ends with "]"."""
    first = _BLANK_LINE.split(text, maxsplit=1)[0].rstrip()
    return len(first) - 1 if first.endswith("]") else None
