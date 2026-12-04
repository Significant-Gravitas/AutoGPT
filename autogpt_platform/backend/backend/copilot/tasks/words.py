"""The words on a task when no model writes them.

A task needs a title the moment it starts. Until the small-model level writes
one (and whenever it is off, slow or off-format), the title is the first
to-do item, else what the customer asked, trimmed. The standing line falls
back to the step in progress (or what the task waits on), and the result
line to "Finished" and the files it saved. These read the record only, so a
card can be worded from them when nothing was written.
"""

import re
import unicodedata
from collections.abc import Sequence

from prisma.enums import ExpertTaskStatus

from backend.data.expert_task_models import ExpertTaskResult, ExpertTaskStep

TITLE_MAX_CHARS = 60
STANDING_MAX_CHARS = 140
RESULT_MAX_CHARS = 200
UNTITLED = "New task"
FINISHED = "Finished"
# Words a card never shows, and marks of markup or a link.
_OFF_COPY = re.compile(r"\b(agents?|graphs?|copilot|autopilot|jobs?)\b", re.IGNORECASE)
_MARKUP = re.compile(r"[<>`*#\[\]{}|]|https?://")
# A web or mail address: "www.", or a dotted name whose last part is letters
# and is not a common file extension (so "plan.pdf" and "p.m." stay).
_FILE_EXTENSIONS = (
    "pdf|docx?|xlsx?|pptx?|csv|tsv|txt|md|json|html?|xml|ya?ml|png|jpe?g|gif|"
    "svg|webp|zip|mp3|mp4|wav|mov|py|js|ts"
)
_ADDRESS = re.compile(
    r"\bwww\.|\b[\w-]+(?:\.[\w-]+)*\."
    rf"(?!(?:{_FILE_EXTENSIONS})\b)[^\W\d_]{{2,63}}\b(?!\.\w)",
    re.IGNORECASE,
)
# Characters a card never shows: controls, invisible format marks (such as a
# right-to-left override) and halves of a broken pair, which a text column
# refuses.
_UNSHOWN = frozenset({"Cc", "Cf", "Cs"})
# A line that calls the whole task done, or all of something sent or booked.
_CLAIMS_DONE = re.compile(
    r"^\W*(done|finished|complete|completed|all (done|set))\b"
    r"|\bwrapped up\b"
    r"|\b(all|every|everything)\b.*\b(done|sent|booked|emailed|paid|delivered|"
    r"finished|complete|completed)\b"
    r"|\b(task|work|everything|it)\b.*\b(done|complete|completed|finished)\b",
    re.IGNORECASE,
)


def fallback_title(steps: Sequence[ExpertTaskStep], ask: str) -> str:
    """The first step's name, else the ask, trimmed to a title."""
    for source in [*(step.name for step in steps), ask]:
        title = trim_words(source, TITLE_MAX_CHARS)
        if title:
            return title
    return UNTITLED


def fallback_standing(
    steps: Sequence[ExpertTaskStep],
    status: ExpertTaskStatus,
    waiting_on: str | None,
) -> str | None:
    """What the task waits on when it needs the person, else the step in
    progress (the first one not done); None with neither."""
    if status == ExpertTaskStatus.NEEDS_YOU and waiting_on:
        return trim_words(f"Waiting on you: {waiting_on}", STANDING_MAX_CHARS)
    current = next((s for s in steps if s.state == "doing"), None) or next(
        (s for s in steps if s.state != "done"), None
    )
    return trim_words(current.name, STANDING_MAX_CHARS) if current else None


def fallback_result(result: ExpertTaskResult | None) -> str:
    """ "Finished", and the names of the files the task saved."""
    names = [file.name for file in result.files] if result else []
    if not names:
        return FINISHED
    return trim_words(f"{FINISHED}: {', '.join(names)}", RESULT_MAX_CHARS)


def card_line(text: str, max_chars: int) -> str | None:
    """*text* as one line a card may show; None when it is empty, too long,
    more than one line, marked up, holds an address or a character a card
    never shows, or is off the copy rules."""
    text = text.strip()
    if not text or "\n" in text or len(text) > max_chars:
        return None
    line = " ".join(text.split())
    if any(unicodedata.category(char) in _UNSHOWN for char in line):
        return None
    if _OFF_COPY.search(line) or _MARKUP.search(line) or _ADDRESS.search(line):
        return None
    return line


def claims_done(line: str) -> bool:
    """Whether *line* says the whole task is done."""
    return _CLAIMS_DONE.search(line) is not None


def trim_words(text: str, limit: int) -> str:
    """*text*'s first line, at most *limit* characters, cut at a word, without
    the control characters and broken pairs a text column refuses."""
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    line = "".join(c for c in line if unicodedata.category(c) not in {"Cc", "Cs"})
    line = " ".join(line.split())
    if len(line) <= limit:
        return line
    cut = line[: limit - 1].rstrip()
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space].rstrip()
    return f"{cut.rstrip(',.;:')}…"
