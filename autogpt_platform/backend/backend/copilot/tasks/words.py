"""The words on a task when no model writes them.

A task needs a title the moment it starts. Until the small-model level writes
one (and whenever it is off, slow or off-format), the title is the first
to-do item, else what the customer asked, trimmed. The standing line falls
back to the step in progress (or what the task waits on), and the result
line to "Finished" and the files it saved. These read the record only, so a
card can be worded from them when nothing was written. A line a model writes
is used only when it passes ``card_line`` (a standing line, ``standing_line``).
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
# File name endings a dotted name may have without being an address. None of
# them is a top-level domain (words_test checks against the public suffix
# list), so "plan.pdf" stays and "refunds.zip" or "notes.md" does not.
FILE_EXTENSIONS = tuple(
    "pdf doc docx xls xlsx ppt pptx csv tsv txt json html htm xml yaml yml png "
    "jpg jpeg gif svg webp wav js ts".split()
)
# A web or mail address: "www.", four numbers with dots between, or a dotted
# name whose last part is letters and not a file name ending ("p.m." stays).
_ADDRESS = re.compile(
    r"\bwww\.|\b\d{1,3}(?:\.\d{1,3}){3}\b|\b[\w-]+(?:\.[\w-]+)*\."
    rf"(?!(?:{'|'.join(FILE_EXTENSIONS)})\b)[^\W\d_]{{2,63}}\b(?!\.\w)",
    re.IGNORECASE,
)
# Characters a card never shows: controls, invisible format marks (such as a
# right-to-left override) and halves of a broken pair, which a text column
# refuses.
_UNSHOWN = frozenset({"Cc", "Cf", "Cs"})
# The standing line of an open task says what is being done now or waited on:
# it opens with a word ending in -ing ("Drafting", "Waiting"), not a noun such
# as "Nothing" or "Booking's", and reports nothing as done or settled.
_IN_PROGRESS = re.compile(
    r"^(?!(?:any|every|no|some)?thing\b)[^\W\d_]{2,}ing\b(?!['’]s\b)",
    re.IGNORECASE,
)
_REPORTS_DONE = re.compile(
    r"\b[^\W\d_]+ed\b|['’](?:s|re|ve|d)\b"
    r"|\b(?:is|are|was|were|has|have|had|been|done|did|complete|ready|sent|"
    r"paid|made|built|written|bought|sold|got|gotten|gave|given|took|taken|put|"
    r"found|kept|left|told|won|spent|brought|shown|chosen|went|gone|came|"
    r"nothing|none|nobody|no (?:more|one)|all (?:set|good)|in place|"
    r"good to go)\b",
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
    return None if _off_rules(line) else line


def standing_line(text: str) -> str | None:
    """*text* as an open task's standing line: a card line on what is being
    done now or waited on, reporting nothing as done; None otherwise, so
    nothing on an open card repeats a claim that the work is done."""
    line = card_line(text, STANDING_MAX_CHARS)
    if line is None:
        return None
    plain = _plain(line)
    if not _IN_PROGRESS.match(plain) or _REPORTS_DONE.search(plain):
        return None
    return line


def _off_rules(line: str) -> bool:
    """Whether *line* is off the copy rules, marked up or holds an address."""
    plain = _plain(line)
    return any(rule.search(plain) for rule in (_OFF_COPY, _MARKUP, _ADDRESS))


def _plain(line: str) -> str:
    """*line* with full-width letters, digits and dots read as plain ones,
    as a browser reads them in an address."""
    return unicodedata.normalize("NFKC", line)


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
