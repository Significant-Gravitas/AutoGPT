"""The words on a task when no model writes them.

A task needs a title the moment it starts: what the customer asked, else
the first to-do item, trimmed. The small-model level may name it better on
its first turn. What a task waits on is
one line per kind of ask (the approvals counted, a question, a sign-in, a
pause). The standing line is the step in progress (or what the task waits
on), and the result line "Finished" and the files it saved. These read the
record only, so a card can be worded from them when nothing was written. A
line a model writes (the title or the result line of a closed task) is used
only when it passes ``card_line``.
"""

import functools
import itertools
import re
import unicodedata
from collections.abc import Callable, Sequence

from prisma.enums import ExpertTaskStatus
from publicsuffixlist import PublicSuffixList

from backend.data.expert_task_models import ExpertTaskResult, ExpertTaskStep

TITLE_MAX_CHARS = 60
STANDING_MAX_CHARS = 140
RESULT_MAX_CHARS = 200
UNTITLED = "New task"
# The title of the task an Expert's opening question starts: nobody asked
# anything yet, so it has no ask to name it. Its first to-do list renames it.
GETTING_STARTED = "Getting started"
FINISHED = "Finished"
# What a task that needs the person waits on, in words, besides approvals.
QUESTION = "Your answer"
SIGN_IN = "You to connect an account"
PAUSED = "Paused. Pick it up in chat."
# Words a card never shows (the product's own nouns, and how the platform runs
# the work), and marks of markup or a link. "block" stays out: it is an
# ordinary English word ("block the afternoon").
_OFF_COPY = re.compile(
    r"\b(agents?|graphs?|copilot|autopilot|jobs?|subtasks?|sub-?sessions?"
    r"|sandbox(?:es)?)\b",
    re.IGNORECASE,
)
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
# A browser reads an ideographic full stop as a dot in an address; NFKC makes
# the halfwidth and vertical ones into this one, and the fullwidth one ".".
_IDEOGRAPHIC_STOP = "\u3002"
# Scripts whose prose ends a sentence with that stop, by the first word of a
# letter's Unicode name ("CJK UNIFIED IDEOGRAPH-4E2D", "HIRAGANA LETTER A").
_STOP_SCRIPTS = frozenset({"CJK", "HIRAGANA", "KATAKANA", "BOPOMOFO", "IDEOGRAPHIC"})
# Characters a card never shows: controls, invisible format marks (such as a
# right-to-left override) and halves of a broken pair, which a text column
# refuses.
_UNSHOWN = frozenset({"Cc", "Cf", "Cs"})
# Marks drawn on the character before them (an accent, a keycap's frame).
_COMBINING = frozenset({"Mn", "Me"})


def approvals_line(count: int, *, new: bool = False) -> str:
    """What a task waiting on *count* approval cards waits on; *new* when
    each of them is new since the person was last told."""
    return f"Your OK on {count}{' new' * new} action{'s' * (count != 1)}"


def unconfirmed_line(count: int) -> str:
    """What a task waits on when *count* approved actions may have run."""
    return f"Can't confirm {count}. Please check."


def count_in(line: str | None, write: Callable[[int], str]) -> int | None:
    """The count in *line* when *write* wrote it (``approvals_line`` or
    ``unconfirmed_line``); None for any other line."""
    found = re.search(r"\d+", line or "")
    if found is None:
        return None
    count = int(found.group())
    return count if write(count) == line else None


def fallback_title(steps: Sequence[ExpertTaskStep], ask: str) -> str:
    """What the person asked, else the first step's name, trimmed to a
    title."""
    for source in [ask, *(step.name for step in steps)]:
        # A title has no full stop of its own, as level 3 writes them.
        title = trim_words(source, TITLE_MAX_CHARS).rstrip(".").rstrip()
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
        # "Your answer" and "You to connect an account" read on from "Waiting
        # on"; any other words follow "Waiting on you:".
        first = waiting_on.split(" ", 1)[0]
        line = (
            f"Waiting on {waiting_on[:1].lower()}{waiting_on[1:]}"
            if first in ("You", "Your")
            else f"Waiting on you: {waiting_on}"
        )
        return trim_words(line, STANDING_MAX_CHARS)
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


def visible_text(text: str) -> str:
    """*text* without what a reader does not see: controls other than
    whitespace, invisible format marks (a zero-width space, a soft hyphen),
    halves of a broken pair, and marks drawn on a digit. Hidden between the
    groups of a number, these would keep it from reading as one."""
    return visible_places(text)[0]


def visible_places(text: str) -> tuple[str, list[int]]:
    """*text* as ``visible_text`` reads it, and the place in *text* of each
    character it keeps, so what is found in it can be found in *text*."""
    kept: list[str] = []
    places: list[int] = []
    for place, char in enumerate(text):
        category = unicodedata.category(char)
        if category in _UNSHOWN and not char.isspace():
            continue
        if category in _COMBINING and kept and kept[-1].isdigit():
            continue
        kept.append(char)
        places.append(place)
    return "".join(kept), places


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


def lower_first(text: str) -> str:
    """*text* for the middle of a sentence: its first letter lowercased,
    unless its first word is a name or an acronym ("LinkedIn", "AI")."""
    first = text.split(" ", 1)[0]
    if len(first) > 1 and not first[1:].islower():
        return text
    return text[:1].lower() + text[1:]


def _off_rules(line: str) -> bool:
    """Whether *line* is off the copy rules, marked up or holds an address."""
    plain = _plain(line)
    rules = (_OFF_COPY, _MARKUP, _ADDRESS)
    return _holds_domain(plain) or any(rule.search(plain) for rule in rules)


def _plain(line: str) -> str:
    """*line* with full-width letters, digits and dots read as plain ones, and
    each ideographic full stop a browser would read as a dot made one."""
    text = unicodedata.normalize("NFKC", line)
    return "".join(
        "." if char == _IDEOGRAPHIC_STOP and _reads_as_dot(text, at) else char
        for at, char in enumerate(text)
    )


def _reads_as_dot(text: str, at: int) -> bool:
    """Whether the ideographic full stop at *at* is a dot in an address:
    between two digits ("192。168。0。1"), before a top-level domain alone
    ("refunds-desk。com", "例え。jp"), or, after a host name whose last
    letter is of a script that ends no sentence with it, before a top-level
    domain that words in another script follow straight away
    ("refunds-desk。comです", "café。com获取", "refunds-desk。中国で"):
    Japanese and Chinese put no space after an address. After Japanese or
    Chinese prose, a sentence that starts with such a word ("世界の") is not
    an address."""
    between = text[at - 1 : at] + text[at + 1 : at + 2]
    if len(between) == 2 and between.isascii() and between.isdigit():
        return True
    label = _label_after(text, at)
    if _is_top_level_domain(label):
        return True
    if not (at > 0 and _in_host(text[at - 1])):
        return False
    return _script_before(text, at) not in _STOP_SCRIPTS and _is_top_level_domain(
        _script_head(label)
    )


def _script_before(text: str, at: int) -> str:
    """The script of the last letter of the host name that ends at *at*;
    "" when it has none (only digits, say)."""
    for char in reversed(text[:at]):
        if not _in_host(char):
            return ""
        if script := _script(char):
            return script
    return ""


def _script_head(label: str) -> str:
    """*label* up to where its letters change script: "com" of "comです",
    "中国" of "中国で"."""
    first = ""
    for end, char in enumerate(label):
        script = _script(char)
        if script and first and script != first:
            return label[:end]
        first = first or script
    return label


def _script(char: str) -> str:
    """A letter's script, as the first word of its Unicode name; "" for a
    digit, a hyphen, a mark or a modifier letter (such as "ー"), which go
    with the letters around them."""
    if unicodedata.category(char) in {"Lm", "Nd", "Pd"} or not char.isalnum():
        return ""
    return unicodedata.name(char, "").split(" ", 1)[0]


def _holds_domain(text: str) -> bool:
    """Whether a dot in *text* joins a host name, in any script, to a
    top-level domain, ASCII or not ("café.com", "refunds-desk.рф")."""
    return any(
        char == "."
        and at > 0
        and _in_host(text[at - 1])
        and _is_top_level_domain(_label_after(text, at))
        for at, char in enumerate(text)
    )


def _label_after(text: str, at: int) -> str:
    return "".join(itertools.takewhile(_in_host, text[at + 1 :]))


def _in_host(char: str) -> bool:
    """A letter, digit, hyphen or combining mark, which a host name may hold."""
    return char.isalnum() or char == "-" or unicodedata.category(char)[0] == "M"


def _is_top_level_domain(label: str) -> bool:
    return bool(label) and _public_suffixes().is_public(label.lower())


@functools.cache
def _public_suffixes() -> PublicSuffixList:
    """The public suffix list shipped in the package; unknown names are not
    top-level domains."""
    return PublicSuffixList(accept_unknown=False)
