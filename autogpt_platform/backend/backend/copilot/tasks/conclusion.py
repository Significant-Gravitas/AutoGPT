"""What a finished task's result leads with: the Expert's conclusion in one
sentence (``found``), and the points under it.

Three writers fill them, first one wins: the Expert, with its next step
(``offer_next_step``); level 3, for a task level 1 or Jev closed; and, when
neither did, the keeper, from the reply that finished the task
(``reply_conclusion``). Each sentence goes through ``found_line`` and each
set of points through ``ordered_points``, so every writer's words obey the
same card rules: one plain line, no id, secret or address, findings first
and at most one caveat, last.

The reply is read without a model, so only a sentence the Expert marked as
its conclusion is taken: a pick or a recommendation in its words ("My pick
is Buffer.", "Bottom line: go with Later if ...", "I'd recommend ..."), or a
whole sentence in bold. A stated pick ("my pick", "bottom line") outranks a
softer word for one ("I'd recommend", "best fit"), so a later aside never
takes its place, and a sentence that weighs an alternative ("If Instagram
matters most, ...") or offers more work ("I can find the best option for
you.") is never taken. Only the one best sentence is tried, the newest of
the best kind; when a card may not show it, the result leads as it did
before ("I finished ..."), never with a weaker sentence that may name an
older pick.

Every read is linear in the reply's length: no pattern here goes back over
a line once per bracket or mark, and a line longer than any paragraph that
states a pick is skipped.
"""

import re
from collections.abc import Iterator, Sequence

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.packet_text import clean_text
from backend.copilot.tasks.rows import tool_calls
from backend.copilot.tasks.words import card_line

FOUND_MAX_CHARS = 140
POINT_MAX_CHARS = 100
MAX_POINTS = 3
# How much of the finishing reply level 3 reads for the conclusion: its end,
# where a reply most often gives it.
LAST_REPLY_CHARS = 1_500
# Only whole lines in the head of each reply are read, newest reply first,
# and no more than this in all, so no reply makes the read take long.
_READ_CHARS = 20_000
_READ_TOTAL = 60_000
# A line longer than this is no paragraph that states a pick (a card shows
# at most ``FOUND_MAX_CHARS``), so it is skipped unread.
_LINE_CHARS = 2_000

_CODE_BLOCK = re.compile(r"```.*?(?:```|$)", re.DOTALL)
_LIST_MARK = re.compile(r"^(?:[-*+]\s+|\d{1,3}[.)]\s+)+")
_BOLD = re.compile(r"\*\*(?=\S)([^*\n]+?)(?<=\S)\*\*|__(?=\S)([^_\n]+?)(?<=\S)__")
_ITALIC = re.compile(
    r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])"
    r"|(?<![\w_])_(?=\S)([^_\n]+?)(?<=\S)_(?![\w_])"
)
_WHOLE_BOLD = re.compile(r"(?:\*\*[^*]+\*\*|__[^_]+__)[.!]?")
# Neither a link's words nor its address may hold another bracket of their
# kind, so a line of unclosed "[" or "[a](" is read once, not once per
# bracket.
_LINK = re.compile(r"\[([^\[\]\n]+)\]\([^()\s]*\)")
# A bracket, and what in one marks an address ("(see https://...)",
# "(buffer.com)"): such a bracket is a citation, dropped with the space
# before it.
_BRACKET = re.compile(r" ?\(([^()\n]*)\)")
_ADDRESS_MARK = re.compile(r"://|www\.|[\w-]\.[A-Za-z]{2,}\b")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“‘'(])")
# Words that mark a sentence as the Expert's conclusion. A stated pick
# (``_PICK``) outranks a softer word for one (``_LEAN``), so "If Instagram
# matters most, I'd recommend Later instead." after "My pick is Buffer."
# never takes its place. Not "overall", "conclusion" or "done", which as
# often only say the work finished; not "I'll go with", a plan for what comes
# next; and "go with" only at the start of a sentence or after "I'd" ("Tell
# me which to go with." is no conclusion).
_PICK = re.compile(
    r"\b(?:my (?:top )?(?:pick|choice|recommendation)"
    r"|recommendation:"
    r"|top pick|the winner|bottom line|verdict|in short|the answer is)(?!\w)",
    re.IGNORECASE,
)
_LEAN = re.compile(
    r"\b(?:i(?:['’]d| would)? recommend"
    r"|i(?:['’]d| would) go with"
    r"|best (?:option|choice|fit|pick|value|overall))(?!\w)"
    r"|^go with\b",
    re.IGNORECASE,
)
# A sentence that weighs an alternative or offers more work rather than
# stating the result: one that opens on a condition or another way ("If
# Instagram matters most, ...", "Should you need ...", "Instead, ..."; not
# "When it comes to ..." or "Instead of ...", which lead into a pick), or
# that offers or asks ("I can find the best option for you.", "Let me
# know ...").
_NOT_STATED = re.compile(
    r"^(?:if|unless|when(?! it comes to)|should|otherwise|alternatively"
    r"|instead(?! of)|want)\b"
    r"|\b(?:i can|i could|happy to|want me to|would you like|let me know"
    r"|tell me|if you(?:['’]d)? (?:like|want|need|tell|give|share|send|let))\b",
    re.IGNORECASE,
)
# An id a card never shows: the start of a UUID, or a long run that mixes
# letters and digits. A word joined by an underscore is a tool's or a file's
# name.
_ID = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-|\b(?=[A-Za-z_]*\d)(?=\d*[A-Za-z])\w{12,}\b",
    re.IGNORECASE,
)
_SNAKE = re.compile(r"[A-Za-z0-9]_[A-Za-z0-9]")
# A tool's name that is no plain word: a capital inside it, an underscore or
# a digit ("TodoWrite", "web_search"). A sentence that holds one is about
# how the work ran, not what it found.
_CODE_NAME = re.compile(r"[a-z][A-Z]|_|\d")
# A point that says how far the findings go rather than what was found:
# what was not checked, where the figures come from, what may change, or a
# note. Where a thing itself comes from or what it is based on ("Later came
# from a fork of an older tool", "Buffer is based on a per-channel price")
# is a finding, so only a source of the figures counts.
_CHECKED = r"(?:checked|verified|tested|reviewed|confirmed|compared|included|covered)"
_FIGURES = (
    r"(?:prices?|pricing|costs?|data|figures|numbers|totals?|reviews?|ratings?"
    r"|quotes?|estimates?|details|info(?:rmation)?|sources?)"
)
_CAVEAT = re.compile(
    rf"\b(?:not|never)\s+(?:\w+\s+){{0,2}}{_CHECKED}\b"
    rf"|n['’]t\s+(?:\w+\s+){{0,2}}{_CHECKED}\b"
    rf"|\b{_FIGURES}\s+(?:\w+\s+){{0,3}}(?:(?:comes?|came)\s+from|based\s+on)\b"
    r"|\b(?:may|might|could)\s+(?:have\s+)?change"
    r"|\bsubject to change\b"
    r"|\bun(?:verified|confirmed|checked|tested)\b"
    r"|^(?:note|caveat|keep in mind|bear in mind)\b",
    re.IGNORECASE,
)


def found_line(text: str) -> str | None:
    """*text* as the sentence a result may lead with: its bold and italic
    marks taken off, one plain line a card may show (``words.card_line``)
    within ``FOUND_MAX_CHARS``, nothing in it withheld or cut as the keeper's
    texts are (a secret's shape, a card number), and no id or name joined by
    an underscore. None when it is not."""
    if len(text) > 4 * FOUND_MAX_CHARS:
        return None
    line = _unmarked(text).strip()
    if not line or len(line) > FOUND_MAX_CHARS:
        return None
    if clean_text(line, FOUND_MAX_CHARS) != " ".join(line.split()):
        return None
    if _ID.search(line) or _SNAKE.search(line):
        return None
    return card_line(line, FOUND_MAX_CHARS)


def ordered_points(points: Sequence[object]) -> list[str]:
    """*points* as a result lists them: each without its bold and italic
    marks and one plain line a card may show, else left out; the findings
    first in the order given, then the first caveat, if any; three in all,
    so a caveat never takes a finding's place."""
    kept = [line for point in points if (line := point_line(point)) is not None]
    findings = [point for point in kept if not _CAVEAT.search(point)]
    caveats = [point for point in kept if _CAVEAT.search(point)]
    return [*findings, *caveats[:1]][:MAX_POINTS]


def point_line(point: object) -> str | None:
    """One point as a card may show it; None when it may not."""
    text = str(point)
    if len(text) > 4 * POINT_MAX_CHARS:
        return None
    return card_line(_unmarked(text), POINT_MAX_CHARS)


def reply_conclusion(rows: Sequence[ChatMessage], *, after_sequence: int) -> str | None:
    """The sentence in this turn's reply that states the result: of the
    Expert's own words after *after_sequence* (never the customer's, a
    tool's answer or an earlier turn's), the newest sentence of the best
    kind (``_rank``: a stated pick, then a softer one, bold first in each,
    then a whole bold sentence), as ``found_line`` keeps it. None when the
    reply has none, or when that sentence names a tool the turn called or a
    card may not show it."""
    new = [row for row in rows if (row.sequence or 0) > after_sequence]
    best: tuple[int, str] | None = None
    for rank, sentence in _candidates(_reply_texts(new)):
        if best is None or rank < best[0]:
            best = (rank, sentence)
        if rank == 0:
            break
    if best is None:
        return None
    sentence = best[1]
    names = {call.name for call in tool_calls(new) if _CODE_NAME.search(call.name)}
    if any(_holds_word(sentence, name) for name in names):
        return None
    return found_line(sentence)


def last_reply(rows: Sequence[ChatMessage], *, after_sequence: int) -> str:
    """The end of this turn's reply, for level 3 to read the conclusion
    from: the Expert's own words after *after_sequence*, at most
    ``LAST_REPLY_CHARS`` of them, cut where a line starts, made safe as
    every text the keeper sends out (``packet_text.clean_text``)."""
    texts = [
        row.content
        for row in rows
        if (row.sequence or 0) > after_sequence
        and row.role == "assistant"
        and row.content
    ]
    reply = "\n".join(texts)
    if len(reply) > LAST_REPLY_CHARS:
        tail = reply[-LAST_REPLY_CHARS:]
        start = tail.find("\n")
        reply = tail[start + 1 :] if start >= 0 else ""
    return clean_text(reply, LAST_REPLY_CHARS)


def _reply_texts(rows: Sequence[ChatMessage]) -> list[str]:
    """The Expert's texts in *rows*, newest first, each its whole lines
    within ``_READ_CHARS``, and no more than ``_READ_TOTAL`` in all."""
    texts: list[str] = []
    left = _READ_TOTAL
    for row in reversed(rows):
        if row.role != "assistant" or not row.content or left <= 0:
            continue
        text = row.content
        bound = min(_READ_CHARS, left)
        if len(text) > bound:
            text = text[:bound].rsplit("\n", 1)[0] if "\n" in text[:bound] else ""
        texts.append(text)
        left -= len(text)
    return texts


def _candidates(texts: Sequence[str]) -> Iterator[tuple[int, str]]:
    """Each sentence that may state the result, newest first, with its kind
    (``_rank``). A line longer than ``_LINE_CHARS`` is skipped."""
    for text in texts:
        lines = _CODE_BLOCK.sub("\n", text).splitlines()
        for line in reversed(lines):
            prose = _prose(line)
            if prose is None or len(prose) > _LINE_CHARS:
                continue
            spans = [_plain(a or b) for a, b in _BOLD.findall(prose)]
            whole = _WHOLE_BOLD.fullmatch(prose) is not None
            alone = {span.rstrip(".!") for span in spans}
            for sentence in reversed(_SENTENCE_END.split(_plain(prose))):
                rank = _rank(sentence.strip(), spans, whole, alone)
                if rank is not None:
                    yield rank, sentence.strip()


def _prose(line: str) -> str | None:
    """*line* as prose, without a list's mark; None for an empty line, a
    heading, a table's row or a quote (someone else's words)."""
    stripped = line.strip()
    if not stripped or stripped.startswith(("#", "|", ">")):
        return None
    return _LIST_MARK.sub("", stripped)


def _rank(
    sentence: str, spans: Sequence[str], whole: bool, alone: set[str]
) -> int | None:
    """The kind of sentence *sentence* is, best first: 0 a stated pick in
    bold, 1 a stated pick, 2 a softer one in bold, 3 a softer one, 4 a whole
    bold sentence with no such words. None for one that states nothing: a
    question, no full sentence, or one that weighs an alternative or offers
    more work (``_NOT_STATED``). *spans* are the line's bold texts, *alone*
    the same without their closing stop, and *whole* says the line is one
    bold span."""
    if not sentence.rstrip('"”’)').endswith((".", "!")):
        return None
    if _NOT_STATED.search(sentence):
        return None
    strength = 0 if _PICK.search(sentence) else 2 if _LEAN.search(sentence) else None
    if strength is not None:
        bold = whole or any(
            span and (span in sentence or sentence in span) for span in spans
        )
        return strength if bold else strength + 1
    stated = sentence.endswith(".") and len(sentence.split()) >= 4
    return 4 if stated and (whole or sentence.rstrip(".!") in alone) else None


def _plain(text: str) -> str:
    """*text* as a reader sees it: a link's words without its address, no
    bracket that holds an address, no bold or italic marks."""
    text = _LINK.sub(r"\1", " ".join(text.split()))
    text = _BRACKET.sub(_without_address, text)
    return " ".join(_unmarked(text).split())


def _without_address(bracket: re.Match[str]) -> str:
    return "" if _ADDRESS_MARK.search(bracket.group(1)) else bracket.group(0)


def _unmarked(text: str) -> str:
    """*text* without its bold and italic marks."""
    text = _BOLD.sub(lambda m: m.group(1) or m.group(2), text)
    return _ITALIC.sub(lambda m: m.group(1) or m.group(2), text)


def _holds_word(sentence: str, word: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", sentence, re.I) is not None
