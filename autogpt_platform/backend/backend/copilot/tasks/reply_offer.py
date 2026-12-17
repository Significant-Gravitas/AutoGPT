"""A repeat a reply offers in its last question, read without a model (pure).

A model may still write the offer as text ("Want your expert to run this
every Friday at 8:00?") instead of calling ``offer_next_step``. The keeper
turns it into the row every other next step uses (``reply_step.py``), so
this reads the question into a cron in the person's time zone, the zone
``offer_next_step``'s cron uses. Only the reply's last sentence, when it is
a question, on the reply's last line: an offer the reply goes on past is
not the offer it ends with. Only a repeat: a one-time offer stays level 3's
to write.

The days: "every Friday", "on Fridays", "every Monday and Thursday",
"every weekday", "on weekends", "every day", "daily", "each day", "every
morning" (or evening), "every week" or "weekly" (Monday, or the days it
names: "every week on Thursday"), "every month" or "monthly" (day 1, or the
day it names: "on the 15th"). A cadence counts only where it says when:
before the question's end, a comma, a time, a part of the day or a word that
starts a new phrase ("send it daily?", "every Friday at 8"), never before a
noun ("every Monday meeting note", "what each month costs", "the weekly
report"), a possessive ("each day's") or "last week"; and "on Friday" is
once. The time: "at 8", "8:30", "8am", "6 PM", "8 a.m.", "at noon", "at
midnight"; a part of the day sets am or pm ("every Friday evening at 7" is
7:00 PM); without either, 1 to 6 is the afternoon, 7 to 11 the morning and
12 noon; with no time, 9:00, or none for an afternoon, evening or night.
These defaults are safe because the button is the server's words for the
cron ("Yes, every Friday at 9:00 AM"), so the person sees what a yes sets up
before anything runs.

Whatever else the question names about when has no row rather than a
different one: a day name outside the cadence, a second time, a time said for
something else ("before your 10 am meeting"), a day of the month on anything
but a monthly repeat, or a shape a cron here cannot hold ("every other week",
"the last day of the month", "every 2 weeks", hourly). So the question and
the button always say the same thing. The question is kept as asked when a
card may show it (``offered_step.plain_ask``), else the server asks its own.

Only the last sentence of the reply's last 2,000 characters is matched, so
no reply makes the read take long.
"""

import re
from collections.abc import Sequence

from pydantic import BaseModel

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.cadence import cron_words
from backend.copilot.tasks.offered_step import plain_ask

# Only this much of the reply's end is read.
_TAIL_CHARS = 2_000
_DAY_NUMBERS = {
    "sunday": 0,
    "monday": 1,
    "tuesday": 2,
    "wednesday": 3,
    "thursday": 4,
    "friday": 5,
    "saturday": 6,
}
_DAY = r"(?:sun|mon|tues|wednes|thurs|fri|satur)day"
_AND = r"(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*)"
# What follows a cadence that says when the work runs: the question's end, a
# comma, a time, a part of the day, or a word that starts a new phrase.
# Anything else names things, not when: "every Monday meeting note", "what
# each month costs", "each day's numbers", "every day last week".
_SAYS_WHEN = (
    r"(?=\s*(?:[?,.!)]|$|\d"
    r"|(?:at|on|from|starting|instead|too|also|again|as|so|and|or|to|around"
    r"|going|morning|afternoon|evening|night)\b"
    r"|in\s+the\s+(?:morning|afternoon|evening)\b))"
)
_CADENCES = {
    kind: re.compile(rf"(?:{pattern}){_SAYS_WHEN}", re.IGNORECASE)
    for kind, pattern in {
        "weekdays": r"\b(?:every|each)\s+weekday\b|\bon\s+weekdays\b",
        "weekends": r"\b(?:every|each)\s+weekend\b|\bon\s+weekends\b",
        # "every Friday", "each Monday and Thursday", "on Fridays": never a
        # single "on Friday", which is once.
        "days": (
            rf"\b(?:every|each)\s+{_DAY}s?(?:{_AND}{_DAY}s?)*\b"
            rf"|\bon\s+{_DAY}s(?:{_AND}{_DAY}s?)*\b"
        ),
        "daily": (
            r"\b(?:every|each)\s+(?:day|morning|afternoon|evening|night)\b"
            r"|\bdaily\b"
        ),
        "weekly": r"\b(?:every|each)\s+week\b|\bweekly\b",
        "monthly": r"\b(?:every|each)\s+month\b|\bmonthly\b",
    }.items()
}
# The days a weekly repeat names: "every week on Thursday".
_ON_DAYS = re.compile(
    rf"\bon\s+{_DAY}s?(?:{_AND}{_DAY}s?)*\b{_SAYS_WHEN}", re.IGNORECASE
)
_ANY_DAY = re.compile(rf"\b{_DAY}s?\b", re.IGNORECASE)
_MONTH_DAY = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)\b", re.IGNORECASE)
# When-words a cron here cannot hold, or that this reader does not place.
_UNREAD = re.compile(
    r"\b(?:other|alternate|last|end|middle|mid|second|third|fourth|fifth"
    r"|twice|fortnight\w*|bi-?weekly|hour\w*|quarter\w*|year\w*|annual\w*"
    r"|days|weeks|months)\b",
    re.IGNORECASE,
)
_TIME = re.compile(
    r"(?<![\w:.])(?:(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?"
    r"(?:\s*(?P<meridiem>[ap])\.?\s?m\b\.?)?(?![\w:])"
    r"|(?P<word>noon|midday|midnight)\b)",
    re.IGNORECASE,
)
# A time is when the work runs only right after "at" (or "around"), or
# right after the cadence: "every Friday at 8:00", "daily, 7am".
_AT = re.compile(r"\b(?:at|around|about)\s+$", re.IGNORECASE)
_RIGHT_AFTER = re.compile(r"\s*,?\s*")
# A bare hour ("at 8") is a time only where a phrase about when goes on or
# ends after it, never before a noun: "look at 5 tools" is a count.
_BARE_HOUR_ENDS = re.compile(
    r"\s*(?:[?,.!)]|$|(?:on|every|each|daily|weekly|monthly|in|and|or|so|to"
    r"|too|also|again|sharp|o'clock|your|my|our|their|starting|from|instead|as"
    r"|for|before|after|then|morning|afternoon|evening|night|tonight)\b)",
    re.IGNORECASE,
)
_PARTS = {"morning": "a", "afternoon": "p", "evening": "p", "night": "p"}
_PART = re.compile(r"\b(morning|afternoon|evening|night|tonight)s?\b", re.I)
_MARKS = re.compile(r"\*\*|__")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“‘'(])")
_DEFAULT_HOUR = 9

Span = tuple[int, int]


class ReplyOffer(BaseModel):
    """A repeat the reply offered: its cron, and the question the card asks."""

    cron: str
    ask: str


def repeat_offer(reply: str) -> ReplyOffer | None:
    """The repeat *reply* ends by offering, if its last sentence is a
    question that names one; None for any other ending."""
    question = _last_question(reply)
    if question is None:
        return None
    cron = _cron(question)
    if cron is None:
        return None
    return ReplyOffer(
        cron=cron, ask=question if plain_ask(question) else server_ask(cron)
    )


def reply_end(rows: Sequence[ChatMessage], *, after_sequence: int) -> str:
    """The last text the assistant wrote after *after_sequence*; "" when it
    wrote none."""
    return next(
        (
            row.content
            for row in reversed(rows)
            if (row.sequence or 0) > after_sequence
            and row.role == "assistant"
            and row.content
            and row.content.strip()
        ),
        "",
    )


def _last_question(reply: str) -> str | None:
    """The reply's last sentence, without bold or italic marks, when it is a
    question on the reply's last line."""
    lines = [line for line in reply[-_TAIL_CHARS:].splitlines() if line.strip()]
    if not lines:
        return None
    line = _MARKS.sub("", lines[-1]).strip().strip("*_").strip()
    sentence = _SENTENCE_END.split(line)[-1].strip()
    return sentence if sentence.endswith("?") else None


def _cron(question: str) -> str | None:
    """*question*'s repeat as a 5-field cron; None when it names none, or
    names anything about when that the cron would leave out."""
    if _UNREAD.search(question):
        return None
    days = _days(question)
    if days is None:
        return None
    month_day, week_days, spans = days
    at = _time(question, spans)
    if at is None:
        return None
    hour, minute = at
    return f"{minute} {hour} {month_day} * {week_days}"


def _days(question: str) -> tuple[str, str, list[Span]] | None:
    """The cron's day-of-month and day-of-week fields for the one cadence
    named, and where it is said; None for none, two, or a day name or day of
    the month it leaves out."""
    found = {
        kind: [match.span() for match in pattern.finditer(question)]
        for kind, pattern in _CADENCES.items()
    }
    kinds = {kind for kind, spans in found.items() if spans}
    if kinds == {"weekly"}:
        named = [match.span() for match in _ON_DAYS.finditer(question)]
        spans = [*found["weekly"], *named]
    elif kinds in ({"days"}, {"days", "weekly"}):
        named = found["days"]
        spans = [*named, *found["weekly"]]
    elif len(kinds) == 1:
        named = []
        spans = found[kinds.pop()]
    else:
        return None
    if any(not _within(day.span(), named) for day in _ANY_DAY.finditer(question)):
        return None
    month_days = _MONTH_DAY.findall(question)
    if month_days:
        if len(month_days) > 1 or not found["monthly"] or found["days"]:
            return None
        day = int(month_days[0])
        return (str(day), "*", spans) if 1 <= day <= 31 else None
    if named:
        return "*", _week_days(question, named), spans
    if found["weekly"]:
        return "*", "1", spans
    if found["monthly"]:
        return "1", "*", spans
    if found["weekdays"]:
        return "*", "1-5", spans
    if found["weekends"]:
        return "*", "0,6", spans
    return "*", "*", spans


def _week_days(question: str, named: list[Span]) -> str:
    """The day-of-week field for the day names said in *named*."""
    listed = [
        day
        for start, end in named
        for day in re.findall(_DAY, question[start:end], re.I)
    ]
    return ",".join(str(n) for n in sorted({_DAY_NUMBERS[d.lower()] for d in listed}))


def _within(span: Span, spans: list[Span]) -> bool:
    return any(start <= span[0] and span[1] <= end for start, end in spans)


def _time(question: str, spans: list[Span]) -> tuple[int, int] | None:
    """The hour and minute the work runs, on the 24-hour clock; 9:00 when
    none is named. None for two times, a time said for something else, or
    one the part of the day it names contradicts."""
    said = []
    for match in _TIME.finditer(question):
        when = _AT.search(question[: match.start()]) is not None or any(
            end <= match.start()
            and _RIGHT_AFTER.fullmatch(question[end : match.start()]) is not None
            for _, end in spans
        )
        if match["word"] is None and match["minute"] is None and not match["meridiem"]:
            if when and _BARE_HOUR_ENDS.match(question, match.end()):
                said.append(match)
            # Else a count ("the top 5 tools", "look at 5 tools"), not a time.
            continue
        if not when:
            return None
        said.append(match)
    parts = {_PARTS.get(part.lower(), "p") for part in _PART.findall(question)}
    if len(said) > 1 or len(parts) > 1:
        return None
    part = next(iter(parts), None)
    if not said:
        return (_DEFAULT_HOUR, 0) if part in (None, "a") else None
    match = said[0]
    if match["word"] is not None:
        if part is not None:
            return None
        return (0, 0) if match["word"].lower() == "midnight" else (12, 0)
    meridiem = match["meridiem"].lower() if match["meridiem"] else None
    return _clock(int(match["hour"]), int(match["minute"] or 0), meridiem, part)


def _clock(
    hour: int, minute: int, meridiem: str | None, part: str | None
) -> tuple[int, int] | None:
    """*hour* on the 24-hour clock: with am or pm as it says, else as the
    part of the day (*part*, "a" or "p") says; with neither, 1 to 6 is the
    afternoon. None for a time no clock has, or one *part* contradicts."""
    if minute > 59 or hour > 23:
        return None
    if meridiem is None and part is not None:
        if hour > 12:
            return (hour, minute) if part == "p" else None
        if hour == 12:
            # Noon or midnight: "at 12 at night" names neither for sure.
            return None
        meridiem = part
    if meridiem is not None:
        if not 1 <= hour <= 12 or (part is not None and part != meridiem):
            return None
        return hour % 12 + (12 if meridiem == "p" else 0), minute
    return (hour + 12 if 1 <= hour <= 6 else hour), minute


def server_ask(cron: str) -> str:
    """The server's own question for *cron*, which a card may always show."""
    when = cron_words(cron)
    return f"Want this done {when}?" if when else "Want this done on a schedule?"
