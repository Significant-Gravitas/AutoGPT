"""Payment card numbers in text the keeper sends out, withheld where they
stand: the rest of the message still goes in.

A card number is a run of digit groups written the way a card is, valid by
the Luhn check: one unbroken run of 13 to 19 digits, or groups in a layout
card brands print (groups of four with a shorter last group, as 4-4-4-4 or
4-4-4-4-3, or four, six and the rest, as 4-6-5 or 4-6-4) split all the way
through by one kind of separator. A separator is whitespace, or one mark (a
dash of any kind, a dot or a bullet, a slash, an underscore or a comma)
alone, with whitespace after it, or with whitespace on both sides. Digits of
any script count, fullwidth ones too.

A card is found wherever it sits in a row of numbers split the same way
("Card 1 4111 1111 1111 1111", a card and then its security code), never
across a change of separator. A mark binds two groups closer than
whitespace, so "12/29" after a card's groups is an expiry date, not a fifth
group.

Ordinary lists split their numbers by a line break, a tab, a run of spaces,
a comma, a slash or a mark with whitespace beside it as often as anyone
splits a card that way, so groups split by one of those count only beside a
word for a card ("card", "Visa", "Amex", "exp", "CVV"). A number right after
"+" (a phone number), after the label of a number that is no card (an IMEI,
an ISBN, an ICCID) or after the head of an IBAN is not one.
"""

import re
from collections.abc import Iterator

_DASHES = (
    "-\u2010\u2011\u2012\u2013\u2014\u2015\u2043\u2212\u2e3a\u2e3b"
    "\u30fc\ufe31\ufe32\ufe58\ufe63\uff0d\uff70"
)
_DOTS = ".\u00b7\u2022\u2024\u2027\u2219\u22c5\u30fb\uff0e\uff65"
_KIND_OF_MARK: dict[str, str] = {
    **dict.fromkeys(_DASHES, "-"),
    **dict.fromkeys(_DOTS, "."),
    **dict.fromkeys("/\u2044\u2215\uff0f", "/"),
    **dict.fromkeys(",\u3001\uff0c", ","),
    **dict.fromkeys("_\uff3f", "_"),
}
# Marks a list splits its numbers by as often as anyone splits a card.
_LIST_MARKS = frozenset({",", "/"})
_MARK = f"[{re.escape(''.join(_KIND_OF_MARK))}]"
_DIGITS = re.compile(r"\d+")
# A line break, and a bullet that starts the next line.
_LINE_BREAK = re.compile(rf"\s*\n\s*(?:[{re.escape(_DASHES + _DOTS)}*+]\s+)?")
_SPACED_MARK = re.compile(rf"\s*({_MARK})\s+")
# One space between two groups, as a card is typed on one line.
_ONE_SPACE = re.compile(r"[^\S\t\n\r]")
_CARD_WORD = re.compile(
    r"\b(?:cards?|cc|visa|master\s?card|amex|american\s+express|discover|"
    r"diners|jcb|union\s?pay|maestro|credit|debit|billing|payment|"
    r"exp(?:iry|ires|iration)?|cvv2?|cvc2?|csc|tarjeta|carte|karte|"
    r"cart[a\u00e3]o|kaart|kart)\b|\u043a\u0430\u0440\u0442|\u30ab\u30fc\u30c9|\u5361",
    re.IGNORECASE,
)
# How far from the groups a word for a card may stand, before and after them.
_WORD_BEFORE = 60
_WORD_AFTER = 30
# What a number that is no card follows: "+", the label of an IMEI, an ISBN
# or an ICCID, or an IBAN's country, check digits and bank code.
_NO_CARD_BEFORE = re.compile(
    r"\+$|(?i:\b(?:IMEI|ISBN(?:-1[03])?|ICCID)\b)\W{0,3}$"
    r"|\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4})* ?$"
)
_LOOK_BEHIND = 48
_CARD_DIGITS = range(13, 20)

# How a gap joins two digit groups: (kind, tight, weak). Tight is a mark
# alone; weak is a separator ordinary lists use as often as cards do.
_Join = tuple[str, bool, bool]


def withhold_card_numbers(text: str, mark: str) -> str:
    """*text* with each card number in it replaced by *mark*."""
    spans = _card_spans(text)
    if not spans:
        return text
    kept, place = [], 0
    for start, end in spans:
        kept += [text[place:start], mark]
        place = end
    return "".join([*kept, text[place:]])


def _card_spans(text: str) -> list[tuple[int, int]]:
    runs = [match.span() for match in _DIGITS.finditer(text)]
    joins = [_join(text[end:start]) for (_, end), (start, _) in zip(runs, runs[1:])]
    words = [match.span() for match in _CARD_WORD.finditer(text)]
    spans = sorted(
        (runs[first][0], runs[last][1])
        for first, last, weak in _rows(joins, [end - start for start, end in runs])
        if _is_card([text[slice(*runs[at])] for at in range(first, last + 1)])
        and _may_be_a_card(text, (runs[first][0], runs[last][1]), weak, words)
    )
    return _merged(spans)


def _join(gap: str) -> _Join | None:
    if len(gap) == 1 and gap in _KIND_OF_MARK:
        kind = _KIND_OF_MARK[gap]
        return kind, True, kind in _LIST_MARKS
    if gap.isspace() or _LINE_BREAK.fullmatch(gap):
        return " ", False, _ONE_SPACE.fullmatch(gap) is None
    spaced = _SPACED_MARK.fullmatch(gap)
    if spaced is not None:
        return _KIND_OF_MARK[spaced.group(1)], False, True
    return None


def _rows(
    joins: list[_Join | None], sizes: list[int]
) -> Iterator[tuple[int, int, bool]]:
    """Each group alone, and each row of groups split throughout by one kind
    of separator, of at most the digits a card has, with whether a separator
    in it is weak. A row split by whitespace never takes in a group a mark
    binds to one outside it."""
    for first, size in enumerate(sizes):
        yield first, first, False
        way = joins[first] if first < len(joins) else None
        if way is None or (not way[1] and _bound(joins, first - 1)):
            continue
        digits, weak = size, False
        for last in range(first + 1, len(sizes)):
            join = joins[last - 1]
            digits += sizes[last]
            if join is None or join[:2] != way[:2] or digits > _CARD_DIGITS[-1]:
                break
            weak = weak or join[2]
            if way[1] or not _bound(joins, last):
                yield first, last, weak


def _bound(joins: list[_Join | None], at: int) -> bool:
    """Whether a mark alone joins group *at* to the next one."""
    join = joins[at] if 0 <= at < len(joins) else None
    return join is not None and join[1]


def _may_be_a_card(
    text: str, span: tuple[int, int], weak: bool, words: list[tuple[int, int]]
) -> bool:
    """Whether the groups at *span* may be a card: they follow nothing that
    marks a number as no card, and, split by a weak separator, a word for a
    card stands near them."""
    start, end = span
    if _NO_CARD_BEFORE.search(text, max(0, start - _LOOK_BEHIND), start):
        return False
    return not weak or any(
        start - _WORD_BEFORE <= word_end <= start
        or end <= word_start <= end + _WORD_AFTER
        for word_start, word_end in words
    )


def _is_card(groups: list[str]) -> bool:
    digits = "".join(groups)
    return (
        len(digits) in _CARD_DIGITS
        and _fits_a_layout([len(group) for group in groups])
        and _luhn(digits)
    )


def _fits_a_layout(sizes: list[int]) -> bool:
    """One unbroken run; groups of four, the last of one to four; or four,
    six and the rest."""
    if len(sizes) == 1:
        return True
    *head, last = sizes
    if all(size == 4 for size in head) and 1 <= last <= 4:
        return True
    return len(sizes) == 3 and sizes[:2] == [4, 6]


def _merged(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def _luhn(digits: str) -> bool:
    total = 0
    for place, char in enumerate(reversed(digits)):
        value = int(char) * (2 if place % 2 else 1)
        total += value - 9 if value > 9 else value
    return total % 10 == 0
