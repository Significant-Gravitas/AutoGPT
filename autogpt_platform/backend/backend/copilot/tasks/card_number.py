"""Payment card numbers in text the keeper sends out, withheld where they
stand: the rest of the message still goes in.

A card number is a run of digit groups written the way a card is, of a
length the card network its first digits name issues, that passes the Luhn
check:

- one unbroken run of 13 to 19 digits, or groups in a layout card brands
  print (groups of four with a shorter last group, as 4-4-4-4, 4-4-4-4-3 or
  4-4-4-2, or 4-6-5 and 4-6-4), split all the way through by one kind of
  separator;
- its first digits are a card network's, for its length: Visa's 4 (13, 16
  or 19 digits), Diners' 300 to 305, 3095, 36, 38 and 39 (14), Amex's 34
  and 37 (15), and for 16 to 19 digits Visa, Mastercard's 51 to 55 and 2221
  to 2720, Discover, JCB, Diners, UnionPay, Maestro, Mir, RuPay and the
  national networks. A year, a timestamp or a tracking number (19, 20, 70,
  94) starts with none.

A card's own layouts (one run of digits, groups split by whitespace on one
line, or by a dash, a dot or an underscore with no space) are withheld
wherever they stand. Groups split the way a list is written (one per line,
by a tab, a comma, a semicolon, a slash, a colon, a pipe, a plus sign, a
bullet or a mark with a space after it) are ordinary text as often as not,
so they count only beside a word for a card ("card", "Visa", "CVV").

A run of groups is tested whole, never in part: a run of five or more groups
of four (a tracking number, a row of codes or phone numbers) is no card,
whatever part of it adds up to. A group of another size beside a card's
groups is not part of them ("Card 1 4111 1111 1111 1111", a security code
after it, "12 29"). A dash, a dot, a slash or a colon binds two groups
closer than whitespace, so "12/29" after a card's groups is an expiry date,
not a group, and a run a dot joins to another (a decimal's fraction) is no
card alone; a comma or a semicolon splits a list's items and binds
nothing.

A number after its label is no card: an order, tracking, invoice, ticket,
booking or reference number, an ID, an IMEI, an ISBN or an ICCID, and so is
one right after "+" or a country code (a phone number), after a slash (a
link's path), after the head of an IBAN, or touching a letter ("JD0123...",
a parcel's code). Marks a reader does not see (a zero-width space, a soft
hyphen, a control, a mark drawn on a digit) are read past, so they hide no
card; where no card stands, the text keeps them.
"""

import itertools
import re
import string
import unicodedata
from collections.abc import Iterator

from backend.copilot.tasks.words import visible_places

_DASHES = (
    "-\u2010\u2011\u2012\u2013\u2014\u2015\u2043\u2212\u2e3a\u2e3b"
    "\u30fc\ufe31\ufe32\ufe58\ufe63\uff0d\uff70"
)
# Marks a card is written with between its groups: a dash, a dot, an
# underscore.
_CARD_MARKS: dict[str, str] = {
    **dict.fromkeys(_DASHES, "-"),
    **dict.fromkeys(".\u2024\uff0e", "."),
    **dict.fromkeys("_\uff3f", "_"),
}
# Marks a list is written with.
_LIST_MARKS: dict[str, str] = {
    **dict.fromkeys("\u00b7\u2022\u2027\u2219\u22c5\u30fb\uff65", "\u00b7"),
    **dict.fromkeys("/\u2044\u2215\uff0f", "/"),
    **dict.fromkeys(",\u3001\uff0c", ","),
    **dict.fromkeys(";\uff1b", ";"),
    **dict.fromkeys(":\uff1a", ":"),
    **dict.fromkeys("|\uff5c", "|"),
    **dict.fromkeys("+\uff0b", "+"),
}
_KIND_OF_MARK = {**_CARD_MARKS, **_LIST_MARKS}
# Kinds of mark that split a list's items and bind no two groups.
_SPLITS_ITEMS = frozenset(",;")
# A line break or a tab, as a list or a table is written (a rarer line
# separator is no mark of one).
_LIST_SPACE = re.compile(r"[\n\r\t]")
_DIGITS = re.compile(r"\d+")
_CARD_WORD = re.compile(
    r"\b(?:card|visa|master\s?card|amex|american\s+express|diners|jcb|"
    r"union\s?pay|maestro|cvv2?|cvc2?|csc|tarjeta|carte|karte|cart[a\u00e3]o|"
    r"kaart|kart)\b|\u043a\u0430\u0440\u0442|\u30ab\u30fc\u30c9|\u5361",
    re.IGNORECASE,
)
# How far from the groups a word for a card may stand, before and after them.
_WORD_BEFORE = 60
_WORD_AFTER = 30
# The label of a number that is no card, right before it ("Order 1234...",
# "Tracking number: ...", "ticket no. ...").
_NO_CARD_LABEL = (
    r"IMEI|ISBN(?:-1[03])?|ICCID|order|tracking|invoice|ticket|booking|"
    r"reservation|confirmation|shipment|parcel|package|waybill|consignment|"
    r"receipt|ref(?:erence)?|transaction|id"
)
# What a number that is no card follows: "+" or a country code, a slash (a
# link's path), its label, or an IBAN's country, check digits and bank code.
_NO_CARD_BEFORE = re.compile(
    r"\+(?:\d{1,4}\s?)?$|/$"
    rf"|(?i:\b(?:{_NO_CARD_LABEL})\b(?:\s*(?:no\b\.?|nr\b\.?|number|id|#))?"
    r"(?:\s+(?:is|was)\b)?)\W{0,3}$"
    r"|\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4})* ?$"
)
_LOOK_BEHIND = 48
# The first digits of a card network's 16 to 19 digit numbers: Mir and
# BORICA, Mastercard's 2-series, Diners, China T-Union, JCB, Visa,
# Mastercard, Maestro, Discover, UnionPay, RuPay, UzCard, Napas, Troy and
# Humo. Shorter cards are Visa's (13), Diners' (14) and Amex's (15) only.
_NETWORK = re.compile(
    r"2(?:20[0-5]|22[1-9]|2[3-9]|[3-6]|7[01]|720)|3[015689]|[456]|8[12]|8600"
    r"|97(?:04|92)|9860"
)
_SHORT_NETWORK = {
    13: re.compile("4"),
    14: re.compile(r"3(?:0[0-5]|095|[689])"),
    15: re.compile("3[47]"),
}
_CARD_DIGITS = range(13, 20)
_GROUP = 4
_LONG_GROUP = 6
# The layouts with a group of six: 4-6-4 and 4-6-5.
_LONG_LAYOUTS = ([_LONG_GROUP, 4], [_LONG_GROUP, 5])

# How a gap joins two digit groups: (kind, tight, written as a list is).
# Tight is a mark alone, with no whitespace beside it.
_Join = tuple[str, bool, bool]


def withhold_card_numbers(text: str, mark: str) -> str:
    """*text* with each card number in it replaced by *mark*."""
    seen, places = visible_places(text)
    kept, place = [], 0
    for start, end in _card_spans(seen):
        start, end = places[start], _past_marks(text, places[end - 1] + 1)
        kept += [text[place:start], mark]
        place = end
    return "".join([*kept, text[place:]])


def _past_marks(text: str, end: int) -> int:
    """*end* moved past the marks drawn on the digit before it."""
    while end < len(text) and unicodedata.category(text[end]) in {"Mn", "Me"}:
        end += 1
    return end


def _card_spans(text: str) -> list[tuple[int, int]]:
    runs = [match.span() for match in _DIGITS.finditer(text)]
    groups = [text[start:end] for start, end in runs]
    joins = [_join(text[end:start]) for (_, end), (start, _) in zip(runs, runs[1:])]
    words = [match.span() for match in _CARD_WORD.finditer(text)]
    spans = sorted(
        (runs[first][0], runs[last][1])
        for row_first, row_last, listed in _rows(joins, len(runs))
        for first, last in _parts(groups, row_first, row_last)
        if _is_card(groups[first : last + 1])
        and _may_be_a_card(text, (runs[first][0], runs[last][1]), listed, words)
    )
    return _merged(spans)


def _join(gap: str) -> _Join | None:
    if gap.isspace():
        return " ", False, _LIST_SPACE.search(gap) is not None
    mark = gap.strip()
    if len(mark) != 1 or mark not in _KIND_OF_MARK:
        return None
    kind = _KIND_OF_MARK[mark]
    before, after = gap.split(mark)
    if not before and not after:
        return kind, True, mark in _LIST_MARKS
    return (f"{' ' * bool(before)}{kind} ", False, True) if after else None


def _rows(joins: list[_Join | None], count: int) -> Iterator[tuple[int, int, bool]]:
    """Each group alone, unless a dot joins it to another (a decimal's
    fraction), and each row of groups split throughout by one kind of
    separator, with whether it is written as a list is. A row split by
    whitespace never takes in a group a mark binds to one outside it."""
    for at in range(count):
        if not any(_is_dot(joins, side) for side in (at - 1, at)):
            yield at, at, False
    usable = [
        join if join is None or join[1] else _loose(joins, at)
        for at, join in enumerate(joins)
    ]
    place = 0
    for kind, same in itertools.groupby(usable, key=lambda join: join and join[:2]):
        row = list(same)
        if kind is not None:
            yield place, place + len(row), any(join and join[2] for join in row)
        place += len(row)


def _loose(joins: list[_Join | None], at: int) -> _Join | None:
    """The loose join at *at*, unless a mark binds either of its groups to
    one outside it."""
    return None if _binds(joins, at - 1, at + 1) else joins[at]


def _binds(joins: list[_Join | None], *places: int) -> bool:
    """Whether a join at any of *places* binds its groups closer than
    whitespace: a mark alone that does not split a list's items."""
    return any(
        0 <= place < len(joins)
        and (join := joins[place]) is not None
        and join[1]
        and join[0] not in _SPLITS_ITEMS
        for place in places
    )


def _is_dot(joins: list[_Join | None], place: int) -> bool:
    return 0 <= place < len(joins) and joins[place] == (".", True, False)


def _parts(groups: list[str], first: int, last: int) -> Iterator[tuple[int, int]]:
    """The groups of a row a card may be: the row when it is one group; a run
    of exactly four groups of four, alone or with a shorter last group (three
    of four with one too); or four, six and four or five. A part of a longer
    run of groups of four is never one."""
    if first == last:
        yield first, last
        return
    sizes = [len(group) for group in groups]
    place = first
    while place <= last:
        if sizes[place] != _GROUP:
            place += 1
            continue
        end = place
        while end < last and sizes[end + 1] == _GROUP:
            end += 1
        fours = end - place + 1
        if fours == 4:
            yield place, end
        if fours in (3, 4) and end < last and sizes[end + 1] < _GROUP:
            yield place, end + 1
        if end + 2 <= last and sizes[end + 1 : end + 3] in _LONG_LAYOUTS:
            yield end, end + 2
        place = end + 1


def _may_be_a_card(
    text: str, span: tuple[int, int], listed: bool, words: list[tuple[int, int]]
) -> bool:
    """Whether the groups at *span* may be a card: they follow nothing that
    marks a number as no card and touch no letter, and, split as a list is
    written, a word for a card stands near them."""
    start, end = span
    if _NO_CARD_BEFORE.search(text, max(0, start - _LOOK_BEHIND), start):
        return False
    if _is_letter(text[start - 1 : start]) or _is_letter(text[end : end + 1]):
        return False
    return not listed or any(
        start - _WORD_BEFORE <= word_end <= start
        or end <= word_start <= end + _WORD_AFTER
        for word_start, word_end in words
    )


def _is_letter(char: str) -> bool:
    return bool(char) and char in string.ascii_letters


def _is_card(groups: list[str]) -> bool:
    digits = "".join(str(int(char)) for char in "".join(groups))
    network = _SHORT_NETWORK.get(len(digits), _NETWORK)
    return (
        len(digits) in _CARD_DIGITS
        and network.match(digits) is not None
        and _luhn(digits)
    )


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
