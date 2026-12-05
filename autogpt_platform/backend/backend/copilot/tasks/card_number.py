"""Payment card numbers in text the keeper sends out, withheld where they
stand: the rest of the message still goes in.

A card number is a run of digits written the way a card is: one unbroken run
of 13 to 19 digits, or digit groups in a layout card brands print (groups of
four with a shorter last group, as 4-4-4-4 or 4-4-4-4-3, or four, six and
the rest, as 4-6-5 or 4-6-4), split all the way through by one kind of
separator, and valid by the Luhn check. A separator is whitespace (a space,
a tab, a line break, any run of them), one mark alone (a dot, a dash of any
kind, a slash, an underscore or a comma), or one mark with whitespace on
both sides (" - "). A mark binds its two groups closer than whitespace does,
so "12/29" after a card's groups is an expiry date, not a fifth group.

Only a whole run is tested, never part of one: a list of dates, prices,
times, phone numbers or addresses is not a run of card groups, however its
digits happen to add up.
"""

import re

_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"
_MARKS = frozenset(f"./_,{_DASHES}")
_DIGITS = re.compile(r"\d+")
_SPACED = re.compile(r"\s+(\S)\s+")
_CARD_DIGITS = range(13, 20)

# How a gap joins two digit groups: (tight, kind). Tight is a mark alone;
# loose is whitespace, or a mark with whitespace both sides.
_Join = tuple[bool, str]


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
    items = _items(joins, len(runs))
    candidates = [[place] for place in range(len(runs))]
    candidates += [item for item in items if len(item) > 1 and _one_kind(item, joins)]
    candidates += _loose_chains(joins, items)
    spans = sorted(
        (runs[group[0]][0], runs[group[-1]][1])
        for group in candidates
        if _is_card([text[slice(*runs[place])] for place in group])
    )
    return _merged(spans)


def _join(gap: str) -> _Join | None:
    if len(gap) == 1 and gap in _MARKS:
        return True, _kind(gap)
    if gap.isspace():
        return False, " "
    spaced = _SPACED.fullmatch(gap)
    if spaced is not None and spaced.group(1) in _MARKS:
        return False, _kind(spaced.group(1))
    return None


def _kind(mark: str) -> str:
    return "-" if mark in _DASHES else mark


def _items(joins: list[_Join | None], count: int) -> list[list[int]]:
    """The groups, each run of them joined by marks alone as one item (a
    lone group is an item of one)."""
    items: list[list[int]] = []
    for place in range(count):
        join = joins[place - 1] if place else None
        if join is not None and join[0]:
            items[-1].append(place)
        else:
            items.append([place])
    return items


def _one_kind(item: list[int], joins: list[_Join | None]) -> bool:
    return len({joins[place - 1] for place in item[1:]}) == 1


def _loose_chains(joins: list[_Join | None], items: list[list[int]]) -> list[list[int]]:
    """Runs of lone groups joined by whitespace, or by one spaced mark,
    throughout. A change of separator ends a run and starts the next at the
    group they share; a group a mark binds to another ends it."""
    chains: list[list[int]] = []
    chain: list[int] = []
    kind: _Join | None = None
    for item in items:
        place = item[0]
        join = joins[place - 1] if place else None
        if len(item) > 1 or join is None or join[0] or not chain:
            chains.append(chain)
            chain, kind = ([] if len(item) > 1 else [place]), None
            continue
        if kind is not None and join != kind:
            chains.append(chain)
            chain = [chain[-1]]
        chain.append(place)
        kind = join
    chains.append(chain)
    return [chain for chain in chains if len(chain) > 1]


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
