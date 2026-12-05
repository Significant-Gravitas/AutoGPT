"""Card numbers in the keeper's packet (``card_number.py``, read through
``packet.clean_text``): a card is withheld wherever it sits in a row of
numbers and however its groups are split, and ordinary lists of numbers go
in as they are, whatever their digits happen to add up to."""

import random
from collections.abc import Callable

import pytest

from backend.copilot.tasks.packet_text import clean_text

SAMPLES = 400
MAX_CHARS = 600
WITHHELD = "[withheld]"
# Group sizes of the layouts card brands print.
LAYOUTS = [(4, 4, 4, 4), (4, 6, 5), (4, 6, 4), (4, 4, 4, 4, 3)]


def _sent(text: str) -> str:
    """*text* as the packet sends it when nothing in it is withheld."""
    return " ".join(text.split())


def _check_digit(body: list[int]) -> int:
    total = 0
    for place, digit in enumerate(reversed(body)):
        value = digit * 2 if place % 2 == 0 else digit
        total += value - 9 if value > 9 else value
    return (10 - total % 10) % 10


def _card(r: random.Random) -> list[str]:
    """A made-up number that passes the Luhn check, as the groups of a layout
    a brand prints."""
    sizes = r.choice(LAYOUTS)
    body = [r.randint(0, 9) for _ in range(sum(sizes) - 1)]
    digits = "".join(map(str, body)) + str(_check_digit(body))
    starts = [sum(sizes[:at]) for at in range(len(sizes))]
    return [digits[start : start + size] for start, size in zip(starts, sizes)]


# Where a card sits next to a number of its own: a review measured these sent
# whole every time.
BESIDE = [
    "Card 1 {card}",
    "Card #2 {card}",
    "Option 3 {card}",
    "Ref 1234 {card}",
    "Room 1204 {card}",
    "Card: {card} 123",
    "{card} 1229",
    "{card} 12 29",
]


@pytest.mark.parametrize("layout", BESIDE)
def test_a_card_beside_a_number_of_its_own_is_withheld(layout):
    r = random.Random(layout)
    for _ in range(SAMPLES):
        groups = _card(r)
        said = layout.format(card=" ".join(groups))

        text = clean_text(said, MAX_CHARS)

        context = layout.format(card="")
        assert WITHHELD in text, said
        assert not [g for g in groups if g in text and g not in context], said


@pytest.mark.parametrize(
    "said, kept_out",
    [
        ("Card 1 4111 1111 1111 1111", ["1111"]),
        ("Card: 4242 4242 4242 4242 123", ["4242"]),
        ("Room 1204 5555 5555 5555 4444", ["5555", "4444"]),
        ("4242 4242 4242 4242 12 29", ["4242"]),
        ("Card 2 3782 822463 10005", ["822463"]),
        ("Amex 3782 822463 10005 1234", ["822463", "10005"]),
        ("Lines 1000 4242 4242 4242 4242 are free", ["4242"]),
    ],
)
def test_the_card_of_a_row_of_numbers_is_withheld(said, kept_out):
    text = clean_text(said, MAX_CHARS)

    assert WITHHELD in text
    assert not any(part in text for part in kept_out)


def test_only_the_card_goes_when_a_number_leads_it():
    assert clean_text("Card 1 4111 1111 1111 1111", MAX_CHARS) == "Card 1 [withheld]"
    assert clean_text("Card 2 3782 822463 10005", MAX_CHARS) == "Card 2 [withheld]"


def _four(r: random.Random) -> list[str]:
    return [f"{r.randint(0, 9999):04d}" for _ in range(4)]


def _time(r: random.Random) -> str:
    return f"{r.randint(0, 23):02d}{r.choice(['00', '15', '30', '45'])}"


def _years(r: random.Random) -> list[str]:
    return [str(r.randint(1950, 2035)) for _ in range(4)]


def _phone(r: random.Random) -> str:
    return f"{r.randint(6000, 9999)} {r.randint(0, 9999):04d}"


def _e164(r: random.Random) -> str:
    return (
        "+"
        + r.choice(["62", "86", "44", "49", "61"])
        + str(r.randint(10**10, 10**11 - 1))
    )


def _iban(r: random.Random) -> str:
    bank = "".join(r.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(4))
    rest = " ".join(f"{r.randint(0, 9999):04d}" for _ in range(3))
    return f"GB{r.randint(10, 99)} {bank} {rest} {r.randint(0, 99):02d}"


# Ordinary lists a review measured withheld about one time in ten.
LISTS: dict[str, Callable[[random.Random], str]] = {
    "4 bulleted 4-digit quotes": lambda r: "Quotes:\n"
    + "\n".join(f"- {n}" for n in _four(r)),
    "4 times one per line": lambda r: "Departures:\n"
    + "\n".join(_time(r) for _ in range(4)),
    "4 years one per line": lambda r: "Years:\n" + "\n".join(_years(r)),
    "4 bulleted years": lambda r: "Years:\n" + "\n".join(f"- {y}" for y in _years(r)),
    "2 phone numbers one per line": lambda r: f"Numbers:\n{_phone(r)}\n{_phone(r)}",
    "4 room numbers one per line": lambda r: "Rooms:\n"
    + "\n".join([*_four(r)[:3], str(r.randint(10, 99))]),
    "tab rows of 4-digit cells": lambda r: "\n".join(
        "\t".join(_four(r)) for _ in range(3)
    ),
    "tickets split by commas": lambda r: f"Tickets {','.join(_four(r))} are closed",
    "tickets split by commas and spaces": lambda r: f"Tickets {', '.join(_four(r))}",
    "CSV rows": lambda r: "\n".join(",".join(_four(r)) for _ in range(3)),
    "codes split by slashes": lambda r: f"Codes {'/'.join(_four(r))}",
    "phone numbers in the E.164 form": lambda r: f"Numbers:\n{_e164(r)}\n{_e164(r)}",
    "UK IBANs": lambda r: f"Pay to {_iban(r)} by Friday",
}


@pytest.mark.parametrize("shape", list(LISTS))
def test_an_ordinary_list_of_numbers_goes_in_whole(shape):
    r = random.Random(shape)
    said = [LISTS[shape](r) for _ in range(SAMPLES)]

    changed = [text for text in said if clean_text(text, MAX_CHARS) != _sent(text)]

    assert changed == []


@pytest.mark.parametrize(
    "said",
    [
        "My phone IMEI: 354226251925544",
        "IMEI 354226251925544 is blocked",
        "Numbers:\n+6281255125391\n+8613861787556",
    ],
)
def test_a_number_that_is_no_card_goes_in_whole(said):
    assert clean_text(said, MAX_CHARS) == _sent(said)


@pytest.mark.parametrize(
    "split_by",
    [
        "\x00",
        "\x7f",
        "\x80",
        "\x9f",
        "\x1c",
        "\x1f",
        "\x0b",
        " ",
        "​",
        "­",
        "⁠",
        "﻿",
    ],
)
def test_a_card_split_by_a_control_or_invisible_character_is_withheld(split_by):
    said = f"Here: {split_by.join(['6011', '5792', '7910', '0421'])}."

    assert clean_text(said, MAX_CHARS) == "Here: [withheld]."


@pytest.mark.parametrize(
    "split_by",
    [
        "－",  # fullwidth hyphen, as CJK input methods type it
        "﹣",  # small hyphen-minus
        "﹘",  # small em dash
        "⁃",  # hyphen bullet
        "·",  # middle dot
        "•",  # bullet
        "ー",  # katakana long mark
        "・",  # katakana middle dot
        ", ",
        ". ",
    ],
)
def test_a_card_split_by_any_dash_dot_or_spaced_mark_is_withheld(split_by):
    card = split_by.join(["4242"] * 4)

    text = clean_text(f"card no. {card} exp 12/29", MAX_CHARS)

    assert text == "card no. [withheld] exp 12/29"


def test_a_card_in_fullwidth_digits_is_withheld():
    card = " ".join(["４２４２"] * 4)

    assert clean_text(f"card {card}", MAX_CHARS) == "card [withheld]"


def test_a_card_split_by_dots_and_spaces_is_withheld():
    said = "Card (4726. 9373. 0804. 2702)"

    assert clean_text(said, MAX_CHARS) == "Card ([withheld])"


@pytest.mark.parametrize(
    "head",
    ["x " + " " * 2381, "Card on file:" + "\n" * 2380],
    ids=["after spaces", "after line breaks"],
)
def test_a_card_cut_by_the_read_bound_leaves_none_of_its_digits(head):
    text = clean_text(head + "4242 4242 4242 4242", MAX_CHARS)

    assert "4242" not in text
