"""Card numbers in the keeper's packet (``card_number.py``, read through
``packet.clean_text``): a card in a card's own layout (one run of digits,
groups split by spaces or a dash) is withheld beside other numbers with or
without a word for a card near it; one split the way a list is written is
withheld only beside such a word. Ordinary lists, labelled numbers and
numbers no card network issues go in as they are, and a run of groups is
tested whole, never in part."""

import random
from collections.abc import Callable

import pytest

from backend.copilot.tasks.packet_text import clean_text

SAMPLES = 400
MAX_CHARS = 600
WITHHELD = "[withheld]"
# First digits of card networks' numbers, with the layouts each prints:
# Visa, Mastercard, Discover, JCB, UnionPay and Mir in groups of four (Visa's
# 19 digits with a last group of three), Amex in 4-6-5 and Diners in 4-6-4.
FOURS = (4, 4, 4, 4)
NETWORKS = {
    **dict.fromkeys(["4", "6011", "65", "3528", "62"], [FOURS, (4, 4, 4, 4, 3)]),
    **dict.fromkeys(["51", "55", "2221", "2720", "2200"], [FOURS]),
    **dict.fromkeys(["34", "37"], [(4, 6, 5)]),
    **dict.fromkeys(["36", "300"], [(4, 6, 4)]),
}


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
    """A made-up number in a card network's range that passes the Luhn
    check, as the groups of a layout a brand prints."""
    network = r.choice(list(NETWORKS))
    sizes = r.choice(NETWORKS[network])
    head = [int(digit) for digit in network]
    body = head + [r.randint(0, 9) for _ in range(sum(sizes) - 1 - len(head))]
    digits = "".join(map(str, body)) + str(_check_digit(body))
    starts = [sum(sizes[:at]) for at in range(len(sizes))]
    return [digits[start : start + size] for start, size in zip(starts, sizes)]


# Where a card sits next to a number of its own, of another size than its
# groups: a review measured these sent whole every time. (A card after or
# before a four-digit number, "Room 1204 4242 4242 4242 4242", is a run of
# five groups of four, the shape of a tracking number, so it is no card.)
BESIDE = [
    "Card 1 {card}",
    "Card #2 {card}",
    "Option 3 {card}",
    "Card: {card} 123",
    "{card} 12 29",
    "Pay with {card} 12/29",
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
        ("4242 4242 4242 4242 12 29", ["4242"]),
        ("Card 2 3782 822463 10005", ["822463"]),
        ("Amex 3782 822463 10005 1234", ["822463", "10005"]),
        ("Lines 10 4242 4242 4242 4242 are free", ["4242"]),
        ("4242424242424242|12|2029|123", ["4242424242424242"]),
    ],
)
def test_the_card_of_a_row_of_numbers_is_withheld(said, kept_out):
    text = clean_text(said, MAX_CHARS)

    assert WITHHELD in text
    assert not any(part in text for part in kept_out)


def test_only_the_card_goes_when_a_number_leads_it():
    assert clean_text("Card 1 4111 1111 1111 1111", MAX_CHARS) == "Card 1 [withheld]"
    assert clean_text("Card 2 3782 822463 10005", MAX_CHARS) == "Card 2 [withheld]"


def _four(r: random.Random, count: int = 4) -> list[str]:
    return [f"{r.randint(0, 9999):04d}" for _ in range(count)]


def _time(r: random.Random) -> str:
    return f"{r.randint(0, 23):02d}{r.choice(['00', '15', '30', '45'])}"


def _years(r: random.Random) -> list[str]:
    return [str(r.randint(1950, 2035)) for _ in range(4)]


def _digits(r: random.Random, count: int) -> str:
    return "".join(str(r.randint(0, 9)) for _ in range(count))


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


def _phones(r: random.Random, count: int) -> str:
    return " ".join(
        f"{r.randint(8000, 9999)} {r.randint(0, 9999):04d}" for _ in range(count)
    )


# Ordinary lists and long numbers that are never a card: a run of five or
# more groups of four (a review measured these withheld 18% to 61% of the
# time when every card-sized part of a run was tested), lists written with
# ", " beside an everyday word a card list once had ("cards", "cc"), and
# numbers no card network's start (years, timestamps, epoch milliseconds).
LISTS: dict[str, Callable[[random.Random], str]] = {
    "a USPS tracking number": lambda r: "Your USPS tracking number is 9400 "
    + " ".join(_four(r))
    + f" {_digits(r, 2)}",
    "a certified mail number": lambda r: "Certified mail 7019 " + " ".join(_four(r)),
    "12-digit numbers on a line": lambda r: "Refs: "
    + " ".join(" ".join(_four(r, 3)) for _ in range(3)),
    "six 4-digit numbers on a line": lambda r: "Here you go:\n" + " ".join(_four(r, 6)),
    "three 8-digit phone numbers on a line": lambda r: _phones(r, 3),
    "six 8-digit phone numbers on a line": lambda r: _phones(r, 6),
    "tab rows of 4-digit cells": lambda r: "\n".join(
        "\t".join(_four(r)) for _ in range(3)
    ),
    "cards split by commas and spaces": lambda r: f"Cards {', '.join(_four(r))} done",
    "tickets after cc": lambda r: f"cc Sam\nTickets {', '.join(_four(r))}",
    "billing codes split by dots and spaces": lambda r: "Billing codes "
    + ". ".join(_four(r)),
    "4 years one per line": lambda r: "Expiry years:\n" + "\n".join(_years(r)),
    "4 bulleted years": lambda r: "Years:\n" + "\n".join(f"- {y}" for y in _years(r)),
    "a compact timestamp": lambda r: f"Stamp 2026{_digits(r, 10)} logged",
    "epoch milliseconds": lambda r: f"At 17{_digits(r, 11)} it ran",
    "phone numbers in the E.164 form": lambda r: f"Numbers:\n{_e164(r)}\n{_e164(r)}",
    "UK IBANs": lambda r: f"Pay to {_iban(r)} by Friday",
    "tracking numbers split by commas": lambda r: "Releases:\n"
    + " ".join(_four(r, 5))
    + ",9400 "
    + " ".join(_four(r))
    + f" {_digits(r, 2)}",
    "rooms split by pipes": lambda r: "Room "
    + " | ".join(_four(r, 3))
    + f" | {r.randint(10, 99)}B",
    "tracking numbers glued to letters": lambda r: f"Parcels JD{_digits(r, 18)}"
    + f" and LX{_digits(r, 16)}",
    "a phone number after its country code": lambda r: "Call +852 "
    + " ".join(_four(r))
    + " today",
    "a decimal with a long fraction": lambda r: f"coverY: 56.{_digits(r, 14)}",
    "an order number after its label": lambda r: f"Order {_digits(r, 16)} shipped",
    "a tracking number after its label": lambda r: "Tracking number: "
    + " ".join(_four(r)),
    "an invoice number after its label": lambda r: f"Invoice #{_digits(r, 13)} paid",
    "a ticket number after its label": lambda r: f"ticket no. {_digits(r, 15)}",
    "a link to a user": lambda r: f"https://discord.com/users/{_digits(r, 18)}",
}


@pytest.mark.parametrize("shape", list(LISTS))
def test_an_ordinary_list_of_numbers_goes_in_whole(shape):
    r = random.Random(shape)
    said = [LISTS[shape](r) for _ in range(SAMPLES)]

    changed = [text for text in said if clean_text(text, MAX_CHARS) != _sent(text)]

    assert changed == []


def _luhn(digits: str) -> bool:
    body = [int(digit) for digit in digits[:-1]]
    return _check_digit(body) == int(digits[-1])


def _luhn_valid_groups(r: random.Random) -> list[str]:
    """Four groups of four that read as a card: in a network's range and
    passing the Luhn check."""
    while len(groups := _card(r)) != len(FOURS):
        pass
    return groups


# How a list is written: one per line, by a tab, a comma, a slash, a colon,
# a pipe, a plus sign, a bullet or a mark with spaces. Four 4-digit numbers
# split so are a list, sent whole when no word for a card stands near them,
# even when their digits read as a card: a review measured lists like these
# withheld one time in ten to twenty.
LIST_MARKS = {
    "one per line": "\n",
    "one per line, Windows": "\r\n",
    "dash bullets": "\n- ",
    "round bullets": "\n\u2022 ",
    "a tab": "\t",
    "rows of a table": " | ",
    "a comma": ",",
    "a comma and a space": ", ",
    "a semicolon": "; ",
    "a slash": "/",
    "a spaced slash": " / ",
    "a colon": ":",
    "a pipe": "|",
    "a plus sign": "+",
    "a spaced dash": " - ",
    "a middle dot": "\u00b7",
    "a spaced middle dot": " \u00b7 ",
    "a dot and a space": ". ",
}


@pytest.mark.parametrize("mark", list(LIST_MARKS))
def test_a_list_reading_as_a_card_goes_in_whole_with_no_card_word(mark):
    r = random.Random(mark)
    for _ in range(SAMPLES // 4):
        said = "Payment IDs:\n" + LIST_MARKS[mark].join(_luhn_valid_groups(r))

        assert clean_text(said, MAX_CHARS) == _sent(said)


@pytest.mark.parametrize("mark", list(LIST_MARKS))
def test_a_card_split_as_a_list_is_withheld_beside_a_card_word(mark):
    card = LIST_MARKS[mark].join(["4242"] * 4)

    assert clean_text(f"card no. {card}", MAX_CHARS) == "card no. [withheld]"


# A card's own layouts: one run of digits, or groups split by spaces (of any
# kind or number, on one line) or by a dash, dot or underscore with no space.
CARD_LAYOUTS = {
    "a space": " ",
    "two spaces": "  ",
    "a no-break space": "\u00a0",
    "a thin space": "\u2009",
    "an ideographic space": "\u3000",
    "a hyphen": "-",
    "an en dash": "\u2013",
    "a non-breaking hyphen": "\u2011",
    "a minus sign": "\u2212",
    "a fullwidth hyphen": "\uff0d",
    "a dot": ".",
    "an underscore": "_",
    "nothing": "",
}


@pytest.mark.parametrize("split_by", list(CARD_LAYOUTS))
def test_a_card_in_a_card_s_layout_is_withheld_with_no_card_word(split_by):
    card = CARD_LAYOUTS[split_by].join(["4242"] * 4)

    assert clean_text(f"Here it is: {card}", MAX_CHARS) == "Here it is: [withheld]"


def test_a_card_with_one_double_space_is_withheld():
    said = "Here it is: 4242  4242 4242 4242"

    assert clean_text(said, MAX_CHARS) == "Here it is: [withheld]"


# Numbers in a card's own layout with no label: withheld only when they read
# as a card, of a length the network of their first digits issues (a 13-digit
# card is a Visa, a 14-digit one a Diners, a 15-digit one an Amex).
RATES: dict[str, tuple[Callable[[random.Random], str], float]] = {
    "four 4-digit numbers on a line": (lambda r: " ".join(_four(r)), 0.06),
    "four 4-digit numbers split by hyphens": (lambda r: "-".join(_four(r)), 0.06),
    "a 16-digit number": (lambda r: _digits(r, 16), 0.06),
    "a 13-digit number": (lambda r: _digits(r, 13), 0.02),
    "a 14-digit number": (lambda r: _digits(r, 14), 0.01),
    "a 15-digit number": (lambda r: _digits(r, 15), 0.005),
}


@pytest.mark.parametrize("shape", list(RATES))
def test_a_number_in_a_card_s_layout_is_withheld_only_when_it_reads_as_one(shape):
    make, most = RATES[shape]
    r = random.Random(shape)
    numbers = [make(r) for _ in range(SAMPLES * 5)]

    withheld = [
        number
        for number in numbers
        if clean_text(f"Here: {number}", MAX_CHARS) != f"Here: {number}"
    ]

    assert all(_luhn("".join(filter(str.isdigit, n))) for n in withheld)
    assert len(withheld) <= len(numbers) * most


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


@pytest.mark.parametrize(
    "said",
    [
        "Family trip \U0001f468\u200d\U0001f469\u200d\U0001f467 on 2026-12-20",
        "Options: 1\ufe0f\u20e3 Monday 2\ufe0f\u20e3 Tuesday",
        "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645 \u0641\u0631\u062f\u0627",
        "Pride \U0001f3f3\ufe0f\u200d\U0001f308 on 2026-06-28",
        "\u0915\u094d\u200d\u0937 and \u0915\u094d\u0937",
        "soft\u00adhyphen and \u200fmarks",
    ],
)
def test_text_with_no_card_keeps_its_invisible_marks(said):
    assert clean_text(said, MAX_CHARS) == said


def test_a_card_hidden_by_marks_on_its_digits_is_withheld_with_them():
    card = "\u0301 ".join(["4242"] * 4) + "\u0301"

    assert clean_text(f"Here: {card}, thanks", MAX_CHARS) == "Here: [withheld], thanks"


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
