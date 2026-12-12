"""The computer's name, as a sign-in gives it to the approval page.

The page shows the name in a tag under "AutoGPT wants to use this computer".
Anyone can write a link to that page with any name in it, so the page shows
only what reads as a name and nothing else, and decides that for itself. The
program applies the same rule before it puts a name into the page's address:
a name the page would not show is not sent at all.

This is the second copy of that rule. The first is the page's own,
`autogpt_platform/frontend/src/lib/computer-name.ts` (`plainComputerName`),
which is the one that decides. The two must say the same, and
`autogpt_platform/frontend/src/lib/__tests__/computer-name-samples.json`
holds both to the same answers: the page's tests read it, and so does
`tests/test_computer_name.py`.

The page's copy is written with a regular expression's Unicode properties,
which Python's `re` does not have. Here a character's general category comes
from `unicodedata`, and the two properties that are no category
(Default_Ignorable_Code_Point and Quotation_Mark) are written out, as
Unicode lists them.

Python and a browser carry different versions of Unicode. A letter one of
them knows and the other does not is a name that is sent and not shown, or
not sent though a newer page would show it. Neither does harm.
"""

from __future__ import annotations

import unicodedata

# HELLO's own bound for a computer's label (protocol.py), in characters.
LONGEST_NAME = 128

# What JavaScript's `trim()` takes from the ends of a name: its white space
# and its line ends. `str.strip()` takes other characters (U+001C to U+001F,
# U+0085) and leaves one of these (U+FEFF).
_TRIMMED = "".join(
    chr(code)
    for code in (
        *range(0x09, 0x0E),
        0x20,
        0xA0,
        0x1680,
        *range(0x2000, 0x200B),
        0x2028,
        0x2029,
        0x202F,
        0x205F,
        0x3000,
        0xFEFF,
    )
)

# Unicode's Default_Ignorable_Code_Point: what shows as nothing. Most are
# format characters or unassigned, which are refused by category already;
# the fillers and the variation selectors are letters and marks by category.
_DEFAULT_IGNORABLE = (
    (0x00AD, 0x00AD),
    (0x034F, 0x034F),
    (0x061C, 0x061C),
    (0x115F, 0x1160),
    (0x17B4, 0x17B5),
    (0x180B, 0x180F),
    (0x200B, 0x200F),
    (0x202A, 0x202E),
    (0x2060, 0x206F),
    (0x3164, 0x3164),
    (0xFE00, 0xFE0F),
    (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0),
    (0xFFF0, 0xFFF8),
    (0x1BCA0, 0x1BCA3),
    (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)
# The mark left where bytes could not be read as text.
_REPLACEMENT_CHARACTER = 0xFFFD

# Unicode's Quotation_Mark.
_QUOTATION_MARKS = (
    (0x0022, 0x0022),
    (0x0027, 0x0027),
    (0x00AB, 0x00AB),
    (0x00BB, 0x00BB),
    (0x2018, 0x201F),
    (0x2039, 0x203A),
    (0x2E42, 0x2E42),
    (0x300C, 0x300F),
    (0x301D, 0x301F),
    (0xFE41, 0xFE44),
    (0xFF02, 0xFF02),
    (0xFF07, 0xFF07),
    (0xFF62, 0xFF63),
)
# The marks below are the page's, group for group.
# The double, triple and quadruple prime, and the reversed double prime.
_DOUBLE_PRIMES = (0x2033, 0x2034, 0x2057, 0x2036)
# The Hebrew gershayim and the ditto mark.
_DITTO_MARKS = (0x05F4, 0x3003)
# The heavy ornament quotation marks.
_ORNAMENT_QUOTES = (0x275D, 0x275E)
# The modifier letters double prime and double apostrophe, and the double
# acute accent.
_DOUBLE_MODIFIERS = (0x02BA, 0x02EE, 0x02DD)
_READS_AS_A_QUOTATION_MARK = frozenset(
    (*_DOUBLE_PRIMES, *_DITTO_MARKS, *_ORNAMENT_QUOTES, *_DOUBLE_MODIFIERS)
)
# One of these reads as an apostrophe and two side by side as a quotation
# mark: the two apostrophes, the prime and the reversed prime, the modifier
# letters prime and apostrophe, the grave and the acute accent.
_APOSTROPHE_LIKE = frozenset((0x27, 0x2019, 0x2032, 0x2035, 0x02B9, 0x02BC, 0x60, 0xB4))
# The straight apostrophe and the typographic one.
_APOSTROPHES = frozenset((0x27, 0x2019))

# What a name is written with, beside letters, the marks that belong to them
# and digits.
_NAME_MARKS = frozenset(" -_.()&+,#")
# A letter of any script, a mark that belongs to one (not one that encloses,
# a circle or a keycap) and a decimal digit.
_OF_A_NAME = frozenset(("Lu", "Ll", "Lt", "Lm", "Lo", "Mn", "Mc", "Nd"))


def name_for_the_approval_page(display_name: str) -> str | None:
    """The computer's label as the approval page is given it: the one HELLO
    carries (`display_name`), so the page and the folder dialog call the
    computer the same. None where the page would not show it, and the page
    then names no computer, as it does for a program that sends no name.

    A name the page shows is at most 128 characters, each of them one a name
    is written with: a letter of any script with its marks, a digit, the
    plain space, an apostrophe, or one of - _ . ( ) & + , #. Nothing in it is
    hidden or changes the order of what is shown, and nothing in it could
    end the quotation marks the page writes it in. The space around it is
    not part of it."""
    # A character is two UTF-16 units at most, so nothing this long is a
    # name, whatever is around it.
    if _utf16_length(display_name) > 2 * LONGEST_NAME:
        return None
    name = display_name.strip(_TRIMMED)
    if not name or _is_not_plain(name) or _ends_the_quote(name):
        return None
    if not all(_is_of_a_name(character) for character in name):
        return None
    return name if len(name) <= LONGEST_NAME else None


def _utf16_length(text: str) -> int:
    return sum(2 if ord(character) > 0xFFFF else 1 for character in text)


def _is_not_plain(name: str) -> bool:
    """A control, a format character, a private-use or unassigned code
    point, half a surrogate pair, anything else that shows as nothing, a
    line or paragraph break, a space that is not the plain one, or the mark
    of bytes that were no text."""
    for character in name:
        code = ord(character)
        category = unicodedata.category(character)
        if category.startswith("C") or category in ("Zl", "Zp"):
            return True
        if category == "Zs" and character != " ":
            return True
        if code == _REPLACEMENT_CHARACTER or _within(code, _DEFAULT_IGNORABLE):
            return True
    return False


def _ends_the_quote(name: str) -> bool:
    """A mark that could pass for the closing quotation mark: any of
    Unicode's quotation marks but an apostrophe, a mark that reads as one,
    or two apostrophes side by side."""
    codes = [ord(character) for character in name]
    for code in codes:
        if code not in _APOSTROPHES and _within(code, _QUOTATION_MARKS):
            return True
        if code in _READS_AS_A_QUOTATION_MARK:
            return True
    return any(
        first in _APOSTROPHE_LIKE and second in _APOSTROPHE_LIKE
        for first, second in zip(codes, codes[1:], strict=False)
    )


def _is_of_a_name(character: str) -> bool:
    return (
        unicodedata.category(character) in _OF_A_NAME
        or character in _NAME_MARKS
        or ord(character) in _APOSTROPHES
    )


def _within(code: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    return any(first <= code <= last for first, last in ranges)


__all__ = ["LONGEST_NAME", "name_for_the_approval_page"]
