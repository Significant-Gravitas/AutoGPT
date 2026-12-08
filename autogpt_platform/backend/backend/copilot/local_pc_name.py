"""A connected computer's name, as a sentence or an approval card may write it.

The name is the computer's own word: the label its HELLO carries. It is
written between quotation marks, straight ones in what a tool tells the model
and typographic ones on an approval card and its menu. A mark in the name
that could pass for the closing one would let what follows it read as
AutoGPT's own words, so those marks are taken out here.

The marks are the ones the sign-in approval page refuses in a computer's
name, group for group. That page shows a name whole or not at all, because
anyone can write its address. This name comes from the user's own connected
computer, so it is cleaned instead and still names that computer.
"""

import re

_NAME_MAX_CHARS = 64
# Unicode's Quotation_Mark, as Unicode lists it, less the straight and the
# typographic apostrophe.
_QUOTATION_MARKS = (
    (0x0022, 0x0022),
    (0x00AB, 0x00AB),
    (0x00BB, 0x00BB),
    (0x2018, 0x2018),
    (0x201A, 0x201F),
    (0x2039, 0x203A),
    (0x2E42, 0x2E42),
    (0x300C, 0x300F),
    (0x301D, 0x301F),
    (0xFE41, 0xFE44),
    (0xFF02, 0xFF02),
    (0xFF07, 0xFF07),
    (0xFF62, 0xFF63),
)
# The double, triple and quadruple prime and the reversed double prime; the
# Hebrew gershayim and the ditto mark; the heavy ornament quotation marks; the
# modifier letters double prime and double apostrophe, and the double acute.
_READS_AS_A_QUOTATION_MARK = (
    *(0x2033, 0x2034, 0x2057, 0x2036),
    *(0x05F4, 0x3003),
    *(0x275D, 0x275E),
    *(0x02BA, 0x02EE, 0x02DD),
)
_ENDS_A_QUOTE = frozenset(
    chr(code)
    for first, last in (
        *_QUOTATION_MARKS,
        *((mark, mark) for mark in _READS_AS_A_QUOTATION_MARK),
    )
    for code in range(first, last + 1)
)
# One of these reads as an apostrophe and two side by side as a quotation
# mark: the two apostrophes, the prime and the reversed prime, the modifier
# letters prime and apostrophe, and the acute accent. (The grave accent
# opens a code span, so it goes whatever is beside it.)
_APOSTROPHE_RUN = re.compile("['’′‵ʹʼ´]{2,}")


def one_line(value: str) -> str:
    """*value* as one line that cannot close a quote, a code span or a tag.
    An apostrophe stays, as in "Nick's MacBook Pro"; a run of them is one."""
    cleaned = "".join(
        " " if not ch.isprintable() or ch in "`<>" or ch in _ENDS_A_QUOTE else ch
        for ch in value
    )
    cleaned = _APOSTROPHE_RUN.sub(lambda run: run.group()[0], cleaned)
    return " ".join(cleaned.split())[:_NAME_MAX_CHARS]
