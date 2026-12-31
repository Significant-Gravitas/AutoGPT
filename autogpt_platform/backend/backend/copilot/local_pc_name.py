"""A name somebody else chose, as an approval card's own words may hold it.

A computer's name is the label its HELLO carries, and an organization's is
what its admins called it. An approval card writes them into its menu, the
computer's between quotation marks. A mark in a name that could pass for the
closing one would let what follows it read as AutoGPT's own words, so those
marks are taken out.
"""

import re

_NAME_MAX_CHARS = 64
_PATH_MAX_CHARS = 120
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
_APOSTROPHE_RUN = re.compile("['\u2019\u2032\u2035\u02b9\u02bc\u00b4]{2,}")


def one_line(name: str) -> str:
    """*name* as one line that cannot close a quote, a code span or a tag. An
    apostrophe stays, as in "Nick's MacBook Pro"; a run of them is one."""
    return _cleaned(name)[:_NAME_MAX_CHARS].rstrip()


def path_on_one_line(path: str, most: int = _PATH_MAX_CHARS) -> str:
    """The same for a path."""
    return end_of_path(_cleaned(path), most)


def end_of_path(path: str, most: int) -> str:
    """A long one keeps its end: that says which folder or file it is."""
    if len(path) <= most:
        return path
    end = path[-most:]
    part = re.search(r"[/\\]", end)
    return f"…{end[part.start() :] if part else end}"


def _cleaned(name: str) -> str:
    cleaned = "".join(
        " " if not ch.isprintable() or ch in "`<>" or ch in _ENDS_A_QUOTE else ch
        for ch in name
    )
    cleaned = _APOSTROPHE_RUN.sub(lambda run: run.group()[0], cleaned)
    return " ".join(cleaned.split())
