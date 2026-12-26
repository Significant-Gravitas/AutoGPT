"""Finds the encoding of a feed and converts it, as feedparser's ``convert_to_utf8``
does, but in time that stays linear in its size."""

import codecs
import re
from collections.abc import Iterator

# Internal to feedparser, so re-check them on a version bump
from feedparser import encodings

CHUNK_BYTES = 256 * 1024
# Guessing an encoding costs seconds per MB, so a longer body is judged by a sample.
MAX_GUESS_BYTES = 256 * 1024

_MARKS = [
    (codecs.BOM_UTF32_BE, "utf-32be"),
    (codecs.BOM_UTF32_LE, "utf-32le"),
    (codecs.BOM_UTF16_BE, "utf-16be"),
    (codecs.BOM_UTF16_LE, "utf-16le"),
    (codecs.BOM_UTF8, "utf-8"),
]
_DECLARATION_STARTS = [
    (encodings.EBCDIC_MARKER, "cp037"),
    (encodings.UTF16BE_MARKER, "utf-16be"),
    (encodings.UTF16LE_MARKER, "utf-16le"),
    (encodings.UTF32BE_MARKER, "utf-32be"),
    (encodings.UTF32LE_MARKER, "utf-32le"),
]
_WIDE_ENCODINGS = {
    *("u16", "utf-16", "utf16", "utf_16", "iso-10646-ucs-2", "ucs-2", "csunicode"),
    *("u32", "utf-32", "utf32", "utf_32", "iso-10646-ucs-4", "ucs-4", "csucs4"),
}
_NOT_ASCII = re.compile(rb"[\x80-\xff]")


def encodings_of(content: bytes, preamble: int) -> tuple[int, Iterator[str]]:
    """The length of the byte order mark, and the encodings to try, in feedparser's
    order. The declared one is looked for in the first *preamble* characters."""
    mark, sniffed = _sniff(content)
    # At most four bytes a character
    text = content[mark : mark + 4 * preamble]
    if sniffed:
        text = text.decode(sniffed, "ignore").encode()
    return mark, _candidates(content, mark, _declared(text[:preamble]), sniffed)


def is_utf8(encoding: str) -> bool:
    try:
        return codecs.lookup(encoding).name == "utf-8"
    except LookupError:
        return False


def holds_utf8(content: bytes, start: int) -> bool:
    try:
        for _ in codecs.iterdecode(_chunks(content, start), "utf-8"):
            pass
    except UnicodeDecodeError:
        return False
    return True


def to_utf8(content: bytes, start: int, encoding: str) -> bytes | None:
    """None if *content* isn't in *encoding*, or no text encoding has that name."""
    try:
        # Python also has codecs that aren't for text, and refuses them only here
        "<".encode(encoding)
        text = codecs.iterdecode(_chunks(content, start), encoding)
        return b"".join(piece.encode() for piece in text)
    except (UnicodeError, LookupError):
        return None


def _sniff(content: bytes) -> tuple[int, str | None]:
    for mark, encoding in _MARKS:
        if content.startswith(mark):
            return len(mark), encoding
    for start, encoding in _DECLARATION_STARTS:
        if content.startswith(start):
            return 0, encoding
    return 0, None


def _declared(text: bytes) -> str | None:
    # Only the text before the first element, because the pattern is slow on a
    # long line that names many encodings.
    preamble = re.split(rb"<\w", text, maxsplit=1)[0]
    found = encodings.RE_XML_PI_ENCODING.match(preamble)
    return found[1].decode().lower() if found else None


def _candidates(
    content: bytes, mark: int, declared: str | None, sniffed: str | None
) -> Iterator[str]:
    if sniffed and declared in _WIDE_ENCODINGS:
        declared = sniffed
    # gb18030 holds all of gb2312, and more of what feeds use
    yield "gb18030" if declared == "gb2312" else declared or "utf-8"
    if sniffed:
        yield sniffed
    if guess := encodings.lazy_chardet_encoding(_sample(content, mark)):
        yield guess
    yield from ("utf-8", "windows-1252", "iso-8859-2")


def _sample(content: bytes, start: int) -> bytes:
    """What tells the encoding: the pieces of text that hold more than ASCII."""
    if len(content) - start <= MAX_GUESS_BYTES:
        return content[start:]
    pieces, size, end = [], 0, start
    while size < MAX_GUESS_BYTES and (found := _NOT_ASCII.search(content, end)):
        at = found.start()
        begin = max(content.rfind(b"<", end, at), end, at - 1024)
        end = content.find(b"<", at, at + MAX_GUESS_BYTES)
        end = end if end > 0 else at + MAX_GUESS_BYTES
        pieces.append(content[begin:end])
        size += len(pieces[-1])
    return b"".join(pieces)


def _chunks(content: bytes, start: int) -> Iterator[bytes]:
    for at in range(start, len(content), CHUNK_BYTES):
        yield content[at : at + CHUNK_BYTES]
