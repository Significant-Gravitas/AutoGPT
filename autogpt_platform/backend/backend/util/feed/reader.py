"""Reads an RSS or Atom feed with feedparser, giving it only the entries a caller wants.

feedparser is pure Python and cleans the HTML of every entry: seconds of work for a
feed of 20 MB. expat, the XML parser underneath it, goes through the same feed in
milliseconds. So a scan with expat finds the entries, leaves out the ones the caller
doesn't want, and feedparser reads the rest a part at a time.

An entry is left out only when feedparser would say the same about every other
entry without it. If a feed leaves that in doubt, feedparser reads all of it.
"""

import io
import re
from collections.abc import Iterable
from datetime import datetime
from typing import Any
from xml.parsers import expat

import feedparser

# Internal to feedparser, so re-check it on a version bump
from feedparser.sanitizer import replace_doctype

from backend.util.feed.elements import InDoubtError
from backend.util.feed.encoding import encodings_of, holds_utf8, is_utf8, to_utf8
from backend.util.feed.scan import FeedScan

# feedparser scans the text before the first element with patterns that slow
# down sharply as it grows; real feeds keep it to a declaration and a doctype.
MAX_FEED_PREAMBLE_BYTES = 4096
# The most feedparser gets at once. It takes up to ten times as much memory.
MAX_PARSED_BYTES = 10 * 1024 * 1024
PART_BYTES = 1024 * 1024

# What a caller gets of an entry
ENTRY_FIELDS = (
    "id",
    "title",
    "link",
    "summary",
    "author",
    "tags",
    "published_parsed",
    "updated_parsed",
)

_DECLARATION = b"<?xml version='1.0' encoding='utf-8'?>"
_XML_DECLARATION = re.compile(rb"<\?xml[^>]*>")
_FIRST_ELEMENT = re.compile(rb"<\w")
# A summary of the feed itself changes how feedparser reads the first entry after
# it, and no other one. This one stands in when the feed's first is left out.
_BLANK_ENTRY = b'<item xmlns=""/>'


class FeedTooLargeError(ValueError):
    """The feed can only be read whole, and is too large for that."""

    def __init__(self):
        super().__init__(
            f"it is larger than {MAX_PARSED_BYTES // 1024**2} MB"
            " and has errors or unusual markup"
        )


def read_feed(content: bytes, since: datetime | None = None) -> dict[str, Any]:
    """The ``entries`` of a feed, each with the ENTRY_FIELDS feedparser found.

    With *since*, entries dated before it are left out, and so are most without a
    date, which ``undated`` counts. Raises a ``ValueError`` if *content* is not a
    feed, and a ``FeedTooLargeError`` if it is one that can't be read safely."""
    mark, encodings = encodings_of(content, MAX_FEED_PREAMBLE_BYTES)
    for encoding in encodings:
        utf8, start = content, mark
        if not is_utf8(encoding):
            utf8, start = to_utf8(content, mark, encoding), 0
        if utf8 is None:
            continue
        # An element starting at the limit still fits: "<" and one more
        limit = start + MAX_FEED_PREAMBLE_BYTES + 2
        element = _FIRST_ELEMENT.search(utf8, start, limit)
        head = _as_declared_utf8(utf8[start : element.start()]) if element else b""
        if element and (feed := _read_in_parts(head, utf8, element.start(), since)):
            return feed
        # expat refuses text that isn't UTF-8, so nothing has looked before now
        if utf8 is content and not holds_utf8(content, mark):
            continue
        if not element:
            raise ValueError(f"No element in its first {MAX_FEED_PREAMBLE_BYTES} bytes")
        return _read_whole(head, utf8, element.start())
    raise ValueError("In no known encoding")


def _read_in_parts(
    head: bytes, utf8: bytes, start: int, since: datetime | None
) -> dict[str, Any] | None:
    """None if the feed has errors, or its entries can't be told apart safely."""
    scan = FeedScan(utf8, start, since)
    try:
        scan.run(head)
    except (expat.ExpatError, InDoubtError):
        return None
    parts = _parts(scan, utf8, start)
    if parts is None:
        return None

    version, entries = "", []
    for part in parts:
        feed = feedparser.parse(io.BytesIO(b"".join(part)))
        if feed.bozo:
            return None
        version = version or feed.version
        blanks = sum(piece is _BLANK_ENTRY for piece in part)
        entries += _with_fields(feed.entries[blanks:])
    _check_is_feed(version, scan.seen)
    return {"entries": entries, "undated": scan.undated}


def _parts(
    scan: FeedScan, utf8: bytes, start: int
) -> list[list[bytes | memoryview]] | None:
    """What to give feedparser: feeds with the same start and end as this one, and
    some of its entries each. None if one of them would be too large."""
    body = memoryview(utf8)
    opening = [_DECLARATION, b"\n", body[start : scan.first_entry]]
    closing = body[scan.last_end :]
    frame = len(opening[-1]) + len(closing)
    # Every part repeats the frame, so a part holds at least as much besides
    longest = frame + max(PART_BYTES, frame)

    parts: list[list[bytes | memoryview]] = [[*opening]]
    size = largest = frame
    for ranges in scan.kept:
        length = sum(end - begin for begin, end in ranges)
        if scan.divisible and size > frame and size + length > longest:
            parts.append([*opening])
            size = frame
        if size == frame and ranges[0][0] != scan.first_entry:
            parts[-1].append(_BLANK_ENTRY)
        parts[-1] += [body[begin:end] for begin, end in ranges]
        size += length
        largest = max(largest, size)
    for part in parts:
        part.append(closing)
    return parts if largest <= MAX_PARSED_BYTES else None


def _read_whole(head: bytes, utf8: bytes, start: int) -> dict[str, Any]:
    size = len(utf8) - start
    # Counting goes over the feed once for every entity, so a small one only
    if size > MAX_PARSED_BYTES or size + _declared_text(head, utf8) > MAX_PARSED_BYTES:
        raise FeedTooLargeError
    # A stream, because feedparser opens a bytes or str value as a file. The line
    # break keeps its search for an encoding, on the first line, off the feed.
    body = io.BytesIO(b"".join([head, b"\n", memoryview(utf8)[start:]]))
    feed = feedparser.parse(body)
    _check_is_feed(feed.version, len(feed.entries))
    return {"entries": _with_fields(feed.entries), "undated": 0}


def _declared_text(head: bytes, utf8: bytes) -> int:
    """The bytes of what feedparser puts in place of the entities *head* declares.
    It leaves out those that use another one."""
    _, _, entities = replace_doctype(head + b"<a")
    return sum(
        utf8.count(f"&{name};".encode()) * len(text.encode())
        for name, text in entities.items()
    )


def _with_fields(entries: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {field: entry[field] for field in ENTRY_FIELDS if field in entry}
        for entry in entries
    ]


def _check_is_feed(version: str, entries: int) -> None:
    # A web page parses as well, into a feed of no known version
    if not version and not entries:
        raise ValueError("Not a feed of a known version")


def _as_declared_utf8(head: bytes) -> bytes:
    """*head* saying that it is UTF-8, as feedparser rewrites it."""
    if declaration := _XML_DECLARATION.match(head):
        return _DECLARATION + head[declaration.end() :]
    return _DECLARATION + b"\n" + head
