from datetime import datetime, timezone
from typing import Any
from xml.parsers import expat

# Internal to feedparser, so re-check it on a version bump
from feedparser.datetimes import _parse_date

from backend.util.feed.elements import MAX_NAMES, InDoubtError, Kind, Kinds
from backend.util.feed.namespaces import FeedNamespaces

CHUNK_BYTES = 256 * 1024
# Far past any real feed. Each keeps the memory of the scan small.
MAX_RANGES = 100_000
MAX_DEPTH = 500
MAX_TOKEN_BYTES = 8 * 1024 * 1024
MAX_DATE_LENGTH = 200
MAX_DATE_PIECES = 10


class FeedScan:
    """One pass over a feed, which finds what of it feedparser has to read. Raises an
    ``InDoubtError`` when that could be all of it, and expat's error if it has one."""

    def __init__(self, utf8: bytes, start: int, since: datetime | None):
        self.seen = self.undated = 0
        self.first_entry = self.last_end = start
        # The bytes to read between those two, by entry
        self.kept: list[list[tuple[int, int]]] = []
        # Whether feedparser can read a kept entry without the ones before it
        self.divisible = True

        self._utf8, self._start, self._since = utf8, start, since
        self._offset = self._ranges = 0
        self._kinds = Kinds()
        self._namespaces = FeedNamespaces()
        self._plain_attributes: set[str] = set()

        # The depth of these when open. Each is inside the ones before it, and
        # _watched is the innermost.
        self._roots = self._entry = self._text = self._watched = 0
        self._depth = self._feed = 0

        self._text_kind = self._text_start = 0
        self._xhtml = False
        self._date: list[str] = []

        self._entry_start = 0
        self._wanted = self._dated = self._described = False
        self._full_texts: list[tuple[int, int]] = []

        # What feedparser remembers from outside the entries
        self._changed = self._has_image = self._has_summary = False
        self._texts_between = False
        self._changed_at = -1
        # After an entry, this does no harm unless another one follows
        self._doubtful = False

        self._names: dict[str, str] = {}
        self._parser = parser = expat.ParserCreate(None, " ", self._names)
        parser.namespace_prefixes = True
        parser.buffer_text = True
        parser.StartDoctypeDeclHandler = self._doctype
        parser.StartNamespaceDeclHandler = self._namespace
        parser.StartElementHandler = self._open
        parser.EndElementHandler = self._close

    def run(self, head: bytes) -> None:
        """*head* is what to read before the first element."""
        parser, body = self._parser, memoryview(self._utf8)
        self._offset = self._start - len(head)
        parser.Parse(head, False)
        for at in range(self._start, len(body), CHUNK_BYTES):
            if at - self._at() > MAX_TOKEN_BYTES or len(self._names) > MAX_NAMES:
                raise InDoubtError
            parser.Parse(body[at : at + CHUNK_BYTES], False)
        parser.Parse(b"", True)

    def _at(self) -> int:
        return self._parser.CurrentByteIndex + self._offset

    def _doctype(self, *_: Any) -> None:
        # feedparser rewrites it, and keeps only some of its entities
        raise InDoubtError

    def _namespace(self, prefix: str | None, uri: str | None) -> None:
        if uri and self._namespaces.declare(prefix, uri):
            if self._entry or self.seen:
                raise InDoubtError
            # Comes before its element, which can still be the first entry
            self._changed_at = self._at()

    def _open(self, name: str, attributes: dict[str, str]) -> None:
        self._depth = depth = self._depth + 1
        kind = self._kinds[name]
        if kind or self._text or depth > MAX_DEPTH:
            self._open_special(kind, depth, attributes)
        if attributes and not self._plain_attributes.issuperset(attributes):
            self._note_attributes(attributes)

    def _close(self, name: str) -> None:
        depth = self._depth
        self._depth = depth - 1
        if depth != self._watched:
            return
        if self._text:
            self._watched = self._entry or self._roots
            self._text = 0
            self._close_text()
        elif self._entry:
            self._watched = self._roots
            self._entry = 0
            self._close_entry()
        else:
            self._watched = self._roots = depth - 1
            self._changed = True
            if depth == self._feed:
                self._feed = 0

    def _open_special(self, kind: int, depth: int, attributes: dict[str, str]) -> None:
        if depth > MAX_DEPTH:
            raise InDoubtError
        if self._text:
            if not self._xhtml or kind != Kind.XHTML:
                raise InDoubtError
        elif kind & Kind.TEXT:
            self._open_text(kind, depth, attributes)
        elif kind == Kind.DATE:
            self._open_date(depth)
        elif kind == Kind.ENTRY:
            self._open_entry(depth)
        elif kind & Kind.ROOT:
            self._open_root(kind, depth)
        elif kind == Kind.IN_DOUBT:
            self._wanted = True
        elif kind & Kind.IN_DOUBT:
            if self._entry or kind & Kind.ENTRY:
                raise InDoubtError
            self._doubtful = bool(self.seen)
        elif kind & Kind.IMAGE and not self._entry:
            self._open_image(kind, attributes)

    def _open_text(self, kind: int, depth: int, attributes: dict[str, str]) -> None:
        self._text = self._watched = depth
        self._text_kind = Kind.TEXT
        content_type = attributes.get("type", "").lower()
        self._xhtml = content_type in ("xhtml", "application/xhtml+xml")
        if self._entry:
            if kind != Kind.TEXT and self._entry == depth - 1:
                self._text_kind = kind
                self._text_start = self._at()
        elif self.seen:
            # It can change how the next entry is read, and how is up to that text
            # alone only if the feed has a summary already
            self._texts_between = True
            self._changed = self._changed or not self._has_summary
        elif kind & Kind.SUMMARY and self._feed and self._feed == depth - 1:
            self._has_summary = True

    def _open_date(self, depth: int) -> None:
        if not self._entry:
            return
        if self._entry != depth - 1:
            self._wanted = True
            return
        self._dated = True
        self._text = self._watched = depth
        self._text_kind = Kind.DATE
        self._xhtml = False
        if not self._wanted:
            self._parser.CharacterDataHandler = self._add_to_date

    def _open_root(self, kind: int, depth: int) -> None:
        if self._entry:
            raise InDoubtError
        if self._roots == depth - 1:
            self._roots = self._watched = depth
            if kind & Kind.FEED:
                self._feed = depth
        self._changed = True
        if kind & Kind.SURE:
            self._namespaces.has_version = True

    def _open_image(self, kind: int, attributes: dict[str, str]) -> None:
        if self.seen and kind & Kind.SURE:
            self._doubtful = True
        if not self._has_image:
            self._changed = True
            self._has_image = bool(kind & Kind.SURE or attributes.get("href"))

    def _note_attributes(self, attributes: dict[str, str]) -> None:
        for name in attributes:
            if "lastmod" in name.lower():
                self._wanted = True
            elif "base" not in name.lower():
                if len(self._plain_attributes) < MAX_NAMES:
                    self._plain_attributes.add(name)
            elif self._entry:
                # feedparser can go on using an xml:base after its element
                self._wanted = True
                self.divisible = False
            else:
                self._changed = True

    def _open_entry(self, depth: int) -> None:
        start = self._entry_start = self._at()
        if self._entry or self._roots != depth - 1:
            raise InDoubtError
        if self._doubtful or self._changed_at == start:
            raise InDoubtError
        self._wanted = self._since is None
        if not self.seen:
            self.first_entry = self.last_end = start
        elif self._changed:
            # With its entry, whose end is where feedparser forgets some of it
            self._wanted = True
            self._keep([(self.last_end, start)])
            self.divisible = False
        elif self._texts_between:
            self._entry_start = self.last_end
        self._changed = self._texts_between = False
        self._entry = self._watched = depth
        self._dated = self._described = False
        self._full_texts.clear()

    def _close_entry(self) -> None:
        self.seen += 1
        self.last_end = self._end_of_entry()
        if self._wanted:
            # feedparser cleans the full text of an entry as well, but where there
            # is a description, that is the summary
            ranges, start = [], self._entry_start
            for text_start, text_end in self._full_texts if self._described else ():
                ranges.append((start, text_start))
                start = text_end
            self._keep([*ranges, (start, self.last_end)])
        elif not self._dated:
            self.undated += 1

    def _end_of_entry(self) -> int:
        """expat is at the end tag, or past the entry if that is a single tag. Only
        a root can end there then, so the name in the end tag tells which it is."""
        at = self._at()
        if self._utf8[at : at + 2] != b"</":
            return at
        end = self._utf8.index(b">", at) + 1
        name = self._utf8[at:end].rstrip(b"> \t\r\n").rpartition(b":")[2].lower()
        return end if name.endswith((b"item", b"entry")) else at

    def _keep(self, ranges: list[tuple[int, int]]) -> None:
        self._ranges += len(ranges)
        if self._ranges > MAX_RANGES:
            raise InDoubtError
        self.kept.append(ranges)

    def _close_text(self) -> None:
        if self._text_kind == Kind.DATE:
            self._parser.CharacterDataHandler = None
            self._wanted = self._wanted or not self._is_old("".join(self._date))
            self._date.clear()
        elif self._text_kind & Kind.DESCRIPTION:
            self._described = True
        elif self._text_kind & Kind.FULL_TEXT:
            end = self._at()
            start = self._utf8.index(b">", self._text_start) + 1
            tag = self._utf8[self._text_start : start]
            # An attribute can hold a ">" of its own
            has_attributes = b'"' in tag or b"'" in tag
            if len(self._full_texts) > MAX_RANGES:
                raise InDoubtError
            if start < end and not has_attributes:
                self._full_texts.append((start, end))

    def _add_to_date(self, text: str) -> None:
        if len(self._date) < MAX_DATE_PIECES:
            self._date.append(text)
        else:
            self._wanted = True

    def _is_old(self, text: str) -> bool:
        """False as well for a date only feedparser itself can make sense of."""
        text = text.strip()
        if self._since is None or len(text) > MAX_DATE_LENGTH or not text.isascii():
            return False
        date = _parse_date(text)
        try:
            return date is not None and (
                datetime(*date[:6], tzinfo=timezone.utc) < self._since
            )
        except ValueError:
            return False
