"""What the elements of a feed mean to feedparser, as far as leaving out the entry
they are in goes. Internal to feedparser, so re-check it on a version bump."""

from feedparser.mixin import _FeedParserMixin

# Far past any real feed: it keeps the table of names small.
MAX_NAMES = 10_000


class Kind:
    """Flags. Plain integers, because the scan checks them for every element."""

    PLAIN = 0
    # Reads the markup inside it as text, and loses count unless that is XHTML
    TEXT = 1
    DESCRIPTION = 2
    FULL_TEXT = 4
    SUMMARY = 8
    DATE = 16
    ENTRY = 32
    ROOT = 64  # what entries are in
    FEED = 128  # the root with what is said of the feed itself
    # One outside the entries changes where those inside them end up
    IMAGE = 256
    XHTML = 512
    IN_DOUBT = 1024
    # A root that sets the version, or an image that is always stored
    SURE = 2048


class InDoubtError(Exception):
    """What an entry means could depend on another one."""


_PREFIXES = {uri.lower(): prefix for uri, prefix in _FeedParserMixin.namespaces.items()}
# feedparser fills this with the same the first time it is used, which two threads
# with the first two feeds would do at once, one of them reading it half full.
_FeedParserMixin._matchnamespaces.update(_PREFIXES)

_DATES = {
    *("issued", "lastbuilddate", "modified", "pubdate", "published", "updated"),
    *("dc:date", "dcterms:issued", "dcterms:modified"),
}
_DATE_NAMES = {tag.rpartition(":")[2] for tag in _DATES}
_TEXT_NAMES = {
    *("abstract", "body", "browserfriendly", "content", "copyright", "description"),
    *("encoded", "fullitem", "info", "rights", "subtitle", "summary", "tagline"),
    "title",
}
_KINDS = dict.fromkeys(_DATES, Kind.DATE) | {
    "item": Kind.ENTRY,
    "entry": Kind.ENTRY,
    "channel": Kind.ROOT | Kind.FEED,
    "feed": Kind.ROOT | Kind.FEED | Kind.SURE,
    "rdf:rdf": Kind.ROOT,
    "rss": Kind.ROOT | Kind.SURE,
    "description": Kind.TEXT | Kind.DESCRIPTION,
    "content:encoded": Kind.TEXT | Kind.FULL_TEXT | Kind.SUMMARY,
    "summary": Kind.TEXT | Kind.SUMMARY,
    "itunes:summary": Kind.TEXT | Kind.SUMMARY,
    "media:content": Kind.PLAIN,
    "image": Kind.IMAGE | Kind.SURE,
    "itunes:image": Kind.IMAGE,
    "itunes:link": Kind.IMAGE,
    "textinput": Kind.IMAGE | Kind.IN_DOUBT,
}


def prefix_of(uri: str) -> str | None:
    """The prefix feedparser gives a namespace, whatever the feed calls it."""
    uri = uri.lower()
    return "" if "backend.userland.com/rss" in uri else _PREFIXES.get(uri)


class Kinds(dict[str, int]):
    """The kind of an element by its name from expat, "[namespace ]name[ prefix]"."""

    def __missing__(self, name: str) -> int:
        parts = name.split()
        if len(self) >= MAX_NAMES or len(parts) > 3:
            raise InDoubtError
        self[name] = kind = _kind_of(parts)
        return kind


def _kind_of(parts: list[str]) -> int:
    prefix = prefix_of(parts[0]) if len(parts) > 1 else ""
    local = parts[min(len(parts) - 1, 1)].lower()
    tag = f"{prefix}:{local}" if prefix else local
    if prefix is not None and tag in _KINDS:
        return _KINDS[tag]
    if local in _TEXT_NAMES:
        return Kind.TEXT
    if prefix == "xhtml":
        return Kind.XHTML
    # What is left of a namespace feedparser doesn't know goes by the feed's own
    # prefix, or by the name alone if there is none
    unknown = prefix is None
    if local.endswith("_parsed") or unknown and local in _DATE_NAMES:
        return Kind.IN_DOUBT
    if unknown and local in ("image", "link"):
        return Kind.IMAGE
    if unknown and len(parts) == 2 and tag in _KINDS:
        return Kind.ENTRY | Kind.IN_DOUBT
    return Kind.PLAIN
