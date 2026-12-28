from backend.util.feed.elements import MAX_NAMES, InDoubtError, prefix_of

_VERSION_NAMESPACES = {
    "http://my.netscape.com/rdf/simple/0.9/",
    "http://purl.org/rss/1.0/",
    "http://www.w3.org/2005/atom",
}


class FeedNamespaces:
    """The namespaces a feed has declared so far. feedparser never forgets one, which
    does no harm as long as each has one name, no name has two, and none that sets
    the version of the feed is declared by an entry."""

    def __init__(self):
        self.has_version = False
        self._declared: set[tuple[str | None, str]] = set()
        self._meanings: dict[str, str | None] = {}

    def declare(self, prefix: str | None, uri: str) -> bool:
        """Whether an entry could change the feed by declaring this."""
        if (prefix, uri) in self._declared:
            return False
        if len(self._declared) >= MAX_NAMES:
            raise InDoubtError
        self._declared.add((prefix, uri))

        known = prefix_of(uri)
        meaning = uri if known is None else f" {known}"
        for name in filter(None, (prefix, known)):
            if self._meanings.setdefault(name, meaning) != meaning:
                raise InDoubtError
        has_two_names = known is None and (
            self._meanings.setdefault(f" {uri}", prefix) != prefix
        )
        sets_version = not self.has_version and uri.lower() in _VERSION_NAMESPACES
        self.has_version = self.has_version or sets_version
        return has_two_names or sets_version
