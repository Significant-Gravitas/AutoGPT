"""The web addresses a run that nobody watches may open.

What such a run reads can ask it to open an address, and an address can carry what it
read before to whoever answers there. So it opens only those it was given word for
word: by its instructions, by a search result, or by a page reached from those. Never
one it put together itself, and never one that a connected account's data named.
"""

import re
from collections.abc import Iterator
from html import unescape
from typing import Any
from urllib.parse import urljoin

from backend.integrations.mcp_catalog import get_mcp_catalog_entry_for_url

_WITH_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*://\S+", re.IGNORECASE)
_ON_A_PAGE = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
# As people write them: example.com/news.
_BARE = re.compile(
    r"(?<![\w@/.-])(?:[\w-]+\.)+[a-z]{2,}(?::\d+)?(?:[/?#][^\s<>\"'`]*)?", re.IGNORECASE
)
# A link in the text of a page or in its HTML, which may leave out the page's own host.
_LINK = re.compile(
    r"\]\(\s*<?([^\s<>\"]+)|\b(?:href|src)\s*=\s*[\"']([^\"'<>]+)", re.IGNORECASE
)
# What can follow an address in a text without being part of it.
_AFTER_IT = ".,;:!?)]}>*_|'\""
_EMAIL = re.compile(r"[^\s/?#@:%]+@[^\s/?#@:%]+")
_WORDS = re.compile(r"[A-Z]?[a-z]+|[A-Z]+")
_NAMES_ONE = frozenset(
    {
        "address",
        "addresses",
        "domain",
        "domains",
        "endpoint",
        "feed",
        "feeds",
        "host",
        "hostname",
        "href",
        "link",
        "links",
        "origin",
        "rss",
        "server",
        "site",
        "sites",
        "uri",
        "uris",
        "url",
        "urls",
        "webpage",
        "webpages",
        "website",
        "websites",
    }
)
# Of the platform itself, which opens nothing on the web.
_THE_PLATFORMS = ("workspace://", "data:")


def names_an_address(field: str) -> bool:
    """Whether an input called this is one that the address to open goes in."""
    return any(word.lower() in _NAMES_ONE for word in _WORDS.findall(field))


class GivenAddresses:
    def __init__(self) -> None:
        self._given: set[str] = set()

    def add_from(self, text: str, *, page: str | None = None) -> None:
        """Every address in *text*, which is that of the page at *page*, if of one."""
        for pattern in (_ON_A_PAGE, _BARE):
            for match in pattern.finditer(text):
                self.add(match.group())
        if page is None:
            return
        for match in _LINK.finditer(text):
            try:
                self.add(urljoin(page, unescape(match.group(1) or match.group(2))))
            except ValueError:
                continue  # not an address after all

    def add(self, address: str) -> None:
        for written in (address, unescape(address)):
            for one in _ends(written):
                self._given.update((_bare(one), _lower_host(_bare(one))))

    def not_given(
        self, args: Any, *, own_hosts: frozenset[str] = frozenset()
    ) -> str | None:
        """The first address in a call's *args* that nothing gave and that isn't at one
        of *own_hosts*, or None."""
        for address in _addresses(args):
            if _host(_bare(address)) not in own_hosts and not self._has(address):
                return address
        return None

    def not_given_in_query(self, query: str) -> str | None:
        """The same for a search, whose provider may open what it finds in the words.
        The name of a site alone is what people search for."""
        found = [m.group() for m in _WITH_SCHEME.finditer(query)]
        found += [m.group() for m in _BARE.finditer(query) if _says_more(m.group())]
        return next((a for a in found if not self._has(a)), None)

    def _has(self, address: str) -> bool:
        if get_mcp_catalog_entry_for_url(address) is not None:
            return True
        return any(_bare(one) in self._given for one in _ends(address))


def _addresses(value: Any, *, named: bool = False) -> Iterator[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _addresses(str(key))
            yield from _addresses(item, named=names_an_address(str(key)))
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _addresses(item, named=named)
    elif isinstance(value, str):
        text = value.strip()
        if text.lower().startswith(_THE_PLATFORMS) and len(text.split()) == 1:
            return
        if (named and _could_be_one(text)) or text.startswith("//"):
            # Whole: what follows a space or a quote would be opened with it.
            yield text
            return
        if _BARE.fullmatch(text) and _says_more(text):
            yield text
            return
        for match in _WITH_SCHEME.finditer(text):
            if not match.group().lower().startswith(_THE_PLATFORMS):
                yield match.group()


def _says_more(address: str) -> bool:
    """Than the name of a site: a page of it, or a part of it by its own name."""
    host = _host(address)
    return host != address or host.removeprefix("www.").count(".") > 1


def _could_be_one(text: str) -> bool:
    if not text or _EMAIL.fullmatch(text):
        return False
    first = text.split()[0]
    return not first.isascii() or any(mark in first for mark in "./:%")


def _ends(address: str) -> Iterator[str]:
    """*address*, and each time without the last mark that may not belong to it."""
    address = address.strip()
    while address:
        yield address
        if address[-1] not in _AFTER_IT:
            return
        address = address[:-1]


def _bare(address: str) -> str:
    without = re.sub(r"^https?://", "", address, flags=re.IGNORECASE)
    host = without.removesuffix("/")
    return host if "/" not in host else without


def _host(address: str) -> str:
    return re.split(r"[/?#]", address, maxsplit=1)[0]


def _lower_host(address: str) -> str:
    host = _host(address)
    return host.lower() + address[len(host) :]
