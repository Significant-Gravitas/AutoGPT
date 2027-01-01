"""The web addresses a run that nobody watches may open.

What such a run reads can ask it to open an address, and an address can carry what it
read before to whoever answers there. So it opens only those it was given word for
word: by its instructions, by a search result, or by a page reached from those. Never
one it put together itself, and never one that a connected account's data named.

What a call says is compared whole, as it would be opened: a mark after a given address
is already another one. Only where addresses are picked out of a text are the marks
after them left off, since a text ends its sentences with them.
"""

import json
import re
from collections.abc import Iterator
from html import unescape
from typing import Any
from urllib.parse import urljoin

from backend.integrations.mcp_catalog import get_mcp_catalog_entry_for_url
from backend.util.file import is_data_uri

_WITH_SCHEME = re.compile(r"(?<![a-z0-9+.-])[a-z0-9+.-]+://\S+", re.IGNORECASE)
_ON_A_PAGE = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)
# As people write them: example.com/news.
_BARE = re.compile(
    r"(?<![\w@/.-])(?:[\w-]+\.)+[a-z]{2,}(?::\d+)?(?:[/?#][^\s<>\"'`]*)?", re.IGNORECASE
)
# A link in the text of a page or in its HTML, which may leave out the page's own host.
_LINK = re.compile(
    r"\]\(\s*<?([^\s<>\"]+)|\b(?:href|src)\s*=\s*[\"']([^\"'<>]+)", re.IGNORECASE
)
_A_FILES_NAME = re.compile(
    r"[^/?#:]+\.(?:csv|docx?|html?|jpe?g|json|md|pdf|png|pptx?|tsv|txt|xlsx?|ya?ml)",
    re.IGNORECASE,
)
# What can follow an address in a text without being part of it.
_AFTER_IT = ".,;:!?)]}>*_|'\""
# A text ends its sentence with a few. With more, it is with all of them or none.
_FEW_MARKS = 8
# What a text begins with that a request would open whole, spaces and all.
_BEGINS_WITH_ONE = re.compile(
    r"(?:[a-z][a-z0-9+.-]*:)?//|(?:[\w-]+\.)+[a-z]{2,}(?::\d+)?[/?#]", re.IGNORECASE
)
# A host can be written as one number.
_NUMBER = re.compile(r"0x[0-9a-f]+|\d{8,}", re.IGNORECASE)
_EMAIL = re.compile(r"[^\s/?#@:%]+@[^\s/?#@:%]+")
_MAIL_WORDS = frozenset({"email", "emails", "mail"})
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
_THE_PLATFORMS = "workspace://"


def names_an_address(field: str) -> bool:
    """Whether an input called this is one that the address to open goes in."""
    return any(word.lower() in _NAMES_ONE for word in _WORDS.findall(field))


def _names_a_mailbox(field: str) -> bool:
    return any(word.lower() in _MAIL_WORDS for word in _WORDS.findall(field))


def addresses_in(text: str) -> list[str]:
    """The addresses somebody wrote in *text*, each once, without the marks after them,
    and without what is more likely a file's name."""
    found = [m.group() for m in _ON_A_PAGE.finditer(text)]
    found += [m.group() for m in _BARE.finditer(text)]
    written = dict.fromkeys(one.rstrip(_AFTER_IT) for one in found)
    return [one for one in written if not _A_FILES_NAME.fullmatch(one)]


class GivenAddresses:
    def __init__(self) -> None:
        self._given: set[str] = set()

    def add_from(self, text: str, *, page: str | None = None) -> None:
        """Every address in *text*, which is that of the page at *page*, if of one."""
        for pattern in (_ON_A_PAGE, _BARE):
            for match in pattern.finditer(text):
                for one in _ends(match.group()):
                    if not _A_FILES_NAME.fullmatch(one):
                        self.add(one)
        if page is None:
            return
        for match in _LINK.finditer(text):
            try:
                link = urljoin(page, unescape(match.group(1) or match.group(2)))
                for one in _ends(link):
                    self.add(one)
            except ValueError:
                continue  # not an address after all

    def add(self, address: str) -> None:
        for written in (address.strip(), unescape(address.strip())):
            self._given.update((_bare(written), _lower_host(_bare(written))))

    def not_given(
        self, args: Any, *, own_hosts: frozenset[str] = frozenset()
    ) -> str | None:
        """The first address in a call's *args* that nothing gave and that isn't at one
        of *own_hosts*, or None."""
        for address in _addresses(args):
            if _host(_bare(address)) not in own_hosts and not self.has(address):
                return address
        return None

    def not_given_in_query(self, query: str) -> str | None:
        """The same for a search, whose provider may open what it finds in the words.
        The name of a site alone is what people search for."""
        query = _slashes(query)
        found = [m.group() for m in _WITH_SCHEME.finditer(query)]
        # A mailbox names a host as well.
        bare = _BARE.finditer(query.replace("@", " "))
        found += [m.group() for m in bare if _says_more(m.group())]
        return next((a for a in found if not self.has(a)), None)

    def has(self, address: str) -> bool:
        """Whether *address*, as it stands there, was given."""
        if "@" in _host(_bare(_slashes(address))):
            return False  # who one says one is goes to the host as well
        if get_mcp_catalog_entry_for_url(address) is not None:
            return True
        return _bare(address.strip()) in self._given


def _addresses(value: Any, *, field: str = "") -> Iterator[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _addresses(str(key))
            yield from _addresses(item, field=str(key))
    elif isinstance(value, (list, tuple, set)):
        for item in value:
            yield from _addresses(item, field=field)
    elif isinstance(value, str):
        text = _slashes(value)
        if text.lower().startswith(_THE_PLATFORMS) and len(text.split()) == 1:
            return
        if text[:1] in ("{", "["):
            try:
                yield from _addresses(json.loads(text), field=field)
            except ValueError:
                pass  # a text after all
        if (
            (names_an_address(field) and _could_be_one(text, field))
            or _BEGINS_WITH_ONE.match(text)
            or is_data_uri(text)
        ):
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


def _could_be_one(text: str, field: str) -> bool:
    if not text:
        return False
    if _names_a_mailbox(field) and _EMAIL.fullmatch(text):
        return False
    first = text.split()[0]
    return (
        not first.isascii()
        or any(mark in first for mark in "./:%@")
        or _NUMBER.fullmatch(first) is not None
    )


def _slashes(text: str) -> str:
    """*text* as a request reads it, to which a backslash is a slash."""
    return text.strip().replace("\\", "/")


def _ends(address: str) -> Iterator[str]:
    """*address*, and each time without the last mark that may not belong to it."""
    address = address.strip()
    bare = address.rstrip(_AFTER_IT)
    marks = len(address) - len(bare)
    if marks > _FEW_MARKS:
        yield from (address, bare)
        return
    for left in range(marks, -1, -1):
        yield bare + address[len(bare) : len(bare) + left]


def _bare(address: str) -> str:
    without = re.sub(r"^https?://", "", address, flags=re.IGNORECASE)
    host = without.removesuffix("/")
    return host if "/" not in host else without


def _host(address: str) -> str:
    return re.split(r"[/?#]", address, maxsplit=1)[0]


def _lower_host(address: str) -> str:
    host = _host(address)
    return host.lower() + address[len(host) :]
