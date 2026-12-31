"""Reading a server's ``WWW-Authenticate`` header for the link to its OAuth
Protected Resource Metadata, and deciding whether to believe what it links to
(RFC 9728 §3.3 and §5.1)."""

import re
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import ParseResult, urlparse, urlsplit

from backend.util.request import ALLOWED_SCHEMES

_DEFAULT_PORTS = {"http": "80", "https": "443"}
_TOKEN = r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+"
# A scheme name, or a parameter with its value. A quote that is never closed
# still matches, with an empty ``closed``, so a scan never restarts inside it.
_ITEM_RE = re.compile(
    rf"(?P<name>{_TOKEN})"
    r"(?:\s*=\s*(?:"
    r'"(?P<quoted>(?:[^"\\]|\\.)*)(?P<closed>"?)'
    r'|(?P<bare>[^\s,"]+)'
    r"))?"
)


def resource_metadata_url(headers: Iterable[str]) -> str | None:
    """The first ``resource_metadata`` a Bearer challenge names in *headers*,
    the values of a reply's ``WWW-Authenticate`` headers."""
    for header in headers:
        url = _bearer_resource_metadata(header)
        if url:
            return url
    return None


def is_safe_metadata_url(url: str, server_url: str) -> bool:
    """Whether *url* may be fetched for *server_url*: an absolute https URL, or
    an http one when the server itself is reached over http. Which addresses
    it may resolve to is up to ``Requests``."""
    try:
        parsed = urlparse(url)
        has_host = bool(parsed.hostname)
    except ValueError:
        return False
    schemes = {"https", urlparse(server_url).scheme.lower()}
    return has_host and parsed.scheme.lower() in schemes


def keeps_https(url: str) -> Callable[[ParseResult], ParseResult] | None:
    """A check for ``Requests`` to make of every hop of a request to *url*: one
    that starts on https is never redirected off it."""
    if urlparse(url).scheme.lower() != "https":
        return None

    def check(hop: ParseResult) -> ParseResult:
        if hop.scheme.lower() != "https":
            raise ValueError("A request to an https URL was redirected off https")
        return hop

    return check


def describes_server(metadata: dict[str, Any], server_url: str) -> bool:
    """Whether metadata found through a challenge is usable for *server_url*.

    The link may point anywhere, so RFC 9728 §3.3 has the document name the
    very URL the client requested, or not be used at all. A document at a
    well-known URL is already tied to the server by where it was found, and
    many name the whole origin, so the origin is all that has to match there.
    """
    resource = metadata.get("resource")
    if not first_authorization_server(metadata) or not isinstance(resource, str):
        return False
    try:
        return _canonical_resource(resource) == _canonical_resource(server_url)
    except ValueError:
        return False


def first_authorization_server(metadata: dict[str, Any] | None) -> str | None:
    """The authorization server to use of those the metadata lists, if it lists
    any the way RFC 9728 §2 has it: an array of URLs."""
    servers = (metadata or {}).get("authorization_servers")
    if not isinstance(servers, list) or not servers:
        return None
    return servers[0] if is_http_url(servers[0]) else None


def is_http_url(url: Any) -> bool:
    """Whether *url* is an absolute http(s) URL with a host. Which addresses it
    may resolve to is up to ``validate_url_host`` and ``Requests``."""
    if not isinstance(url, str):
        return False
    try:
        parsed = urlparse(url)
        # Reading the port is what checks it.
        parsed.port
        return parsed.scheme in ALLOWED_SCHEMES and bool(parsed.hostname)
    except ValueError:
        # A malformed authority, e.g. an unclosed IPv6 bracket.
        return False


def url_origin(url: str) -> tuple[str, str]:
    """*url*'s scheme and host, lowercased and without the default port."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = parsed.netloc.lower()
    # An explicit default port names the same origin as an absent one, so
    # ``https://host:443`` must not read as a different server to ``https://host``.
    default_port = _DEFAULT_PORTS.get(scheme)
    if default_port and host.endswith(f":{default_port}"):
        host = host[: -len(default_port) - 1]
    return scheme, host


def _bearer_resource_metadata(header: str) -> str | None:
    scheme = ""
    for item in _ITEM_RE.finditer(header):
        quoted, bare = item["quoted"], item["bare"]
        if quoted is None and bare is None:
            scheme = item["name"].lower()
            continue
        if quoted is not None and not item["closed"]:
            return None
        if scheme == "bearer" and item["name"].lower() == "resource_metadata":
            return bare if quoted is None else re.sub(r"\\(.)", r"\1", quoted)
    return None


def _canonical_resource(url: str) -> tuple[tuple[str, str], str, str]:
    """*url* for comparison. A trailing slash is ignored because server URLs
    are stored without the one a user may have pasted."""
    # ``urlparse`` would split ``;params`` off the path.
    parsed = urlsplit(url)
    return url_origin(url), parsed.path.rstrip("/"), parsed.query
