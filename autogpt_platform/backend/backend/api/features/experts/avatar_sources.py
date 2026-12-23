"""Which addresses on this site are pictures an expert may have.

The frontend draws an expert's picture by the same rule
(``ExpertAvatar/sources.ts`` and ``lib/store-media.ts``).
"""

import re
from ipaddress import ip_address
from urllib.parse import unquote, urlsplit

import idna

from backend.util.settings import Settings

settings = Settings()

# The folders of the frontend's ``public`` that hold experts' pictures, past and
# present.
_BUNDLED = re.compile(
    r"/(?:autogpt-characters|avatars|experts)(?:/[A-Za-z0-9_-][A-Za-z0-9_.-]*)+"
    r"\.(?:webp|png|jpe?g|gif|svg)"
)
# The routes that serve what people upload.
_UPLOADED = re.compile(
    r"(?P<folder>.*)/api/store/(?:submissions/)?media/[A-Za-z0-9_-][A-Za-z0-9_.-]*"
    r"/images/[A-Za-z0-9_-][A-Za-z0-9_.-]*"
)


def is_known_picture(url: str) -> bool:
    """Whether *url*, a path here or a full address of this site, is a picture
    that ships with the app or one uploaded here."""
    address = urlsplit(url)
    if address.query or address.fragment:
        return False
    if _BUNDLED.fullmatch(address.path):
        return True
    upload = _UPLOADED.fullmatch(address.path)
    if upload is None:
        return False
    # The API's own address, or the frontend's, which passes uploads on to it.
    config = settings.config
    frontend = _origin(config.frontend_base_url)
    return (_origin(url) if address.netloc else frontend, upload["folder"]) in {
        (_origin(config.platform_base_url), _folder(config.platform_base_url)),
        (frontend, ""),
        (frontend, "/api/proxy"),
    }


def is_own_host(host: str) -> bool:
    """Whether a browser would take *host* to this site or its API. One that no
    browser would read either is held to the same rule."""
    name = _as_a_browser_reads(host)
    return name is None or name in {
        _as_a_browser_reads(urlsplit(url).hostname or "") for url in _own_urls()
    }


def _own_urls() -> list[str]:
    config = settings.config
    return [url for url in (config.frontend_base_url, config.platform_base_url) if url]


def _origin(url: str) -> tuple[str, str | None, int | None]:
    parsed = urlsplit(url)
    port = parsed.port or {"http": 80, "https": 443}.get(parsed.scheme)
    return parsed.scheme, _as_a_browser_reads(parsed.hostname or ""), port


def _folder(url: str) -> str:
    return urlsplit(url).path.rstrip("/")


def _as_a_browser_reads(host: str) -> str | None:
    if ":" in host:
        return _as_an_ip_address(host)
    try:
        name = idna.uts46_remap(unquote(host), std3_rules=False).rstrip(".")
        # A browser allows more in a name than IDNA does, such as "_", but it
        # reads a punycode label only if it's valid.
        if any(label.startswith("xn--") for label in name.split(".")):
            return idna.encode(name).decode("ascii")
    except idna.IDNAError:
        return None
    if name.isascii():
        return name
    return ".".join(_label(label) for label in name.split("."))


def _label(label: str) -> str:
    return label if label.isascii() else f"xn--{label.encode('punycode').decode()}"


def _as_an_ip_address(host: str) -> str | None:
    try:
        return ip_address(host).compressed
    except ValueError:
        return None
