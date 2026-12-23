"""Which addresses on this site are pictures an expert may have.

The frontend draws an expert's picture by the same rule
(``ExpertAvatar/sources.ts``).
"""

import re
from urllib.parse import unquote, urlsplit

import idna

from backend.util.settings import Settings

settings = Settings()

# The folders of the frontend's ``public`` that hold experts' pictures, past and
# present, and the routes that serve what people upload.
_BUNDLED = re.compile(
    r"/(?:autogpt-characters|avatars|experts)(?:/[A-Za-z0-9_-][A-Za-z0-9_.-]*)+"
    r"\.(?:webp|png|jpe?g|gif|svg)"
)
_UPLOADED = re.compile(
    r"/api/store/(?:submissions/)?media/[A-Za-z0-9_-][A-Za-z0-9_.-]*"
    r"/images/[A-Za-z0-9_-][A-Za-z0-9_.-]*"
)


def is_known_picture_path(path: str) -> bool:
    return bool(_BUNDLED.fullmatch(path) or _UPLOADED.fullmatch(path))


def is_own_host(host: str) -> bool:
    """Whether a browser would take *host* to this site or its API. One that no
    browser would read either is held to the same rule."""
    name = _as_a_browser_reads(host)
    return name is None or name in {
        _as_a_browser_reads(urlsplit(url).hostname or "") for url in _own_urls()
    }


def without_base_path(host: str, path: str) -> str:
    """*path* on *host*, one of this site's, without the folder the API is served
    from (``PLATFORM_BASE_URL``), which an upload's address starts with."""
    api = urlsplit(settings.config.platform_base_url)
    base = api.path.rstrip("/")
    is_api = _as_a_browser_reads(host) == _as_a_browser_reads(api.hostname or "")
    if is_api and base and path.startswith(f"{base}/"):
        return path.removeprefix(base)
    return path


def _own_urls() -> list[str]:
    config = settings.config
    return [url for url in (config.frontend_base_url, config.platform_base_url) if url]


def _as_a_browser_reads(host: str) -> str | None:
    try:
        return idna.encode(unquote(host), uts46=True).decode("ascii").rstrip(".")
    except idna.IDNAError:
        return None
