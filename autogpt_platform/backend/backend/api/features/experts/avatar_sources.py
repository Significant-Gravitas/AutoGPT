"""Which addresses on this site are pictures an expert may have.

The frontend draws an expert's picture by the same rule
(``ExpertAvatar/sources.ts``).
"""

import re
import unicodedata
from urllib.parse import unquote, urlparse

from backend.util.settings import Settings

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
    """Whether a browser would take *host* to this site or its API."""
    config = Settings().config
    own = (config.frontend_base_url, config.platform_base_url)
    return _as_a_browser_reads(host) in {
        _as_a_browser_reads(urlparse(url).hostname or "") for url in own if url
    }


def _as_a_browser_reads(host: str) -> str:
    return unicodedata.normalize("NFKC", unquote(host)).lower().rstrip(".")
