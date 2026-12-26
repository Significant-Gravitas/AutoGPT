import logging
import re
from collections.abc import Iterable
from urllib.parse import parse_qs, unquote, urlsplit

from gcloud.aio import storage as async_storage

from backend.util.settings import Settings

from . import local_media, submission_media

logger = logging.getLogger(__name__)

_GCS_URL_FORMS = (
    re.compile(
        r"https?://(?:www|storage)\.googleapis\.com/(?:download/)?storage/v1"
        r"/b/(?P<bucket>[^/?#]+)/o/(?P<path>[^?#]+)(?:[?#].*)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"https?://(?:storage\.googleapis\.com|storage\.cloud\.google\.com"
        r"|commondatastorage\.googleapis\.com)/(?P<bucket>[^/?#]+)/(?P<path>[^?#]+)"
        r"(?:[?#].*)?",
        re.IGNORECASE,
    ),
    re.compile(
        r"https?://(?P<bucket>[a-z0-9._-]+)\.storage\.googleapis\.com"
        r"/(?P<path>[^?#]+)(?:[?#].*)?",
        re.IGNORECASE,
    ),
    re.compile(r"gs://(?P<bucket>[^/?#]+)/(?P<path>[^?#]+)", re.IGNORECASE),
)
_PUBLISHABLE_MEDIA_PATH = re.compile(
    r"users/(?P<owner>[^/]+)/(?P<media_type>images|videos)/(?P<filename>[^/]+)"
)


def publishing_enabled() -> bool:
    """True when published media has somewhere of its own to go: a public
    bucket beside the private one, or the public directory on disk."""
    config = Settings().config
    private_bucket = config.resolved_private_user_data_bucket
    if not private_bucket:
        return True
    public_bucket = config.resolved_public_site_media_bucket
    return bool(public_bucket) and private_bucket != public_bucket


async def publish_urls(
    urls: Iterable[str | None], owner_ids: Iterable[str]
) -> dict[str, str]:
    """
    Copy the private media among `urls` that belongs to one of `owner_ids` to
    the public area and map each published source URL to its public URL.
    """
    if not publishing_enabled():
        return {}
    config = Settings().config
    private_bucket = config.resolved_private_user_data_bucket
    public_bucket = config.resolved_public_site_media_bucket

    paths = _publishable_paths(urls, frozenset(owner_ids), private_bucket)
    if not paths:
        return {}
    if not private_bucket:
        return await _publish_local_paths(paths)

    published: dict[str, str] = {}
    async with async_storage.Storage() as async_client:
        for source_url, path in paths.items():
            try:
                await async_client.copy(
                    private_bucket, path, public_bucket, new_name=path
                )
            except Exception:
                logger.exception(f"Failed to publish {path} to {public_bucket}")
                continue
            published[source_url] = (
                f"https://storage.googleapis.com/{public_bucket}/{path}"
            )
            logger.info(f"Published {path} to {public_bucket}")
    return published


async def _publish_local_paths(paths: dict[str, str]) -> dict[str, str]:
    """Publish on a stack that keeps media on disk rather than in buckets."""
    published: dict[str, str] = {}
    for source_url, path in paths.items():
        if not (match := _PUBLISHABLE_MEDIA_PATH.fullmatch(path)):
            continue
        owner, media_type, filename = (
            match["owner"],
            match["media_type"],
            match["filename"],
        )
        try:
            await local_media.publish_media(owner, media_type, filename)
        except Exception:
            logger.exception(f"Failed to publish {path} to the public media directory")
            continue
        published[source_url] = local_media.media_url(owner, media_type, filename)
        logger.info(f"Published {path} to the public media directory")
    return published


def _publishable_paths(
    urls: Iterable[str | None], owner_ids: frozenset[str], private_bucket: str
) -> dict[str, str]:
    paths: dict[str, str] = {}
    for source_url in dict.fromkeys(url for url in urls if url):
        path = object_path_from_url(source_url, private_bucket)
        if path is None:
            continue
        match = _PUBLISHABLE_MEDIA_PATH.fullmatch(path)
        if (
            not match
            or match["owner"] not in owner_ids
            or not _is_valid_path(match, path)
        ):
            logger.error(f"Not publishing {path!r}: not media of the listing owners")
            continue
        paths[source_url] = path
    return paths


def _is_valid_path(match: re.Match[str], path: str) -> bool:
    try:
        canonical = submission_media.object_path(
            match["owner"], match["media_type"], match["filename"]
        )
    except ValueError:
        return False
    return canonical == path


def object_path_from_url(url: str, bucket: str) -> str | None:
    url = url.strip()
    wrapped = urlsplit(url)
    if wrapped.path == "/_next/image":
        url = parse_qs(wrapped.query).get("url", [""])[0].strip()
    if private_path := _private_api_object_path(url):
        return private_path

    url = unquote(url)
    for form in _GCS_URL_FORMS:
        match = form.fullmatch(url)
        if match:
            return match["path"] if match["bucket"] == bucket else None
    return None


def _private_api_object_path(url: str) -> str | None:
    parsed = urlsplit(url)
    if parsed.scheme or parsed.netloc or parsed.query or parsed.fragment:
        return None
    path = unquote(parsed.path)
    if not path.startswith(submission_media.PRIVATE_MEDIA_PREFIX):
        return None
    parts = path.removeprefix(submission_media.PRIVATE_MEDIA_PREFIX).split("/")
    if len(parts) != 3:
        return None
    owner_id, media_type, filename = parts
    try:
        return submission_media.object_path(owner_id, media_type, filename)
    except ValueError:
        return None
