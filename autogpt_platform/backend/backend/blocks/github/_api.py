import json
import re
from typing import Any, Callable, Optional, overload

from backend.blocks.github._auth import (
    GithubCredentials,
    GithubFineGrainedAPICredentials,
)
from backend.util.request import URL, Requests, parse_url

_API_HOSTNAME = "api.github.com"
GITHUB_API_URL = f"https://{_API_HOSTNAME}"

# The GitHub blocks' own cap on what one run returns, JSON-encoded. They apply
# it in graph runs too, where the executor has no such limit, so a result is
# the same however the block is run. It is the value of
# DIRECT_BLOCK_EXECUTION_MAX_OUTPUT_SIZE in backend.executor.direct_block_run_parent,
# the most a block run on its own may return, so such a run never fails on
# size. That module imports backend.blocks, so importing it here would make a
# cycle; a test keeps the two equal.
MAX_BLOCK_OUTPUT_BYTES = 32 * 2**20


def encoded_size(value: Any) -> int:
    """Bytes `value` takes in a block's output once it is JSON-encoded the
    way a block run on its own encodes it: UTF-8, compact, with quotes,
    backslashes and control characters escaped."""
    return len(
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    )


@overload
def _convert_to_api_url(url: str) -> str: ...


@overload
def _convert_to_api_url(url: URL) -> URL: ...


def _convert_to_api_url(url: str | URL) -> str | URL:
    """
    Converts a standard GitHub URL to the corresponding GitHub API URL.
    Handles repository URLs, issue URLs, pull request URLs, and more.
    """
    original = url
    if url_as_str := isinstance(url, str):
        url = parse_url(url)

    # Already an API URL (e.g. GraphQL): only the scheme is ever changed.
    if _is_api_host(url):
        if url.scheme == "https":
            return original
        secure = url._replace(scheme="https")
        return secure.geturl() if url_as_str else secure

    path_parts = url.path.strip("/").split("/")

    if len(path_parts) >= 2:
        owner, repo = path_parts[0], path_parts[1]
        api_base = f"{GITHUB_API_URL}/repos/{owner}/{repo}"

        if len(path_parts) > 2:
            additional_path = "/".join(path_parts[2:])
            api_url = f"{api_base}/{additional_path}"
        else:
            # Repository base URL
            api_url = api_base
    else:
        raise ValueError("Invalid GitHub URL format.")

    return api_url if url_as_str else parse_url(api_url)


def _get_headers(credentials: GithubCredentials) -> dict[str, str]:
    return {
        "Authorization": credentials.auth_header(),
        "Accept": "application/vnd.github.v3+json",
    }


_OWNER_AND_REPO = r"([A-Za-z0-9_-]+)/([A-Za-z0-9._-]+)"
_API_COMMENT_PATH_RE = re.compile(
    rf"repos/{_OWNER_AND_REPO}/(issues|pulls)/comments/([0-9]+)"
)
_PAGE_PATH_RE = re.compile(rf"{_OWNER_AND_REPO}(?:/.*)?")
_COMMENT_FRAGMENT_RE = re.compile(r"(issuecomment-|discussion_r)([0-9]+)")


def convert_comment_url_to_api_endpoint(comment_url: str) -> str:
    """
    Converts a GitHub comment URL (web interface) to the appropriate API endpoint URL.

    Handles:
    1. Issue/PR comments: #issuecomment-{id}
    2. PR review comments: #discussion_r{id}
    3. Direct GitHub comment API URLs:
       - https://api.github.com/repos/{owner}/{repo}/issues/comments/{id}
       - https://api.github.com/repos/{owner}/{repo}/pulls/comments/{id}

    The result is built from the checked owner, repo, kind and id alone, so
    nothing else in *comment_url* reaches GitHub.

    Raises ValueError if the URL does not point to a specific GitHub comment.
    """
    # Read the host with the parser the client uses, so both agree on where the
    # request goes.
    url = parse_url(comment_url)
    path = url.path.strip("/")
    if _is_api_host(url):
        if match := _API_COMMENT_PATH_RE.fullmatch(path):
            return _comment_endpoint(*match.groups())
    else:
        page = _PAGE_PATH_RE.fullmatch(path)
        comment = _COMMENT_FRAGMENT_RE.fullmatch(url.fragment)
        if page and comment:
            kind = "issues" if comment[1] == "issuecomment-" else "pulls"
            return _comment_endpoint(page[1], page[2], kind, comment[2])
    raise ValueError(_NOT_A_COMMENT_URL)


def _comment_endpoint(owner: str, repo: str, kind: str, comment_id: str) -> str:
    if not repo.strip("."):
        raise ValueError(_NOT_A_COMMENT_URL)
    return f"{GITHUB_API_URL}/repos/{owner}/{repo}/{kind}/comments/{comment_id}"


_NOT_A_COMMENT_URL = (
    "comment_url must be a link to a GitHub comment, ending in "
    "#issuecomment-<id> or #discussion_r<id>, or that comment's API URL"
)


def get_api(
    credentials: GithubCredentials | GithubFineGrainedAPICredentials,
    convert_urls: bool = True,
) -> Requests:
    return Requests(
        trusted_origins=[GITHUB_API_URL, "https://github.com"],
        extra_url_validator=_convert_to_api_url if convert_urls else _require_api_host,
        extra_headers=_get_headers(credentials),
    )


def _require_api_host(url: URL) -> URL:
    # Credential headers go to whichever host is connected to, so a client that
    # keeps URLs reaches only https to the API; plain http is refused, not upgraded.
    if url.scheme != "https" or not _is_api_host(url) or url.port not in (None, 443):
        port = f":{url.port}" if url.port else ""
        raise ValueError(
            f"Refusing a GitHub API request to {url.scheme}://{url.hostname}{port}"
        )
    return url


def _is_api_host(url: URL) -> bool:
    return (url.hostname or "").lower() == _API_HOSTNAME


async def get_paginated(
    api: Requests,
    url: str,
    *,
    limit: int,
    params: Optional[dict[str, str]] = None,
    keep: Optional[Callable[[dict], bool]] = None,
    max_page_size: int = 100,
    start_page: int = 1,
    on_page: Optional[Callable[[list[dict]], None]] = None,
) -> list[dict]:
    """
    Fetches items from a paginated GitHub list endpoint until `limit` items
    are collected or no pages are left. Items are filtered by `keep` (if given)
    before counting towards `limit`. Fetching starts at `start_page`.

    `on_page` (if given) is called with each page's kept items, trimmed to
    what still fits under `limit`, before they are collected. It can raise to
    stop fetching, so no further page is requested.
    """
    items: list[dict] = []
    page_size = max_page_size if keep else min(limit, max_page_size)
    page = start_page
    while len(items) < limit:
        response = await api.get(
            url,
            params={**(params or {}), "per_page": str(page_size), "page": str(page)},
        )
        batch = response.json()
        kept = [item for item in batch if keep is None or keep(item)]
        if on_page is not None:
            on_page(kept[: limit - len(items)])
        items.extend(kept)
        if len(batch) < page_size:
            break
        page += 1
    return items[:limit]
