import re
from typing import Callable, Optional, overload

from backend.blocks.github._auth import (
    GithubCredentials,
    GithubFineGrainedAPICredentials,
)
from backend.util.request import URL, Requests, parse_url

_API_HOSTNAME = "api.github.com"
GITHUB_API_URL = f"https://{_API_HOSTNAME}"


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


_API_COMMENT_PATH_RE = re.compile(
    r"^/repos/[^/]+/[^/]+/(?:issues|pulls)/comments/\d+/?$"
)
_ISSUE_COMMENT_FRAGMENT_RE = re.compile(r"^issuecomment-(\d+)$")
_REVIEW_COMMENT_FRAGMENT_RE = re.compile(r"^discussion_r(\d+)$")


def convert_comment_url_to_api_endpoint(comment_url: str) -> str:
    """
    Converts a GitHub comment URL (web interface) to the appropriate API endpoint URL.

    Handles:
    1. Issue/PR comments: #issuecomment-{id}
    2. PR review comments: #discussion_r{id}
    3. Direct GitHub comment API URLs:
       - https://api.github.com/repos/{owner}/{repo}/issues/comments/{id}
       - https://api.github.com/repos/{owner}/{repo}/pulls/comments/{id}

    Raises ValueError if the URL does not point to a specific GitHub comment.
    """
<<<<<<< HEAD
    # First, check if this is already an API URL
    if _is_api_host(parse_url(comment_url)):
        return comment_url
=======
    parsed_url = urlparse(comment_url)
    if (parsed_url.hostname or "").lower() == "api.github.com":
        if _API_COMMENT_PATH_RE.match(parsed_url.path):
            return comment_url
        raise ValueError(
            "comment_url must be a link to a GitHub comment "
            "(API path must be /repos/{owner}/{repo}/issues/comments/{id} "
            "or /repos/{owner}/{repo}/pulls/comments/{id})."
        )
>>>>>>> 5b2a6f2015 (fix(backend/github): reject non-comment URLs in convert_comment_url_to_api_endpoint)

    path_parts = [part for part in parsed_url.path.strip("/").split("/") if part]
    if len(path_parts) < 2:
        raise ValueError("Invalid GitHub URL format.")
    owner, repo = path_parts[0], path_parts[1]

    fragment = parsed_url.fragment
    if match := _ISSUE_COMMENT_FRAGMENT_RE.match(fragment):
        comment_id = match.group(1)
        return f"{GITHUB_API_URL}/repos/{owner}/{repo}/issues/comments/{comment_id}"

    if match := _REVIEW_COMMENT_FRAGMENT_RE.match(fragment):
        comment_id = match.group(1)
        return f"{GITHUB_API_URL}/repos/{owner}/{repo}/pulls/comments/{comment_id}"

    raise ValueError(
        "comment_url must be a link to a GitHub comment "
        "(expected #issuecomment-<id> or #discussion_r<id>)."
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
) -> list[dict]:
    """
    Fetches items from a paginated GitHub list endpoint until `limit` items
    are collected or no pages are left. Items are filtered by `keep` (if given)
    before counting towards `limit`. Fetching starts at `start_page`.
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
        items.extend(item for item in batch if keep is None or keep(item))
        if len(batch) < page_size:
            break
        page += 1
    return items[:limit]
