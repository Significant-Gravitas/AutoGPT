from unittest.mock import MagicMock

import pytest

from backend.blocks.wordpress import _api
from backend.blocks.wordpress._api import (
    CreatePostRequest,
    create_post,
    get_posts,
    normalize_site,
)

SITE = "saoirse-stitch.wordpress.com"


@pytest.mark.parametrize(
    "raw_site, expected",
    [
        # Controls from #18481
        (SITE, SITE),
        (f"https://{SITE}/", SITE),
        (f"http://{SITE}/", SITE),
        ("123456789", "123456789"),
        ("  123456789  ", "123456789"),
        ("123456789/", "123456789"),
        ("https://123456789/", "123456789"),
        ("HTTP://123456789/posts?p=1#top", "123456789"),
        ("//123456789/", "123456789"),
        (f"  https://{SITE}/  ", SITE),
        (f"{SITE}/", SITE),
        # Uppercase / mixed-case schemes (RFC 3986 §3.1)
        (f"HTTPS://{SITE}/", SITE),
        (f"Http://{SITE}", SITE),
        (f"HtTpS://{SITE}/posts", SITE),
        ("https://MyBlog.WordPress.com/", "myblog.wordpress.com"),
        # Pasted URLs with paths, query strings, or fragments
        (f"https://{SITE}/2026/12/night-post-101/", SITE),
        (f"https://{SITE}/wp-admin/", SITE),
        (f"https://{SITE}/?p=101", SITE),
        (f"{SITE}#top", SITE),
        (f"{SITE}/wp-admin/?p=101#top", SITE),
        # Protocol-relative URLs
        (f"//{SITE}", SITE),
        (f"//{SITE}/2026/12/night-post-101/?p=101#top", SITE),
    ],
)
def test_normalize_site_accepts_valid_inputs(raw_site: str, expected: str):
    assert normalize_site(raw_site) == expected


@pytest.mark.parametrize(
    "raw_site",
    [
        "",
        "   ",
        "https://",
        "http://",
        "//",
        "https:///wp-admin/",
        "///wp-admin/",
        "/?p=101",
        "#top",
        f"ftp://{SITE}",
        "javascript:alert(1)",
        "mailto:user@example.com",
        f"https://user:pass@{SITE}/",
        f"https://{SITE}:8080/",
        f"https://{SITE}:/",
        f"{SITE}:8080",
        "http://[invalid",
        "not a valid site",
        "not-a-domain",
        "foo\nbar.com",
        "https://exam\tple.com/",
        "https://exam\rple.com/",
        f"https://{SITE}/\x7fpath",
    ],
)
def test_normalize_site_rejects_invalid_inputs(raw_site: str):
    with pytest.raises(
        ValueError, match="Expected a site domain, URL, or numeric site ID"
    ):
        normalize_site(raw_site)


def test_normalize_site_error_does_not_echo_raw_input():
    secret = "super-secret-password"
    with pytest.raises(ValueError) as exc_info:
        normalize_site(f"https://user:{secret}@{SITE}/")
    message = str(exc_info.value)
    assert "Expected a site domain, URL, or numeric site ID" in message
    assert secret not in message
    assert "user:" not in message


class _RecordingResponse:
    ok = False
    status = 404
    headers = {"content-type": "application/json"}

    def json(self):
        return {"message": "recorded"}

    def text(self):
        return "recorded"


class _RecordingRequests:
    def __init__(self, recorded: list[tuple[str, str]]):
        self._recorded = recorded

    async def get(self, url: str, **kwargs):
        self._recorded.append(("GET", url))
        return _RecordingResponse()

    async def post(self, url: str, **kwargs):
        self._recorded.append(("POST", url))
        return _RecordingResponse()


def _fake_credentials() -> MagicMock:
    creds = MagicMock()
    creds.auth_header.return_value = "Bearer test-token"
    return creds


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_site",
    [
        SITE,
        f"https://{SITE}/",
        f"HTTPS://{SITE}/",
        f"Http://{SITE}",
        f"https://{SITE}/2026/12/night-post-101/",
        f"https://{SITE}/wp-admin/",
        f"https://{SITE}/?p=101",
        f"{SITE}#top",
        f"//{SITE}",
    ],
)
async def test_get_posts_uses_normalized_site_path(
    monkeypatch: pytest.MonkeyPatch, raw_site: str
):
    recorded: list[tuple[str, str]] = []
    monkeypatch.setattr(_api, "Requests", lambda **kwargs: _RecordingRequests(recorded))

    with pytest.raises(ValueError, match="Failed to get posts: 404 - recorded"):
        await get_posts(_fake_credentials(), raw_site)

    assert recorded == [
        ("GET", f"https://public-api.wordpress.com/rest/v1.1/sites/{SITE}/posts")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_site",
    [
        SITE,
        f"https://{SITE}/",
        f"HTTPS://{SITE}/",
        f"Http://{SITE}",
        f"https://{SITE}/2026/12/night-post-101/",
        f"https://{SITE}/wp-admin/",
        f"https://{SITE}/?p=101",
        f"{SITE}#top",
        f"//{SITE}",
    ],
)
async def test_create_post_uses_normalized_site_path(
    monkeypatch: pytest.MonkeyPatch, raw_site: str
):
    recorded: list[tuple[str, str]] = []
    monkeypatch.setattr(_api, "Requests", lambda **kwargs: _RecordingRequests(recorded))

    with pytest.raises(ValueError, match="Failed to create post: 404 - recorded"):
        await create_post(
            _fake_credentials(),
            raw_site,
            CreatePostRequest(title="Hello", content="World"),
        )

    assert recorded == [
        ("POST", f"https://public-api.wordpress.com/rest/v1.1/sites/{SITE}/posts/new")
    ]


@pytest.mark.asyncio
async def test_invalid_site_fails_before_request(monkeypatch: pytest.MonkeyPatch):
    recorded: list[tuple[str, str]] = []
    monkeypatch.setattr(_api, "Requests", lambda **kwargs: _RecordingRequests(recorded))

    with pytest.raises(
        ValueError, match="Expected a site domain, URL, or numeric site ID"
    ):
        await get_posts(_fake_credentials(), "HTTPS://")

    with pytest.raises(
        ValueError, match="Expected a site domain, URL, or numeric site ID"
    ):
        await create_post(
            _fake_credentials(),
            "javascript:alert(1)",
            CreatePostRequest(title="Hello", content="World"),
        )

    assert recorded == []
