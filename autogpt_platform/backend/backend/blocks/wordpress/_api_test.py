import traceback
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
_TEST_SECRET = "super-secret-password"


def _credentialed_url(host: str) -> str:
    # Build synthetic credentialed URLs at runtime to avoid static URI secret alerts.
    return "https://" + "user" + ":" + _TEST_SECRET + "@" + host + "/"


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
        # Single trailing DNS dot and IDN hosts (canonicalized to ASCII punycode)
        ("example.com.", "example.com"),
        (f"https://{SITE}./", SITE),
        ("https://bücher.example/", "xn--bcher-kva.example"),
        ("https://BÜCHER.EXAMPLE/", "xn--bcher-kva.example"),
        ("https://bücher.example./", "xn--bcher-kva.example"),
        ("https://xn--bcher-kva.example/", "xn--bcher-kva.example"),
        ("https://XN--BCHER-KVA.EXAMPLE/", "xn--bcher-kva.example"),
        ("https://faß.de/", "xn--fa-hia.de"),
        ("https://FAß.DE/", "xn--fa-hia.de"),
        ("https://xn--fa-hia.de/", "xn--fa-hia.de"),
        ("https://faß.de./", "xn--fa-hia.de"),
        ("127.0.0.1", "127.0.0.1"),
        ("127.0.0.1.", "127.0.0.1"),
    ],
)
def test_normalize_site_accepts_valid_inputs(raw_site: str, expected: str):
    assert normalize_site(raw_site) == expected


def test_normalize_site_preserves_sharp_s_identity():
    assert (
        normalize_site("https://faß.de/")
        == normalize_site("https://xn--fa-hia.de/")
        == "xn--fa-hia.de"
    )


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
        ".",
        "..",
        "https://./",
        "example.com..",
        f"https://{SITE}../",
        "123456789.",
        "https://bücher..example/",
        "https://-bücher.example/",
        "https://bücher-.example/",
        "https://\uff0dbücher.example/",
        "https://bücher\uff0d.example/",
        "https://\u200b\uff0dbücher.example/",
        "https://bücher\u200b\uff0d.example/",
        "https://xn---foo.example/",
        "https://xn--foo-.example/",
        "https://xn---bcher-4ya.example/",
        "https://xn--bcher--3ya.example/",
        "https://\ufffd.example/",
        "https://example.com\u3002/",
        "https://example.com\uff0e/",
        "https://example.com\uff61/",
        "https://bücher_1.example/",
        f"https://{'a' * 64}.example/",
        f"https://{'ä' * 64}.example/",
    ],
)
def test_normalize_site_rejects_invalid_inputs(raw_site: str):
    with pytest.raises(
        ValueError, match="Expected a site domain, URL, or numeric site ID"
    ):
        normalize_site(raw_site)


@pytest.mark.parametrize(
    "raw_site, leaked_fragment",
    [
        (_credentialed_url(SITE), _TEST_SECRET),
        (_credentialed_url("exam\uff0fple.com"), _TEST_SECRET),
        (_credentialed_url("\ufffd.example"), _TEST_SECRET),
        ("https://\ufffd.example/", "\ufffd"),
    ],
)
def test_normalize_site_error_does_not_echo_raw_input(
    raw_site: str, leaked_fragment: str
):
    with pytest.raises(ValueError) as exc_info:
        normalize_site(raw_site)
    exc = exc_info.value
    message = str(exc)
    formatted_tb = "".join(traceback.format_exception(exc_info.type, exc, exc_info.tb))
    assert "Expected a site domain, URL, or numeric site ID" in message
    assert exc.__cause__ is None
    assert leaked_fragment not in message
    assert leaked_fragment not in formatted_tb
    assert "user:" not in message
    assert "user:" not in formatted_tb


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
