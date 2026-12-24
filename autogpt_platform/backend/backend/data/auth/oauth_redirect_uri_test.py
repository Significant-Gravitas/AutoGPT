"""Which redirect URIs an OAuth app may register. The consent page navigates to
the one it was given, so a URI the browser runs itself, such as javascript:,
would run in the page's own origin."""

from datetime import UTC, datetime

import pytest
from prisma.enums import APIKeyPermission

from backend.data.auth.oauth import (
    OAuthApplicationInfo,
    is_safe_oauth_redirect_uri,
    validate_redirect_uri,
)


@pytest.mark.parametrize(
    "uri",
    [
        "https://claude.ai/api/mcp/auth_callback",
        "https://localhost:8443/callback",
        "http://localhost:33418/callback",
        "http://127.0.0.1/callback",
        "http://[::1]:9000/callback",
        "cursor://anysphere.cursor-mcp/oauth/callback",
        "com.example.app:/oauth2redirect",
        # An app's link never reaches DNS, so its host can be any name.
        "com.example.app://oauth_callback",
        "msauth.com.example.app://auth",
        # An international name, in the form a browser reaches it by.
        "https://xn--bcher-kva.example/callback",
        "https://AGENTS.example/callback",
        "https://1.agents.example/callback",
        "https://my_app.agents.example/callback",
        "https://203.0.113.7/callback",
    ],
)
def test_a_redirect_uri_an_app_can_receive_is_safe(uri: str):
    assert is_safe_oauth_redirect_uri(uri)


@pytest.mark.parametrize(
    "uri",
    [
        "https://evil.example./callback",
        "https://%65vil.example/callback",
        "https://ｅvil.example/callback",
        "https://evil..example/callback",
        # 203.0.113.7, written as the browser would read it but not write it.
        "https://3405803783/callback",
        "https://203.0.28935/callback",
        "https://0xcb.0.113.7/callback",
        "https://0xcb007107/callback",
        "https://203.000.113.007/callback",
        "https://[0:0:0:0:0:0:0:1]:9000/callback",
        "https://[::ffff:cb00:7107]/callback",
    ],
)
def test_another_spelling_of_a_host_is_refused(uri: str):
    """The browser reaches the same host through each of these as through its
    one canonical spelling, so a check on the host's name, such as the
    blocklist, would miss them."""
    assert not is_safe_oauth_redirect_uri(uri)


@pytest.mark.parametrize(
    "uri",
    [
        "javascript:alert(document.domain)",
        "JavaScript:alert(document.domain)",
        "data:text/html,hello",
        "vbscript:msgbox",
        "file:///etc/passwd",
        "blob:https://platform.example/0f3c",
        "about:blank",
        "view-source:https://platform.example",
        # Not on this computer.
        "http://evil.example/callback",
        # Dotless schemes can be the operating system's own handlers.
        "search-ms:query=report",
        "ms-msdt:/id",
        "ftp://files.example/callback",
        "https://user:pass@agents.example/callback",
        "https://agents.example/callback#fragment",
        "https://",
        # A scheme with nothing after it, and one that isn't a scheme.
        "com.example.app:",
        "1app.example:/callback",
        # The operating system's own, though dotted.
        "x-apple.systempreferences:com.apple.preference.security",
        "com.apple.mobilesafari:/open",
        "microsoft.windows.camera:/capture",
        "windows.immersivecontrolpanel:/settings",
    ],
)
def test_a_redirect_uri_the_browser_would_handle_itself_is_unsafe(uri: str):
    assert not is_safe_oauth_redirect_uri(uri)


@pytest.mark.parametrize(
    "registered, presented, accepted",
    [
        # RFC 8252 §7.3: a native app listens on whatever port it gets, and
        # Claude Code's metadata document lists its redirects with none.
        ("http://localhost/callback", "http://localhost:3118/callback", True),
        ("http://127.0.0.1/callback", "http://127.0.0.1:50211/callback", True),
        ("http://[::1]/callback", "http://[::1]:50211/callback", True),
        ("http://localhost:8080/callback", "http://localhost:9090/callback", True),
        # Only the port is ignored.
        ("http://localhost/callback", "http://127.0.0.1:3118/callback", False),
        ("http://localhost/callback", "http://localhost:3118/other", False),
        ("http://localhost/callback", "http://localhost:3118/callback?x=1", False),
        # Not on the loopback interface, the port counts.
        ("https://agents.example/cb", "https://agents.example:8443/cb", False),
        # Nor for https: only an http loopback redirect drops its port.
        ("https://localhost/callback", "https://localhost:1234/callback", False),
        # A stored redirect that can't be read matches nothing.
        ("http://[::1/callback", "http://[::1]:50211/callback", False),
    ],
)
def test_a_loopback_redirect_matches_on_any_port(
    registered: str, presented: str, accepted: bool
):
    assert validate_redirect_uri(_app([registered]), presented) is accepted


def _app(redirect_uris: list[str]) -> OAuthApplicationInfo:
    now = datetime.now(UTC)
    return OAuthApplicationInfo(
        id="app-1",
        name="App",
        client_id="client-1",
        redirect_uris=redirect_uris,
        grant_types=["authorization_code"],
        scopes=[APIKeyPermission.READ_LIBRARY],
        owner_id=None,
        is_active=True,
        created_at=now,
        updated_at=now,
    )
