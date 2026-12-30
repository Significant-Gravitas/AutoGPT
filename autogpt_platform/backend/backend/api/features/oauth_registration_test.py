"""Who may register an OAuth client: anyone, unless the instance turns it off,
but only as a public client that asks for no more than the MCP server's
permissions and sends users to an https site, the loopback interface or a
desktop app, under a name its sites back up."""

import httpx
import pytest

from backend.api.features import (
    oauth_client_metadata,
    oauth_client_policy,
    oauth_registration,
)
from backend.api.features.oauth_metadata import WELL_KNOWN_AUTHORIZATION_SERVER_PATH
from backend.api.features.oauth_registration import (
    ClientRegistrationRequest,
    registration_problem,
)
from backend.api.rest_api import app
from backend.util.settings import Config

LOOPBACK = "http://127.0.0.1:33418/callback"
WEBSITE = "https://agents.example/oauth/callback"
CLAUDE_CALLBACK = "https://claude.ai/api/mcp/auth_callback"
ANTIGRAVITY_CALLBACK = "https://antigravity.google.com/oauth/callback"


async def test_registration_is_on_unless_the_instance_turns_it_off(
    monkeypatch: pytest.MonkeyPatch,
):
    """MCP clients register themselves to sign in, so it's on wherever the MCP
    server is; an operator can still turn it off."""
    assert Config.model_fields["oauth_dynamic_client_registration"].default is True
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", False
    )
    # Metadata documents advertise `none` too, so they stay off here.
    monkeypatch.setattr(
        oauth_client_metadata.settings.config,
        "oauth_client_id_metadata_documents",
        False,
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post(
            "/api/oauth/register", json={"redirect_uris": [LOOPBACK]}
        )
        metadata = (await client.get(WELL_KNOWN_AUTHORIZATION_SERVER_PATH)).json()

    assert response.status_code == 404
    assert "registration_endpoint" not in metadata
    assert "none" not in metadata["token_endpoint_auth_methods_supported"]


async def test_the_metadata_advertises_registration_once_enabled(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        oauth_registration.settings.config, "oauth_dynamic_client_registration", True
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        metadata = (await client.get(WELL_KNOWN_AUTHORIZATION_SERVER_PATH)).json()

    assert metadata["registration_endpoint"].endswith("/api/oauth/register")
    assert "none" in metadata["token_endpoint_auth_methods_supported"]


REDIRECT = "invalid_redirect_uri"
METADATA = "invalid_client_metadata"


@pytest.mark.parametrize(
    "metadata, error",
    [
        ({"redirect_uris": ["http://evil.example/callback"]}, REDIRECT),
        ({"redirect_uris": ["javascript:alert(document.domain)"]}, REDIRECT),
        ({"redirect_uris": ["data:text/html,hello"]}, REDIRECT),
        ({"redirect_uris": ["search-ms:query=report"]}, REDIRECT),
        ({"redirect_uris": ["ftp://files.example/callback"]}, REDIRECT),
        ({"redirect_uris": [LOOPBACK, "javascript:alert(1)"]}, REDIRECT),
        ({"redirect_uris": [f"{LOOPBACK}#fragment"]}, REDIRECT),
        ({"redirect_uris": ["http://user:pass@localhost:8765/callback"]}, REDIRECT),
        ({"redirect_uris": ["http://[::1/callback"]}, REDIRECT),
        ({"redirect_uris": ["http://localhost:invalid/callback"]}, REDIRECT),
        ({"redirect_uris": []}, REDIRECT),
        ({"redirect_uris": [LOOPBACK] * 6}, REDIRECT),
        (
            {
                "redirect_uris": [LOOPBACK],
                "token_endpoint_auth_method": "client_secret_post",
            },
            METADATA,
        ),
        ({"redirect_uris": [LOOPBACK], "grant_types": ["implicit"]}, METADATA),
        ({"redirect_uris": [LOOPBACK], "grant_types": ["refresh_token"]}, METADATA),
        ({"redirect_uris": [LOOPBACK], "response_types": ["token"]}, METADATA),
        ({"redirect_uris": [LOOPBACK], "scope": "READ_LIBRARY ADMIN"}, METADATA),
        (
            {"redirect_uris": [LOOPBACK], "scope": "READ_LIBRARY MANAGE_INTEGRATIONS"},
            METADATA,
        ),
        ({"redirect_uris": [LOOPBACK], "client_name": "x" * 101}, METADATA),
        # A name is only a claim: one that claims a well-known client must
        # send users to that client's sites, and one that claims us to none.
        ({"redirect_uris": [WEBSITE], "client_name": "Claude"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "Cláude Code"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "ChatGPT connector"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "AutoGPT Official"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "Google Antigravity"}, METADATA),
        # Stand-ins for its v and y: Greek upsilon and nu, Latin v with hook,
        # Cyrillic u and Greek gamma.
        ({"redirect_uris": [WEBSITE], "client_name": "Antigra\u03c5ity"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "Antigra\u028bity"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "Antigra\u03bdity"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "Antigravit\u0443"}, METADATA),
        (
            {"redirect_uris": [WEBSITE], "client_name": "Antigra\u03c5it\u03b3"},
            METADATA,
        ),
        ({"redirect_uris": [WEBSITE], "client_name": "Auto-GPT"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "Otto"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "ClaudeCode"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "Claudecode"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "MyClaude"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "Open AI"}, METADATA),
        # The same names spelled with letters that only look like them.
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "Сlaude",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "ChatGРT",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "AutoGPТ",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "Оttо",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "ΟpenAI",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "ꓚꓡꓮ" "ꓴꓓꓰ",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "ᴄ" "ʟᴀ" "ᴜᴅ" "ᴇ",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "Cłaude",
            },
            METADATA,
        ),
        # NFKD turns the lunate sigma into a sigma, and the Cyrillic yo into a
        # Cyrillic e with an accent, so the lookalikes go both before and after.
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "Ϲlaude",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "Claudё",
            },
            METADATA,
        ),
        ({"redirect_uris": [WEBSITE], "client_name": "CIaude"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "C1aude"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "0tto"}, METADATA),
        # Asterisks aren't letters, so they hide nothing, and a control
        # character, unseen, reads as nothing.
        ({"redirect_uris": [WEBSITE], "client_name": "**Claude**"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "Clau\x1ade"}, METADATA),
        ({"redirect_uris": [WEBSITE], "client_name": "Cl\x00aude"}, METADATA),
        # A letter the lookalike table doesn't know, in place of one or added.
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "OpenA\N{LATIN CAPITAL LETTER IOTA}",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "\N{CHEROKEE SMALL LETTER TLI}laude",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "Clau\N{CHEROKEE SMALL LETTER TLI}de",
            },
            METADATA,
        ),
        # Up to a third of a name's letters can be ones it doesn't know.
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "Cla"
                "\N{LATIN SMALL LETTER U BAR}\N{LATIN SMALL LETTER D WITH TAIL}e",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "An\N{LATIN SMALL LETTER T WITH RETROFLEX HOOK}"
                "\N{LATIN SMALL LETTER H WITH HOOK}"
                "\N{LATIN SMALL LETTER R WITH FISHHOOK}opic",
            },
            METADATA,
        ),
        # One added and one in place of a letter, in the same name.
        (
            {
                "redirect_uris": [WEBSITE],
                "client_name": "Cla"
                "\N{LATIN SMALL LETTER U BAR}u\N{LATIN SMALL LETTER D WITH TAIL}e",
            },
            METADATA,
        ),
        (
            {
                "redirect_uris": [CLAUDE_CALLBACK, WEBSITE],
                "client_name": "Claude",
            },
            METADATA,
        ),
    ],
)
def test_a_client_outside_the_policy_is_refused(metadata: dict, error: str):
    problem = registration_problem(ClientRegistrationRequest(**metadata))
    assert problem is not None and problem.error == error


@pytest.mark.parametrize(
    "redirect_uri",
    [
        "http://localhost:8765/callback",
        LOOPBACK,
        "http://127.0.0.1/callback",
        "http://[::1]:9000/callback",
        "https://localhost:8765/callback",
        WEBSITE,
        CLAUDE_CALLBACK,
        "https://vscode.dev/redirect",
        "cursor://anysphere.cursor-mcp/oauth/callback",
        "com.example.app:/oauth/callback",
    ],
)
def test_a_public_client_with_an_allowed_redirect_is_accepted(redirect_uri: str):
    metadata = ClientRegistrationRequest(
        redirect_uris=[redirect_uri], scope="READ_LIBRARY RUN_AGENT"
    )
    assert registration_problem(metadata) is None


@pytest.mark.parametrize(
    "name, redirect_uri",
    [
        # Claude Code names its client after the server, which people call
        # "autogpt"; an app on the user's computer backs any name.
        ("Claude Code (autogpt)", LOOPBACK),
        ("AutoGPT CLI", LOOPBACK),
        ("AutoGPT CLI", "https://localhost:8765/callback"),
        ("Claude", CLAUDE_CALLBACK),
        ("Claude (autogpt)", CLAUDE_CALLBACK),
        ("ChatGPT", "https://chatgpt.com/connector_platform_oauth_redirect"),
        # Antigravity's desktop app and its Remote Agents, each on its own host.
        ("Google Antigravity", "https://antigravity.google/oauth-callback"),
        ("Google Antigravity Remote", ANTIGRAVITY_CALLBACK),
        ("Antigravity", ANTIGRAVITY_CALLBACK),
        # Beside a brand that backs the site, AutoGPT and Otto are this
        # server's own name, as in "Claude (autogpt)".
        ("AutoGPT Antigravity", ANTIGRAVITY_CALLBACK),
        ("Otto for Antigravity", ANTIGRAVITY_CALLBACK),
        ("Antigravity (autogpt)", "https://antigravity.google.com/oauth/other"),
        # An app on the user's device backs any name, as loopback does: the
        # consent page names the app it sends them to.
        ("Claude", "cursor://anysphere.cursor-mcp/oauth/callback"),
        # A name counts only as a word, adjacent words or, if long, the start
        # of a word: not inside one, nor across a word's end.
        ("Motto Notes", WEBSITE),
        ("Ottoman Tools", WEBSITE),
        ("Philanthropic Giving", WEBSITE),
        ("Open Air Planner", WEBSITE),
        # A name in another alphabet isn't read as one letter after another.
        (
            "\N{HIRAGANA LETTER O}\N{HIRAGANA LETTER TO}\N{HIRAGANA LETTER SO}"
            "\N{HIRAGANA LETTER N}\N{HIRAGANA LETTER NO}\N{HIRAGANA LETTER KA}",
            WEBSITE,
        ),
    ],
)
def test_a_name_backed_by_where_it_sends_users_is_accepted(
    name: str, redirect_uri: str
):
    metadata = ClientRegistrationRequest(redirect_uris=[redirect_uri], client_name=name)
    assert registration_problem(metadata) is None


@pytest.mark.parametrize(
    "name, redirect_uri, unbacked",
    [
        # Every brand a name claims must back the site: one brand's site
        # doesn't lend its backing to another.
        ("Claude Antigravity", ANTIGRAVITY_CALLBACK, "Claude"),
        ("ChatGPT Antigravity", ANTIGRAVITY_CALLBACK, "ChatGPT"),
        ("Claude ChatGPT", CLAUDE_CALLBACK, "ChatGPT"),
        ("Claude (autogpt)", WEBSITE, "Claude"),
        # Alone, AutoGPT or Otto is never backed by a site.
        ("AutoGPT", ANTIGRAVITY_CALLBACK, "AutoGPT"),
    ],
)
def test_the_refusal_names_the_brand_the_site_doesnt_back(
    name: str, redirect_uri: str, unbacked: str
):
    problem = registration_problem(
        ClientRegistrationRequest(redirect_uris=[redirect_uri], client_name=name)
    )

    assert problem is not None and problem.error == METADATA
    assert problem.error_description.startswith(f"client_name claims to be {unbacked},")


@pytest.mark.parametrize("entry", ["evil.example", "*.evil.example", "EVIL.example."])
def test_a_blocked_host_and_its_subdomains_are_refused(
    monkeypatch: pytest.MonkeyPatch, entry: str
):
    monkeypatch.setattr(
        oauth_client_policy.settings.config, "oauth_blocked_client_hosts", [entry]
    )

    for blocked in ("https://evil.example/callback", "https://app.evil.example/cb"):
        problem = registration_problem(
            ClientRegistrationRequest(redirect_uris=[blocked])
        )
        assert problem is not None and problem.error == REDIRECT, blocked
    allowed = ClientRegistrationRequest(redirect_uris=["https://notevil.example/cb"])
    assert registration_problem(allowed) is None


@pytest.mark.parametrize(
    "entry, blocked",
    [
        ("com.evil.app", "com.evil.app:/oauth/callback"),
        ("cursor", "cursor://anysphere.cursor-mcp/oauth/callback"),
    ],
)
def test_a_blocked_apps_link_is_refused(
    monkeypatch: pytest.MonkeyPatch, entry: str, blocked: str
):
    """An app's link may have no host, so its scheme is what blocks it."""
    monkeypatch.setattr(
        oauth_client_policy.settings.config, "oauth_blocked_client_hosts", [entry]
    )

    problem = registration_problem(ClientRegistrationRequest(redirect_uris=[blocked]))
    assert problem is not None and problem.error == REDIRECT
    other = ClientRegistrationRequest(redirect_uris=["com.good.app:/oauth/callback"])
    assert registration_problem(other) is None


def test_a_blocked_address_is_refused_in_every_spelling(
    monkeypatch: pytest.MonkeyPatch,
):
    """The blocklist refuses the address as a browser writes it, and every other
    spelling a browser reaches it by is refused before the blocklist is read."""
    monkeypatch.setattr(
        oauth_client_policy.settings.config,
        "oauth_blocked_client_hosts",
        ["203.0.113.7"],
    )

    blocked = registration_problem(
        ClientRegistrationRequest(redirect_uris=["https://203.0.113.7/callback"])
    )
    assert blocked is not None
    assert "blocked on this server" in blocked.error_description
    for uri in (
        "https://3405803783/callback",
        "https://0xcb.0.113.7/callback",
        "https://[::ffff:cb00:7107]/callback",
    ):
        problem = registration_problem(ClientRegistrationRequest(redirect_uris=[uri]))
        assert problem is not None and problem.error == REDIRECT, uri
        assert "write its host as a browser does" in problem.error_description, uri


@pytest.mark.parametrize("setting", ["frontend_base_url", "platform_base_url"])
def test_a_client_cannot_redirect_to_the_platforms_own_site(
    monkeypatch: pytest.MonkeyPatch, setting: str
):
    """A page there could send the user onward, and the code with them."""
    monkeypatch.setattr(
        oauth_client_policy.settings.config, setting, "https://platform.example"
    )

    own = ClientRegistrationRequest(
        redirect_uris=["https://platform.example/login?next=/library"]
    )
    problem = registration_problem(own)

    assert problem is not None and problem.error == REDIRECT


def test_a_local_installs_localhost_is_the_users_computer_not_its_site(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        oauth_client_policy.settings.config,
        "frontend_base_url",
        "http://localhost:3000",
    )

    local = ClientRegistrationRequest(
        redirect_uris=["https://localhost:8765/callback", LOOPBACK]
    )

    assert registration_problem(local) is None
