"""The lookalike table the name check reads client names through, the
blocklist's entries, and which redirect URIs make a verified client's
registration."""

import json

import pytest
from pydantic import ValidationError

from backend.api.features import oauth_client_policy
from backend.api.features.oauth_client_policy import (
    _LOOKALIKES,
    redirect_host_blocked,
    verified_callback_client,
)
from backend.util.settings import Config


def test_every_lookalike_is_a_letter_from_beyond_ascii_read_as_an_ascii_one():
    """An ASCII letter in the table would rewrite every name that has it."""
    for source, letter in _LOOKALIKES.items():
        assert chr(source).isalpha() and not chr(source).isascii(), hex(source)
        assert letter.isascii() and letter.isalpha(), hex(source)


@pytest.mark.parametrize(
    "entry", ["https://evil.example", "evil.example/callback", "evil.example:443"]
)
def test_a_blocklist_entry_that_could_never_match_is_refused_at_startup(entry: str):
    """A URL or a port never equals a host, so the block would do nothing."""
    with pytest.raises(ValidationError):
        Config(oauth_blocked_client_hosts=[entry])


def test_an_address_in_the_blocklist_is_kept_as_a_browser_writes_it(
    monkeypatch: pytest.MonkeyPatch,
):
    """A redirect's host is an address only in that form, so an entry
    written another way must be stored in it to match."""
    entries = Config(
        oauth_blocked_client_hosts=["2001:0DB8:0:0:0:0:0:1"]
    ).oauth_blocked_client_hosts
    monkeypatch.setattr(
        oauth_client_policy.settings.config, "oauth_blocked_client_hosts", entries
    )

    assert entries == ["2001:db8::1"]
    assert redirect_host_blocked("https://[2001:db8::1]/callback")


def test_hosts_link_schemes_and_addresses_are_blocklist_entries():
    entries = ["evil.example", "*.evil.example", "com.evil.app", "2001:db8::1"]

    assert Config(oauth_blocked_client_hosts=entries).oauth_blocked_client_hosts == (
        entries
    )


ANTIGRAVITY = "https://antigravity.google.com/oauth/callback"
MUSE = "https://muse.ai/api/hatch/oauth/callback"


@pytest.mark.parametrize(
    "redirect_uris, client",
    [
        ([ANTIGRAVITY], "Google Antigravity"),
        ([], None),
        ([ANTIGRAVITY, "http://localhost:8765/callback"], None),
        # A host alone isn't enough: another path, a query, a trailing slash,
        # a subdomain, plain http or the host spelled another way could reach
        # a page that passes the code on.
        (["https://antigravity.google.com/oauth/other"], None),
        ([f"{ANTIGRAVITY}?next=https://evil.example"], None),
        ([f"{ANTIGRAVITY}/"], None),
        (["https://x.antigravity.google.com/oauth/callback"], None),
        (["http://antigravity.google.com/oauth/callback"], None),
        (["https://ANTIGRAVITY.google.com/oauth/callback"], None),
        # Muse's reported callbacks aren't listed until it is seen registering.
        ([MUSE], None),
    ],
)
def test_only_a_verified_clients_exact_callbacks_name_it(
    redirect_uris: list[str], client: str | None
):
    assert verified_callback_client(redirect_uris) == client


@pytest.mark.parametrize(
    "redirect_uris, client",
    [([MUSE], "Muse"), ([ANTIGRAVITY, MUSE], None)],
    ids=["its own", "two clients' mixed"],
)
def test_a_mix_of_two_verified_clients_callbacks_is_neither(
    monkeypatch: pytest.MonkeyPatch, redirect_uris: list[str], client: str | None
):
    monkeypatch.setattr(
        oauth_client_policy.settings.config,
        "oauth_verified_callback_clients",
        {"Google Antigravity": [ANTIGRAVITY], "Muse": [MUSE]},
    )

    assert verified_callback_client(redirect_uris) == client


def test_only_antigravitys_remote_callback_is_listed_out_of_the_box():
    default = Config.model_fields["oauth_verified_callback_clients"].default

    assert default == {"Google Antigravity": [ANTIGRAVITY]}


@pytest.mark.parametrize(
    "clients",
    [
        {"Antigravity": ["https://antigravity.google.com:443/oauth/callback"]},
        {"Muse": ["https://mu%73e.ai/api/hatch/oauth/callback"]},
        {"Muse": ["https://muse.ai/api/hatch/oauth/call back"]},
        {"Local": ["https://127.1/callback"]},
        {"Muse": ["http://muse.ai/api/hatch/oauth/callback"]},
        {"Muse": ["https://Muse.ai/api/hatch/oauth/callback"]},
        {" ": [ANTIGRAVITY]},
        {" Google Antigravity": [ANTIGRAVITY]},
        {"x" * 101: [ANTIGRAVITY]},
        {"Nothing": []},
        {"Google Antigravity": [ANTIGRAVITY], "Copy": [ANTIGRAVITY]},
    ],
)
def test_a_verified_callback_client_no_registration_could_match_stops_startup(
    monkeypatch: pytest.MonkeyPatch, clients: dict[str, list[str]]
):
    # The environment outranks a .env file, which outranks Config's arguments.
    monkeypatch.setenv("OAUTH_VERIFIED_CALLBACK_CLIENTS", json.dumps(clients))
    with pytest.raises(ValidationError, match="oauth_verified_callback_clients"):
        Config()


def test_the_default_verified_callback_clients_are_accepted(
    monkeypatch: pytest.MonkeyPatch,
):
    default = Config.model_fields["oauth_verified_callback_clients"].default
    monkeypatch.setenv("OAUTH_VERIFIED_CALLBACK_CLIENTS", json.dumps(default))

    assert Config().oauth_verified_callback_clients == default
