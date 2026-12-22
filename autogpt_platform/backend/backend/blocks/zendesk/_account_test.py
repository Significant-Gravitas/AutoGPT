"""Which servers a Zendesk connection may name: the rule for sign-in, the saved
connection and every request."""

import re
from pathlib import Path

import pytest

from backend.blocks.zendesk._account import (
    _LABEL,
    ZENDESK_OWN_SUBDOMAINS,
    account_host,
)

# The connect step's copy of this rule, which shows a mistake before the
# sign-in window opens.
CONNECT_STEP_RULE = (
    Path(__file__).resolve().parents[4]
    / "frontend/src/components/contextual/OAuthServerField/helpers.ts"
)


def test_the_connect_step_refuses_the_same_zendesk_sites():
    listed = re.search(
        r"ZENDESK_OWN_SUBDOMAINS = new Set\(\[(.*?)\]\)",
        CONNECT_STEP_RULE.read_text(),
        re.DOTALL,
    )
    assert listed, "helpers.ts no longer lists Zendesk's own sites"
    assert set(re.findall(r'"([^"]+)"', listed.group(1))) == ZENDESK_OWN_SUBDOMAINS


def test_the_connect_step_reads_account_names_the_same_way():
    label = re.search(
        r"const ZENDESK_LABEL = /\^(.*)\$/;", CONNECT_STEP_RULE.read_text()
    )
    assert label, "helpers.ts no longer defines ZENDESK_LABEL"
    assert label.group(1) == _LABEL.pattern


@pytest.mark.parametrize(
    "typed",
    [
        "acme",
        "ACME",
        "  acme\n",
        "acme.zendesk.com",
        "Acme.Zendesk.com",
        "acme.zendesk.com/",
        "acme.zendesk.com:443",
        "https://acme.zendesk.com",
        "HTTPS://ACME.ZENDESK.COM/",
        "https://acme.zendesk.com/agent/tickets/35436?x=1#top",
        "https://acme.zendesk.com:443/",
    ],
)
def test_what_a_person_types_or_pastes_names_the_account(typed: str):
    assert account_host(typed) == "acme.zendesk.com"


@pytest.mark.parametrize("label", ["12345", "0x1f", "1-2"])
def test_a_label_that_looks_like_a_number_is_an_account_too(label: str):
    """The connect step's mirror of this rule must read these the same way:
    a browser's URL parser takes a bare 12345 or 0x1f for an IPv4 address."""
    assert account_host(label) == f"{label}.zendesk.com"
    assert account_host(f"{label}.zendesk.com") == f"{label}.zendesk.com"


@pytest.mark.parametrize(
    "typed",
    [
        None,
        "",
        "   ",
        "http://acme.zendesk.com",
        "smtp://acme.zendesk.com",
        "evil.com",
        "https://evil.com/acme.zendesk.com",
        "https://evil.com?x=.zendesk.com",
        "https://evil.com#.zendesk.com",
        "acme.zendesk.com.evil.com",
        "acme.zendesk.co",
        "zendesk.com",
        ".zendesk.com",
        "a.b.zendesk.com",
        "acme.zendesk.com.",
        "-acme",
        "acme-",
        "ac_me",
        "acme.zendesk.com:8443",
        "acme.zendesk.com:99999",
        "https://acme.zendesk.com@evil.com",
        "https://user:pass@acme.zendesk.com",
        "evil.com\\@acme.zendesk.com",
        "evil.com\\.zendesk.com",
        "\u0430cme",  # a Cyrillic a
        "acme\uff0fx",  # a fullwidth slash, which urlsplit refuses
        "127.0.0.1",
        "[::1]",
    ],
)
def test_anything_else_is_refused_with_what_to_enter(typed: str | None):
    with pytest.raises(ValueError, match="like yourcompany.zendesk.com"):
        account_host(typed)


@pytest.mark.parametrize("label", sorted(ZENDESK_OWN_SUBDOMAINS))
def test_zendesks_own_sites_are_not_accounts(label: str):
    with pytest.raises(ValueError, match="Zendesk's own site"):
        account_host(f"https://{label}.zendesk.com/")


def test_a_host_it_returns_passes_again_unchanged():
    """The callback and every request re-check the stored host."""
    host = account_host("https://acme.zendesk.com/agent")
    assert account_host(host) == host
