"""Tests for inbox discovery supported & unsupported SaaS catalogs."""

import json
import re
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from backend.integrations.inbox_discovery.catalog import (
    SUPPORTED_TOOL_CATALOG,
    UNSUPPORTED_SAAS_CATALOG,
    extract_domain,
    extract_registrable_domain,
    match_supported_domain,
    match_unsupported_domain,
)
from backend.integrations.mcp_catalog import MCPCatalogEntry, get_mcp_catalog
from backend.integrations.providers import ProviderName

# Catalog servers a person can connect that no mail tells us they use, and why.
_LEFT_OUT = {
    # Their users' staff, members, tenants or donors sign in to them as well,
    # so a sign-in code or a bill doesn't say who runs the account.
    "mcp_7shifts": "restaurant staff",
    "mcp_billy": "subcontractors",
    "mcp_bsport": "studio members",
    "mcp_buddy_punch": "employees",
    "mcp_deel": "contractors and employees",
    "mcp_doorloop": "tenants",
    "mcp_dubsado": "clients",
    "mcp_egnyte": "people sent a file",
    "mcp_fieldcamp": "customers",
    "mcp_givebutter": "donors",
    "mcp_gleantap": "gym members",
    "mcp_gorilladesk": "customers",
    "mcp_honeybook": "clients",
    "mcp_imanage": "people sent a file",
    "mcp_jibble": "employees",
    "mcp_jobtread": "customers",
    "mcp_lawnpro": "customers",
    "mcp_planning_center": "volunteers",
    "mcp_projul": "customers",
    "mcp_properly": "cleaners",
    "mcp_salarybox": "employees",
    "mcp_spectora": "home buyers",
    "mcp_syncro": "customers",
    "mcp_tax1099": "payees",
    "mcp_tutorcruncher": "parents and tutors",
    "mcp_wodify": "gym members",
    "mcp_zeffy": "donors",
    # The vendor mails about its other products from the same domain.
    "mcp_meta_ads": "Facebook and Instagram",
    "mcp_moz_local": "Moz Pro",
    "mcp_subtext": "FullStory",
    "mcp_tiktok_ads": "TikTok",
    # Another entry finds the same mail.
    "mcp_avalara_avatax": "mcp_avalara",
    "mcp_avalara_exemption_certificates": "mcp_avalara",
    "mcp_customer_io_eu": "mcp_customer_io",
    "mcp_intercom_eu": "mcp_intercom",
    # No mail domain of its own.
    "mcp_1inch": "signs in with a wallet",
    "mcp_context7": "Upstash's",
}


def _discover_registered_native_providers() -> set[str]:
    valid = {p.value for p in ProviderName}
    blocks_dir = Path(__file__).resolve().parents[2] / "blocks"
    pattern = re.compile(r'ProviderBuilder\(\s*["\']([^"\']+)["\']\s*\)')
    for py_file in blocks_dir.rglob("*.py"):
        if py_file.name.startswith("test_") or py_file.name.endswith("_test.py"):
            continue
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        valid.update(pattern.findall(text))
    return valid


def test_catalogs_have_unique_slugs_and_disjoint_domains():
    supported_slugs = [e.slug for e in SUPPORTED_TOOL_CATALOG]
    unsupported_slugs = [e.slug for e in UNSUPPORTED_SAAS_CATALOG]
    assert len(supported_slugs) == len(set(supported_slugs))
    assert len(unsupported_slugs) == len(set(unsupported_slugs))
    assert set(supported_slugs).isdisjoint(set(unsupported_slugs))

    supported_domains = {d for e in SUPPORTED_TOOL_CATALOG for d in e.domains}
    unsupported_domains = {d for e in UNSUPPORTED_SAAS_CATALOG for d in e.domains}
    assert supported_domains.isdisjoint(unsupported_domains)


def test_supported_native_providers_match_provider_registry():
    valid_providers = _discover_registered_native_providers()
    for entry in SUPPORTED_TOOL_CATALOG:
        if entry.native_provider is not None:
            assert (
                entry.native_provider in valid_providers
            ), f"{entry.slug} references unknown provider {entry.native_provider}"


def test_supported_mcp_names_match_mcp_catalog():
    catalog_path = Path(__file__).resolve().parents[1] / "mcp_catalog.json"
    raw = json.loads(catalog_path.read_text(encoding="utf-8"))
    servers = raw["servers"] if isinstance(raw, dict) else raw
    known_mcp_names = {s["name"] for s in servers}

    for entry in SUPPORTED_TOOL_CATALOG:
        if entry.mcp_name is not None:
            assert (
                entry.mcp_name in known_mcp_names
            ), f"{entry.slug} references unknown MCP catalog name {entry.mcp_name}"


# Domains a vendor mails from that the catalog's links to it don't show.
_ALSO_THEIRS = {
    "makenotion.com": "mcp_notion",
    "notion.so": "mcp_notion",
    "hubspotemail.net": "mcp_hubspot",
    "atlassian.net": "mcp_atlassian",
    "sentry.io": "mcp_sentry",
    "getsentry.com": "mcp_sentry",
    "supabase.io": "mcp_supabase",
    "intercom.io": "mcp_intercom",
    "granola.so": "mcp_granola",
    "opsera.io": "mcp_opsera",
    "shiprocket.com": "mcp_shiprocket",
    "rechargepayments.com": "mcp_recharge",
    # Names they went by before.
    "sendinblue.com": "mcp_brevo",
    "messagebird.com": "mcp_bird",
    "openphone.com": "mcp_quo",
    "convertkit.com": "mcp_kit",
}


def _connectable_servers() -> list[MCPCatalogEntry]:
    """The servers anyone can connect as they stand: at one public address,
    with a sign-in."""
    return [
        entry
        for entry in get_mcp_catalog()
        if entry.mcp_server.connection_mode == "hosted"
        and entry.mcp_server.auth_methods != ["none"]
    ]


def test_every_server_is_found_in_an_inbox_or_left_out_for_a_reason():
    """Fails for a new one. Does its vendor mail the people who have an
    account there? Then give it an entry with the domain it mails them from,
    and ``mails_outsiders`` if people without one hear from it too. Otherwise
    say in ``_LEFT_OUT`` why its mail can't tell."""
    found = {entry.mcp_name for entry in SUPPORTED_TOOL_CATALOG}
    connectable = {entry.name for entry in _connectable_servers()}

    assert connectable - found - set(_LEFT_OUT) == set()
    assert set(_LEFT_OUT) <= connectable - found


def test_a_server_is_looked_for_only_at_its_own_vendors_domains():
    """A wrong domain would put another company's mail down to this tool, so
    each has to be one the catalog's own links to the vendor are on, or be
    listed as another of theirs."""
    servers = {entry.name: entry.mcp_server for entry in get_mcp_catalog()}
    for entry in SUPPORTED_TOOL_CATALOG:
        if entry.mcp_name is None:
            continue
        server = servers[entry.mcp_name]
        theirs = {
            extract_registrable_domain(urlsplit(url).hostname or "")
            for url in (server.server_url, server.documentation_url)
            if url
        } | {domain for domain, name in _ALSO_THEIRS.items() if name == entry.mcp_name}
        assert entry.domains and set(entry.domains) <= theirs, entry.slug


def test_a_tool_that_can_be_connected_is_not_counted_as_missing():
    """Demand for a tool is only counted while nobody can connect it, so its
    entry moves to the supported list (or goes) once somebody can."""
    missing = {
        name
        for entry in UNSUPPORTED_SAAS_CATALOG
        for name in (entry.slug, _plain(entry.display_name))
    }
    connectable = {
        name
        for entry in _connectable_servers()
        for name in (entry.name.removeprefix("mcp_"), _plain(entry.display_name))
    }

    assert missing & (connectable | _discover_registered_native_providers()) == set()


def _plain(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


@pytest.mark.parametrize(
    "domain, slug",
    [
        ("notifications.shiprocket.in", "mcp_shiprocket"),
        ("fpr2.rechargeapps.com", "mcp_recharge"),
        # Trello is a server of its own, not part of Atlassian's.
        ("trello.com", "mcp_trello"),
        ("mail.atlassian.net", "mcp_atlassian"),
    ],
)
def test_a_catalog_server_is_found_by_its_vendors_mail(domain: str, slug: str):
    tool = match_supported_domain(domain)
    assert tool is not None and tool.slug == slug


def test_domain_extraction_and_subdomain_matching():
    assert extract_domain("billing@mail.github.com") == "mail.github.com"
    assert extract_domain("GitHub <notifications@github.com>") == "github.com"
    assert extract_domain("not-an-email") == ""

    assert extract_registrable_domain("mail.linear.app") == "linear.app"
    assert extract_registrable_domain("alerts.bbc.co.uk") == "bbc.co.uk"
    # Two companies under one public suffix keep their own domains.
    assert extract_registrable_domain("mail.acme.co.kr") == "acme.co.kr"
    assert extract_registrable_domain("mail.other.co.kr") == "other.co.kr"
    # A public suffix alone belongs to no organization.
    assert extract_registrable_domain("co.kr") == ""

    # Subdomain walks up to exact match.
    gh = match_supported_domain("alerts.mail.github.com")
    assert gh is not None and gh.slug == "github"

    # Multi-label domain in unsupported catalog matches exact suffix.
    aws = match_unsupported_domain("email.aws.amazon.com")
    assert aws is not None and aws.slug == "aws"

    # Unknown domains never match either catalog.
    assert match_supported_domain("unknown-startup.example") is None
    assert match_unsupported_domain("unknown-startup.example") is None


def test_quickbooks_and_zendesk_mail_matches_their_native_providers():
    # Zendesk sends ticket mail from each account's own subdomain.
    zendesk = match_supported_domain("acme.zendesk.com")
    assert zendesk is not None and zendesk.native_provider == "zendesk"
    assert zendesk.dedicated_query

    quickbooks = match_supported_domain("notification.intuit.com")
    assert quickbooks is not None and quickbooks.native_provider == "quickbooks"
    assert match_supported_domain("quickbooks.com") is quickbooks

    # A supported tool's domain never counts as unsupported roadmap demand.
    assert match_unsupported_domain("acme.zendesk.com") is None
    assert match_unsupported_domain("notification.intuit.com") is None
