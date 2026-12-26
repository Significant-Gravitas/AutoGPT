"""Tests for inbox discovery supported & unsupported SaaS catalogs."""

import json
import re
from pathlib import Path

from backend.integrations.inbox_discovery.catalog import (
    SUPPORTED_TOOL_CATALOG,
    UNSUPPORTED_SAAS_CATALOG,
    extract_domain,
    extract_registrable_domain,
    match_supported_domain,
    match_unsupported_domain,
)
from backend.integrations.providers import ProviderName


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
