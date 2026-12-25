from enum import Enum
from typing import Any

from backend.sdk import BlockSchemaInput

_RETIRED_DOMAIN = "security"
_CURRENT_DOMAIN = "cybersecurity"
_LEGACY_DOMAINS = {_RETIRED_DOMAIN: _CURRENT_DOMAIN}
_LEGACY_TAGS = {
    f"{_RETIRED_DOMAIN}.{suffix}": f"{_CURRENT_DOMAIN}.{suffix}"
    for suffix in ("asset", "malware", "threat_intel", "vuln")
}
_READ_PREFIXES = {
    "code.doc": "> read_id: ",
    "code.qa": "> read_id: ",
    "code.snippet": "// read_id: ",
}


class AnySearchDomain(Enum):
    ACADEMIC = "academic"
    AGRICULTURE = "agriculture"
    BUSINESS = "business"
    CODE = "code"
    CYBERSECURITY = _CURRENT_DOMAIN
    ENERGY = "energy"
    ENVIRONMENT = "environment"
    FILM = "film"
    FINANCE = "finance"
    GAMING = "gaming"
    GENERAL = "general"
    HEALTH = "health"
    IP = "ip"
    LEGAL = "legal"
    RESOURCE = "resource"
    SOCIAL_MEDIA = "social_media"
    TRAVEL = "travel"

    @classmethod
    def _missing_(cls, value: object):
        if isinstance(value, str) and (current := _LEGACY_DOMAINS.get(value)):
            return cls(current)
        return None


def precision_enabled(params: dict[str, Any] | None) -> bool:
    if not params:
        return False
    value = params.get("precision")
    return value is True or (isinstance(value, str) and value == "true")


def _normalize_saved_input(data: dict[str, Any]) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    domain = data.get("domain")
    if isinstance(domain, str) and domain in _LEGACY_DOMAINS:
        updates["domain"] = _LEGACY_DOMAINS[domain]
    domains = data.get("domains")
    if isinstance(domains, list) and any(
        isinstance(name, str) and name in _LEGACY_DOMAINS for name in domains
    ):
        normalized = []
        for name in domains:
            current = _LEGACY_DOMAINS.get(name, name) if isinstance(name, str) else name
            if current == _CURRENT_DOMAIN and current in normalized:
                continue
            normalized.append(current)
        updates["domains"] = normalized
    tag = data.get("sub_domain")
    if isinstance(tag, str) and tag in _LEGACY_TAGS:
        updates["sub_domain"] = _LEGACY_TAGS[tag]
    return {**data, **updates} if updates else data


class AnySearchDomainInput(BlockSchemaInput):
    """Inputs whose saved ``security`` selections load as ``cybersecurity``."""

    @classmethod
    def fill_omitted_input(cls, data: dict[str, Any]) -> dict[str, Any]:
        """Normalize a saved selection when a node is loaded or run.

        Queue validation also calls ``validate_data`` before constructing a
        Pydantic model, so both paths use the same normalization.
        """
        return _normalize_saved_input(data)

    @classmethod
    def validate_data(cls, data, exclude_fields=None):
        return super().validate_data(cls.fill_omitted_input(data), exclude_fields)
