from enum import Enum
from typing import Any

from backend.sdk import BlockSchemaInput

_RETIRED_DOMAIN = "security"
_CURRENT_DOMAIN = "cybersecurity"
_LEGACY_DOMAINS: dict[str, str] = {_RETIRED_DOMAIN: _CURRENT_DOMAIN}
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


def _normalize_saved_input(data: dict[str, Any]) -> dict[str, Any]:
    updates: dict[str, Any] = {}
    domain = data.get("domain")
    if isinstance(domain, str) and domain in _LEGACY_DOMAINS:
        updates["domain"] = _LEGACY_DOMAINS[domain]
    domains = data.get("domains")
    if isinstance(domains, list) and all(isinstance(name, str) for name in domains):
        normalized: list[str] = []
        seen: set[str] = set()
        for raw_name in domains:
            if not isinstance(raw_name, str):
                continue
            current = (
                _LEGACY_DOMAINS[raw_name] if raw_name in _LEGACY_DOMAINS else raw_name
            )
            if current not in seen:
                seen.add(current)
                normalized.append(current)
        if normalized != domains:
            updates["domains"] = normalized
    tag = data.get("sub_domain")
    if isinstance(tag, str) and tag in _LEGACY_TAGS:
        updates["sub_domain"] = _LEGACY_TAGS[tag]
    return {**data, **updates} if updates else data


class AnySearchDomainInput(BlockSchemaInput):
    """Inputs that normalize retired ``security`` selections to ``cybersecurity``.

    ``fill_omitted_input`` runs when a saved node is loaded or executed.
    ``validate_data`` runs on queue inputs before the base class validates
    them against the JSON schema.
    """

    @classmethod
    def fill_omitted_input(cls, data: dict[str, Any]) -> dict[str, Any]:
        return _normalize_saved_input(data)

    @classmethod
    def validate_data(cls, data, exclude_fields=None):
        return super().validate_data(cls.fill_omitted_input(data), exclude_fields)
