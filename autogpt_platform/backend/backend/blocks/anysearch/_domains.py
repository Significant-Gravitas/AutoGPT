from enum import Enum
from typing import Any

from pydantic import field_validator

from backend.sdk import BlockSchemaInput

_RETIRED_DOMAIN = "security"


class AnySearchDomain(Enum):
    ACADEMIC = "academic"
    AGRICULTURE = "agriculture"
    BUSINESS = "business"
    CODE = "code"
    CYBERSECURITY = "cybersecurity"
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
        if value == _RETIRED_DOMAIN:
            return cls.CYBERSECURITY
        return None


_LEGACY_TAGS = {
    f"{_RETIRED_DOMAIN}.{suffix}": f"{AnySearchDomain.CYBERSECURITY.value}.{suffix}"
    for suffix in ("asset", "malware", "threat_intel", "vuln")
}


class AnySearchDomainInput(BlockSchemaInput):
    """Normalize saved selections without offering retired names in the editor."""

    @field_validator("sub_domain", check_fields=False)
    @classmethod
    def current_tag(cls, tag: str | None) -> str | None:
        return _LEGACY_TAGS.get(tag, tag) if tag else tag

    @classmethod
    def fill_omitted_input(cls, data: dict[str, Any]) -> dict[str, Any]:
        domains = data.get("domains")
        if isinstance(domains, list) and _RETIRED_DOMAIN in domains:
            current = AnySearchDomain.CYBERSECURITY.value
            normalized = []
            for name in domains:
                if name == _RETIRED_DOMAIN:
                    name = current
                if name != current or current not in normalized:
                    normalized.append(name)
            return {**data, "domains": normalized}
        if data.get("domain") == _RETIRED_DOMAIN:
            data = {**data, "domain": AnySearchDomain.CYBERSECURITY.value}
        tag = data.get("sub_domain")
        if isinstance(tag, str) and tag in _LEGACY_TAGS:
            data = {**data, "sub_domain": _LEGACY_TAGS[tag]}
        return data

    @classmethod
    def validate_data(cls, data, exclude_fields=None):
        # Queue validation can precede both node loading and Pydantic coercion.
        return super().validate_data(cls.fill_omitted_input(data), exclude_fields)
