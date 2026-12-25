from enum import Enum
from typing import Any

from pydantic import field_validator

from backend.sdk import BlockSchemaInput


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
        if value == "security":
            return cls.CYBERSECURITY
        return None


_LEGACY_TAGS = {
    f"security.{suffix}": f"cybersecurity.{suffix}"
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
        if isinstance(domains, list) and "security" in domains:
            return {
                **data,
                "domains": [
                    AnySearchDomain.CYBERSECURITY.value if d == "security" else d
                    for d in domains
                ],
            }
        if data.get("domain") == "security":
            data = {**data, "domain": AnySearchDomain.CYBERSECURITY.value}
        tag = data.get("sub_domain")
        if isinstance(tag, str) and tag in _LEGACY_TAGS:
            data = {**data, "sub_domain": _LEGACY_TAGS[tag]}
        return data

    @classmethod
    def validate_data(cls, data, exclude_fields=None):
        # Queue validation can precede both node loading and Pydantic coercion.
        return super().validate_data(cls.fill_omitted_input(data), exclude_fields)
