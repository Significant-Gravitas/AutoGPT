"""Data models for privacy-preserving inbox tool discovery.

Raw message headers (``InboxMessageHeader``) live strictly in memory for the
duration of a scan and are never persisted, cached, or logged. Only canonical
tool slugs, confidence tiers, and coarse evidence kinds leave the classifier.
"""

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

MailProvider = Literal["google", "microsoft"]
Confidence = Literal["high", "medium"]
EvidenceKind = Literal[
    "billing",
    "security",
    "workspace",
    "transactional",
    "notification",
]

_CONFIDENCE_RANK: dict[Confidence, int] = {"high": 2, "medium": 1}
_EVIDENCE_RANK: dict[EvidenceKind, int] = {
    "billing": 5,
    "security": 4,
    "workspace": 3,
    "transactional": 2,
    "notification": 1,
}


class InboxMessageHeader(BaseModel):
    """Transient header-only view of a single inbox message. Never stored."""

    from_name: str = ""
    from_email: str = ""
    subject: str = ""
    received_at: str = ""
    has_list_unsubscribe: bool | None = None


class DetectedTool(BaseModel):
    """A supported AutoGPT integration detected in the user's inbox."""

    slug: str
    display_name: str
    native_provider: str | None = None
    mcp_name: str | None = None
    category: str
    confidence: Confidence
    evidence: list[EvidenceKind] = Field(default_factory=list)
    sources: list[MailProvider] = Field(default_factory=list)


class UnsupportedToolDemand(BaseModel):
    """An allowlisted SaaS tool not yet supported by AutoGPT.

    ``slug`` is strictly drawn from the static unsupported-SaaS registry so
    personal, company, or unknown domains are never persisted or emitted.
    """

    slug: str
    display_name: str
    category: str
    confidence: Confidence
    sources: list[MailProvider] = Field(default_factory=list)


class InboxScanStats(BaseModel):
    queries_run: int = 0
    messages_inspected: int = 0
    duration_ms: int = 0
    partial: bool = False


class InboxDiscoveryResult(BaseModel):
    """Cached, PII-free result of scanning one or both connected inboxes."""

    scanned_providers: list[MailProvider] = Field(default_factory=list)
    partial_providers: list[MailProvider] = Field(
        default_factory=list,
        description=(
            "Scanned providers whose latest scan was cut short: their tools "
            "are kept, and the next discovery scans them again."
        ),
    )
    detected_tools: list[DetectedTool] = Field(default_factory=list)
    unsupported_tools: list[UnsupportedToolDemand] = Field(default_factory=list)
    scanned_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    stats: InboxScanStats = Field(default_factory=InboxScanStats)

    def scanned_in_full(self, provider: MailProvider) -> bool:
        """Whether *provider*'s latest scan read everything it set out to."""
        return (
            provider in self.scanned_providers
            and provider not in self.partial_providers
        )

    def native_provider_ids(
        self, *, min_confidence: Confidence = "medium"
    ) -> list[str]:
        """Connectable native provider IDs ordered by confidence and evidence."""
        threshold = _CONFIDENCE_RANK[min_confidence]
        seen: set[str] = set()
        out: list[str] = []
        for tool in self.detected_tools:
            if _CONFIDENCE_RANK[tool.confidence] < threshold:
                continue
            provider = tool.native_provider
            if not provider or provider in ("google", "microsoft") or provider in seen:
                continue
            seen.add(provider)
            out.append(provider)
        return out

    def tool_display_names(
        self,
        *,
        limit: int = 12,
        min_confidence: Confidence = "medium",
    ) -> list[str]:
        """Human-readable names of detected supported tools for prompt context."""
        threshold = _CONFIDENCE_RANK[min_confidence]
        seen: set[str] = set()
        out: list[str] = []
        for tool in self.detected_tools:
            if len(out) >= limit:
                break
            if _CONFIDENCE_RANK[tool.confidence] < threshold:
                continue
            if tool.display_name in seen:
                continue
            seen.add(tool.display_name)
            out.append(tool.display_name)
        return out

    def merge(self, other: "InboxDiscoveryResult") -> "InboxDiscoveryResult":
        """Combine detections from two scans (e.g. Google + Microsoft).

        *other* is the newer: for a provider it scanned, its scan decides
        whether that provider is finished.
        """
        providers: list[MailProvider] = list(
            dict.fromkeys([*self.scanned_providers, *other.scanned_providers])
        )
        still_partial: list[MailProvider] = [
            p for p in self.partial_providers if p not in other.scanned_providers
        ]
        partial: list[MailProvider] = list(
            dict.fromkeys([*still_partial, *other.partial_providers])
        )

        tools_by_slug: dict[str, DetectedTool] = {}
        for tool in [*self.detected_tools, *other.detected_tools]:
            existing = tools_by_slug.get(tool.slug)
            if existing is None:
                tools_by_slug[tool.slug] = tool.model_copy(deep=True)
                continue
            best_conf: Confidence = (
                "high"
                if existing.confidence == "high" or tool.confidence == "high"
                else "medium"
            )
            evidence = sorted(
                set(existing.evidence) | set(tool.evidence),
                key=lambda k: -_EVIDENCE_RANK[k],
            )
            sources: list[MailProvider] = list(
                dict.fromkeys([*existing.sources, *tool.sources])
            )
            tools_by_slug[tool.slug] = existing.model_copy(
                update={
                    "confidence": best_conf,
                    "evidence": evidence,
                    "sources": sources,
                }
            )

        unsupported_by_slug: dict[str, UnsupportedToolDemand] = {}
        for item in [*self.unsupported_tools, *other.unsupported_tools]:
            existing_u = unsupported_by_slug.get(item.slug)
            if existing_u is None:
                unsupported_by_slug[item.slug] = item.model_copy(deep=True)
                continue
            best_u_conf: Confidence = (
                "high"
                if existing_u.confidence == "high" or item.confidence == "high"
                else "medium"
            )
            u_sources: list[MailProvider] = list(
                dict.fromkeys([*existing_u.sources, *item.sources])
            )
            unsupported_by_slug[item.slug] = existing_u.model_copy(
                update={"confidence": best_u_conf, "sources": u_sources}
            )

        sorted_tools = sorted(
            tools_by_slug.values(),
            key=lambda t: (
                -_CONFIDENCE_RANK[t.confidence],
                -max((_EVIDENCE_RANK[e] for e in t.evidence), default=0),
                -len(t.sources),
                t.slug,
            ),
        )
        sorted_unsupported = sorted(
            unsupported_by_slug.values(),
            key=lambda u: (
                -_CONFIDENCE_RANK[u.confidence],
                -len(u.sources),
                u.slug,
            ),
        )

        return InboxDiscoveryResult(
            scanned_providers=providers,
            partial_providers=partial,
            detected_tools=sorted_tools,
            unsupported_tools=sorted_unsupported,
            scanned_at=max(self.scanned_at, other.scanned_at),
            stats=InboxScanStats(
                queries_run=self.stats.queries_run + other.stats.queries_run,
                messages_inspected=(
                    self.stats.messages_inspected + other.stats.messages_inspected
                ),
                duration_ms=max(self.stats.duration_ms, other.stats.duration_ms),
                partial=bool(partial),
            ),
        )
