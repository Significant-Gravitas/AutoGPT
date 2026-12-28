"""Lightweight Pydantic models for dream pass gather inputs.

Kept separate from :mod:`backend.copilot.dream.fetch` so database row models
(:mod:`backend.data.dream_pass_models`) and JSON serializers
(:mod:`backend.copilot.dream.input_bundle`) do not pull in Graphiti / FalkorDB
drivers at import time.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from backend.copilot.graphiti.memory_model import RecallStamp
from backend.copilot.graphiti.scope import MemoryScope


class EpisodeRow(BaseModel):
    uuid: str
    name: str | None
    content: str | None
    source_description: str | None
    valid_at: str | None  # ISO timestamp
    created_at: str | None


class FactRow(RecallStamp):
    """An active fact and its recall stamps (all ``None``: never recalled)."""

    source: str | None
    target: str | None
    name: str | None
    fact: str | None
    scope: str | None
    confidence: float | None
    status: str | None
    created_at: str | None


class SessionRow(BaseModel):
    session_id: str
    title: str | None
    created_at: datetime | None
    body: str  # truncated to MAX_SESSION_BODY_BYTES


class DreamInput(BaseModel):
    """The whole gather-step bundle handed to the phase 1 prompt."""

    user_id: str
    expert_id: str | None = None
    organization_id: str | None = None
    group_id: str
    window_start: datetime
    window_end: datetime
    episodes: list[EpisodeRow] = Field(default_factory=list)
    facts: list[FactRow] = Field(default_factory=list)
    recent_sessions: list[SessionRow] = Field(default_factory=list)
    # Convenience — phase 3 sanitizer needs to know which uuids the dream
    # is "aware of" so it can reject demotions for unknown edges.
    known_fact_uuids: set[str] = Field(default_factory=set)
    known_episode_uuids: set[str] = Field(default_factory=set)

    @property
    def memory_scope(self) -> MemoryScope:
        scope = MemoryScope.build(self.user_id, self.expert_id, self.organization_id)
        if scope.group_id != self.group_id:
            raise ValueError("Dream input memory scope mismatch")
        return scope
