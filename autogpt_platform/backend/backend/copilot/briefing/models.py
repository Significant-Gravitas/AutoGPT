from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

# What a finished run comes to, by the Library's rule
# (`frontend/src/lib/run-health.ts`): a failed step doesn't fail its run, so a
# COMPLETED run whose steps errored "completed with errors".
RunHealth = Literal["completed", "completed_with_errors", "failed"]


class BriefingRunItem(BaseModel):
    expert_id: str | None
    expert_name: str | None
    expert_avatar_url: str | None
    agent_name: str
    graph_id: str
    execution_id: str
    library_agent_id: str | None
    status: str
    # Raw `stats.activity_status`, kept verbatim for the markdown renderer.
    summary: str | None
    link: str | None
    # Card fields the home dashboard reads off a stored briefing. All default,
    # so a stored row that predates them still validates — the home mapper
    # falls back to the agent-name headline when `title` is empty.
    expert_role: str | None = None
    title: str = ""
    detail: str = ""
    occurred_at: datetime | None = None
    duration_seconds: float = 0
    cost_cents: int = 0
    # What started the run when it was not a person: the scheduler job or
    # the webhook. Both None for a run started by hand and for rows stored
    # before the fields existed.
    schedule_id: str | None = None
    webhook_id: str | None = None
    # The execution's own `trigger_source`, set even when a schedule created
    # before its job carried a `schedule_id` fired the run.
    trigger_source: str | None = None
    # The run's `stats.node_error_count`. A row stored before the field
    # existed reads as 0, so its completed runs stay plain completions.
    failed_step_count: int = Field(default=0, ge=0)
    # True when `agent_name` is the workflow's graph title (its Library entry
    # keeps no name). The user sees it; the chat's model-readable copy of the
    # briefing names the run with the placeholder instead.
    name_is_graph_title: bool = False


class BriefingDecisionItem(BaseModel):
    node_exec_id: str
    graph_exec_id: str | None
    title: str
    expert_id: str | None
    expert_name: str | None
    expert_avatar_url: str | None
    link: str


class BriefingContent(BaseModel):
    generated_at: datetime
    timezone: str
    zero_expert_fallback: bool
    run_items: list[BriefingRunItem]
    decision_items: list[BriefingDecisionItem]
    # Pre-cap totals. Each list above is truncated for rendering, so these are
    # what a consumer counts from; they default to 0 both so rows stored before
    # the field existed still validate and so "<= len(<list>)" reads as
    # "nothing was truncated". `ge=0` because a stored row is treated as
    # canonical — a negative count is a corrupt row, and failing validation
    # sends both readers down their existing recompute path rather than
    # letting it reach the card.
    decision_total: int = Field(default=0, ge=0)
    # Split by outcome because home reports completed and failed separately.
    completed_total: int = Field(default=0, ge=0)
    failed_total: int = Field(default=0, ge=0)
    # How many of `completed_total` had a step fail. A subset rather than a
    # third bucket, so `completed_total` keeps counting every completed run
    # for its other readers, and a row stored before the field reads as none.
    completed_with_errors_total: int = Field(default=0, ge=0)
    # The AI-voice lede (see `narrative.py`), written once by the 9am job.
    # Optional because it is best-effort: rows stored before the field existed,
    # and any briefing whose narrative call failed, carry None and render as
    # template-only.
    narrative: str | None = None
