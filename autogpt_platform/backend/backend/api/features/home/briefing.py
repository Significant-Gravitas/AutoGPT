"""The "what happened overnight" card on /home.

The 9am job persists a `UserBriefing` and posts it into the copilot thread, so
that row — not a fresh 24h recompute — is what the card anchors on. Runs that
reached a terminal state *after* the row was generated are appended live, so a
run finishing at 10:30am shows up on the next poll rather than tomorrow morning.
"""

from collections import Counter
from datetime import datetime, timedelta
from typing import Literal

from backend.api.features.experts.models import Expert
from backend.copilot.briefing.models import BriefingContent, BriefingRunItem
from backend.copilot.briefing.outcome import (
    as_utc,
    as_utc_or_none,
    attention_order,
    compose_run_outcome,
    execution_health,
    item_health,
    outcome_fallbacks,
)
from backend.data.execution import ExecutionStatus, ExecutionTrigger, GraphExecutionMeta

from .helpers import UNKNOWN_AGENT, AgentRef, to_home_expert
from .models import (
    AUTOPILOT_BRIEFING_AUTHOR,
    HomeBriefing,
    HomeBriefingOutcome,
    HomeExpert,
)

_MAX_OUTCOMES = 4
_BRIEFING_WINDOW = timedelta(hours=24)


def compose_briefing(
    *,
    now: datetime,
    executions: list[GraphExecutionMeta],
    expert_by_id: dict[str, Expert],
    agent_by_graph: dict[str, AgentRef],
    persisted: BriefingContent | None = None,
) -> HomeBriefing:
    if persisted is None:
        window_start = now - _BRIEFING_WINDOW
        return _briefing(
            generated_at=now,
            window_started_at=window_start,
            outcomes=_live_outcomes(
                executions, window_start, now, expert_by_id, agent_by_graph
            ),
            source="live",
        )

    generated_at = as_utc(persisted.generated_at)
    anchored = [to_outcome(item, expert_by_id) for item in persisted.run_items]
    anchored_ids = {outcome.id for outcome in anchored}
    fresh = [
        outcome
        for outcome in _live_outcomes(
            executions, generated_at, now, expert_by_id, agent_by_graph
        )
        if outcome.id not in anchored_ids
    ]
    # Stable sort: failures need a decision and failed steps a look, so they
    # lead, and within a status group the briefing's own ordering survives
    # ahead of the newer runs.
    merged = anchored + fresh
    merged.sort(key=lambda outcome: attention_order(outcome.status))
    # `run_items` is capped by the job, so the anchor is a slice of the night
    # rather than all of it. The stored totals carry the rest; without them a
    # 12-run night would report the 10 that fit.
    listed = Counter(outcome.status for outcome in anchored)
    with_errors = persisted.completed_with_errors_total
    return _briefing(
        generated_at=generated_at,
        window_started_at=generated_at - _BRIEFING_WINDOW,
        outcomes=merged,
        source="persisted",
        narrative=persisted.narrative,
        omitted_completed=max(
            0, persisted.completed_total - with_errors - listed["completed"]
        ),
        omitted_completed_with_errors=max(
            0, with_errors - listed["completed_with_errors"]
        ),
        omitted_failed=max(0, persisted.failed_total - listed["failed"]),
    )


def _briefing(
    *,
    generated_at: datetime,
    window_started_at: datetime,
    outcomes: list[HomeBriefingOutcome],
    source: Literal["persisted", "live"],
    narrative: str | None = None,
    omitted_completed: int = 0,
    omitted_completed_with_errors: int = 0,
    omitted_failed: int = 0,
) -> HomeBriefing:
    """`omitted_*` are runs the briefing covered but did not list, so they
    count toward the totals (and the routine overflow) without a card."""
    listed = Counter(outcome.status for outcome in outcomes)
    completed = listed["completed"] + omitted_completed
    shown = outcomes[:_MAX_OUTCOMES]
    shown_completed = sum(outcome.status == "completed" for outcome in shown)
    return HomeBriefing(
        author=AUTOPILOT_BRIEFING_AUTHOR,
        generated_at=generated_at,
        window_started_at=window_started_at,
        completed_count=completed,
        completed_with_errors_count=(
            listed["completed_with_errors"] + omitted_completed_with_errors
        ),
        failed_count=listed["failed"] + omitted_failed,
        routine_count=max(0, completed - shown_completed),
        outcomes=shown,
        narrative=narrative,
        source=source,
    )


def _live_outcomes(
    executions: list[GraphExecutionMeta],
    since: datetime,
    now: datetime,
    expert_by_id: dict[str, Expert],
    agent_by_graph: dict[str, AgentRef],
) -> list[HomeBriefingOutcome]:
    return [
        to_outcome(item, expert_by_id)
        for item in live_run_items(executions, since, now, expert_by_id, agent_by_graph)
    ]


def live_run_items(
    executions: list[GraphExecutionMeta],
    since: datetime,
    now: datetime,
    expert_by_id: dict[str, Expert],
    agent_by_graph: dict[str, AgentRef],
) -> list[BriefingRunItem]:
    """Every run that reached a terminal state inside the window: failures,
    then runs whose steps failed, then the rest, most recent first within
    each."""
    terminal = [
        execution
        for execution in executions
        if execution.status in {ExecutionStatus.COMPLETED, ExecutionStatus.FAILED}
        and _occurred_at(execution, now) >= since
    ]
    terminal.sort(
        key=lambda execution: (
            attention_order(execution_health(execution)),
            -_occurred_at(execution, now).timestamp(),
        )
    )
    return [
        _run_item(execution, expert_by_id, agent_by_graph) for execution in terminal
    ]


def _run_item(
    execution: GraphExecutionMeta,
    expert_by_id: dict[str, Expert],
    agent_by_graph: dict[str, AgentRef],
) -> BriefingRunItem:
    agent = agent_by_graph.get(execution.graph_id, UNKNOWN_AGENT)
    return compose_run_outcome(
        execution,
        agent_name=agent.name,
        library_agent_id=agent.library_agent_id,
        expert=expert_by_id.get(execution.expert_id or ""),
    )


def to_outcome(
    item: BriefingRunItem, expert_by_id: dict[str, Expert]
) -> HomeBriefingOutcome:
    health = item_health(item)
    # `error=None` because there is no error left to pass: the shared composer
    # already resolved it into `item.detail`. These fallbacks only cover an
    # item whose text fields are empty (a row older than them, or one the
    # activity gate scrubbed).
    fallback_title, fallback_detail = outcome_fallbacks(
        item.agent_name,
        health=health,
        failed_step_count=item.failed_step_count,
        error=None,
    )
    return HomeBriefingOutcome(
        id=item.execution_id,
        status=health,
        failed_step_count=item.failed_step_count,
        title=item.title or fallback_title,
        summary=item.detail or fallback_detail,
        expert=_expert(item, expert_by_id),
        agent_name=item.agent_name,
        occurred_at=as_utc_or_none(item.occurred_at),
        duration_seconds=item.duration_seconds,
        cost_cents=item.cost_cents,
        link=item.link,
        trigger=_trigger(item),
    )


def _trigger(item: BriefingRunItem) -> Literal["schedule", "webhook", "manual"]:
    if item.schedule_id or item.trigger_source == ExecutionTrigger.SCHEDULE:
        return "schedule"
    if item.webhook_id or item.trigger_source == ExecutionTrigger.WEBHOOK:
        return "webhook"
    return "manual"


def _expert(
    item: BriefingRunItem, expert_by_id: dict[str, Expert]
) -> HomeExpert | None:
    """Prefer the live expert record; a stored briefing keeps its own copy of
    the display fields for an expert that has since been archived or renamed."""
    live = expert_by_id.get(item.expert_id or "")
    if live:
        return to_home_expert(live)
    if not item.expert_id or not item.expert_name:
        return None
    return HomeExpert(
        id=item.expert_id,
        name=item.expert_name,
        role=item.expert_role or "",
        avatar_url=item.expert_avatar_url,
    )


def _occurred_at(execution: GraphExecutionMeta, now: datetime) -> datetime:
    return as_utc(execution.ended_at or execution.started_at or now)
