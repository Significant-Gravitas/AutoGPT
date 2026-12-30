"""One execution, one briefing item — shared by every consumer.

The 9am job (``backend/copilot/briefing/generate.py``) and the home dashboard
(``backend/api/features/home/briefing.py``) both describe "what happened
overnight". Composing that description in two places let the copilot thread and
the home card disagree about the same run, so both now come through here.
"""

from datetime import datetime, timezone

from backend.api.features.experts.models import Expert
from backend.data.execution import ExecutionStatus, GraphExecutionMeta
from backend.util.tenancy_urls import library_agent_path

from .models import BriefingRunItem, RunHealth

# Shared fallback for a run whose agent couldn't be resolved in the library.
DEFAULT_AGENT_NAME = "Workflow task"
_FAILED_DETAIL = "Open the run to inspect the failure and choose the next step."
_COMPLETED_DETAIL = "Completed successfully."
# Longest a summary's first sentence may run before it is clipped into a title.
_TITLE_MAX = 120
# Failures need a decision and a failed step needs a look, so both lead the
# routine completions, in that order, as in the Library's overview.
_ATTENTION_ORDER: dict[RunHealth, int] = {
    "failed": 0,
    "completed_with_errors": 1,
    "completed": 2,
}


def compose_run_outcome(
    execution: GraphExecutionMeta,
    *,
    agent_name: str,
    library_agent_id: str | None,
    expert: Expert | None,
) -> BriefingRunItem:
    """Describe one terminal execution as a briefing item.

    `execution` must have reached COMPLETED or FAILED: anything that is not
    FAILED is described as a finished run, so a still-running execution would
    be reported as done. Both callers filter to terminal statuses first.
    """
    health = execution_health(execution)
    stats = execution.stats
    # The executor only counts up, but a negative count would fail
    # BriefingRunItem's ge=0 and with it Home and the nightly briefing.
    failed_steps = max(0, stats.node_error_count) if stats else 0
    raw_summary = stats.activity_status if stats else None
    fallback_title, fallback_detail = outcome_fallbacks(
        agent_name,
        health=health,
        failed_step_count=failed_steps,
        error=stats.error if stats else None,
    )
    # Only an AI summary may become the headline. A raw exception string is the
    # detail, never the card title.
    title, detail = split_summary(
        raw_summary, fallback_title=fallback_title, fallback_detail=fallback_detail
    )
    return BriefingRunItem(
        expert_id=expert.id if expert else None,
        expert_name=expert.name if expert else None,
        expert_role=expert.role if expert else None,
        expert_avatar_url=expert.avatar_url if expert else None,
        agent_name=agent_name,
        graph_id=execution.graph_id,
        execution_id=execution.id,
        library_agent_id=library_agent_id,
        status="FAILED" if health == "failed" else "COMPLETED",
        failed_step_count=failed_steps,
        summary=raw_summary,
        title=title,
        detail=detail,
        occurred_at=as_utc_or_none(execution.ended_at or execution.started_at),
        duration_seconds=stats.duration if stats else 0,
        cost_cents=stats.cost if stats else 0,
        link=run_link(
            library_agent_id,
            execution.id,
            execution.organization_id,
            execution.team_id,
        ),
        schedule_id=execution.schedule_id,
        webhook_id=execution.webhook_id,
        trigger_source=execution.trigger_source,
    )


def execution_health(execution: GraphExecutionMeta) -> RunHealth:
    stats = execution.stats
    return _health(execution.status, stats.node_error_count if stats else 0)


def item_health(item: BriefingRunItem) -> RunHealth:
    """The same rule read off a stored item, so the briefing a job wrote
    classifies its runs the way a live recompute would."""
    return _health(item.status, item.failed_step_count)


def attention_order(health: RunHealth) -> int:
    """Sort key that puts the runs needing a look ahead of routine ones."""
    return _ATTENTION_ORDER[health]


def _health(status: str, failed_step_count: int) -> RunHealth:
    # ExecutionStatus is a StrEnum, so a stored "FAILED" compares equal too.
    if status == ExecutionStatus.FAILED:
        return "failed"
    return "completed_with_errors" if failed_step_count > 0 else "completed"


def outcome_fallbacks(
    agent_name: str, *, health: RunHealth, failed_step_count: int, error: str | None
) -> tuple[str, str]:
    """Headline and detail for a run that carries no AI summary."""
    if health == "failed":
        return f"{agent_name} needs a retry", error or _FAILED_DETAIL
    if health == "completed_with_errors":
        # The Library's wording (`frontend/src/lib/run-health.ts`).
        steps = "1 step" if failed_step_count == 1 else f"{failed_step_count} steps"
        return f"{agent_name} finished", f"Completed with errors: {steps} failed."
    return f"{agent_name} finished", _COMPLETED_DETAIL


def split_summary(
    value: str | None, *, fallback_title: str, fallback_detail: str
) -> tuple[str, str]:
    compact = " ".join(value.split()) if value else ""
    if not compact:
        return fallback_title, fallback_detail
    if ". " not in compact:
        return compact[:_TITLE_MAX], fallback_detail
    title, detail = compact.split(". ", 1)
    # A first sentence can run past the limit too — clip it like the
    # single-sentence branch, or one rambling summary becomes a card headline
    # hundreds of characters wide.
    return f"{title[: _TITLE_MAX - 1].rstrip()}.", detail


def run_link(
    library_agent_id: str | None,
    execution_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> str | None:
    """Deep link that opens a specific run on the library agent page.

    ``activeTab``/``activeItem`` are the params that page actually parses
    (see ``NewAgentLibraryView``). Both ids are encoded with ``safe=""`` so
    they stay single components: ``quote`` keeps ``/`` by default, and an id
    carrying one would otherwise redraw the path boundary. That also stops a
    link target from carrying markdown or URL metacharacters.

    Same route contract as the frontend's ``getReviewLink``
    (``frontend/src/lib/review-links.ts``) — change both together.
    """
    if not library_agent_id:
        return None
    return library_agent_path(
        library_agent_id,
        organization_id,
        team_id,
        active_tab="runs",
        active_item=execution_id,
    )


def as_utc(value: datetime) -> datetime:
    """Stored timestamps can come back naive; comparing those to an aware `now`
    raises, so pin anything naive to UTC before it reaches arithmetic or sorting.
    """
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def as_utc_or_none(value: datetime | None) -> datetime | None:
    return as_utc(value) if value else None
