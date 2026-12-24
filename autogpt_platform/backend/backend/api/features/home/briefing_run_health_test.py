"""A failed step doesn't fail its run: the executor counts it in the run's
`stats.node_error_count` and the run still ends COMPLETED
(`backend/executor/manager.py`). Home tells such a run apart the way the
Library does, on the briefing's live and persisted paths and on Recent work."""

import json
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import pytest
from prisma.enums import AgentExecutionStatus, ResourceVisibility
from prisma.models import AgentGraphExecution

from backend.copilot.briefing.generate import AgentInfo
from backend.copilot.briefing.generate import compose_briefing as compose_job_briefing
from backend.copilot.briefing.models import BriefingContent
from backend.data.execution import GraphExecutionMeta
from backend.data.model import GraphExecutionStats

from .briefing import compose_briefing
from .helpers import AgentRef
from .models import HomeBriefing
from .recent_work import compose_recent_work

NOW = datetime(2026, 8, 10, 9, 0, tzinfo=timezone.utc)
AGENTS = {"graph-1": AgentRef(name="Inbox triage", library_agent_id="lib-1")}
COMPLETED = AgentExecutionStatus.COMPLETED


def _run(
    exec_id: str,
    *,
    status: AgentExecutionStatus = COMPLETED,
    failed_steps: int = 0,
    hours_ago: float,
) -> GraphExecutionMeta:
    """A run read back the way the executor left it: every failed step adds
    one to `node_error_count` in the stats it writes."""
    ended_at = NOW - timedelta(hours=hours_ago)
    stats = GraphExecutionStats(
        walltime=42.0, node_count=4, node_error_count=failed_steps, cost=7
    )
    return GraphExecutionMeta.from_db(
        AgentGraphExecution(
            id=exec_id,
            createdAt=ended_at - timedelta(minutes=1),
            startedAt=ended_at - timedelta(minutes=1),
            endedAt=ended_at,
            isDeleted=False,
            executionStatus=status,
            agentGraphId="graph-1",
            agentGraphVersion=1,
            userId="user-1",
            organizationId="org-1",
            isShared=False,
            visibility=ResourceVisibility.PRIVATE,
            # Prisma hands a Json column back as its text.
            stats=json.dumps(stats.model_dump(mode="json")),
        )
    )


# Newest first, as `get_graph_executions` returns them. The run whose steps
# failed is older than the routine one, so recency alone would bury it.
RUNS = [
    _run("routine", hours_ago=1),
    _run("partial", failed_steps=2, hours_ago=2),
    _run("broken", status=AgentExecutionStatus.FAILED, failed_steps=1, hours_ago=3),
]


def _stored(runs: list[GraphExecutionMeta]) -> BriefingContent:
    """The nightly job's row for these runs, as home reads it back."""
    content = compose_job_briefing(
        experts=[],
        executions=runs,
        reviews=[],
        agent_info_by_graph_id={"graph-1": AgentInfo("Inbox triage", "lib-1")},
        generated_at=NOW,
        tz_name="UTC",
    )
    assert content is not None
    return BriefingContent.model_validate(content.model_dump(mode="json"))


def _live(runs: list[GraphExecutionMeta]) -> HomeBriefing:
    return compose_briefing(
        now=NOW, executions=runs, expert_by_id={}, agent_by_graph=AGENTS
    )


def _persisted(runs: list[GraphExecutionMeta]) -> HomeBriefing:
    return compose_briefing(
        now=NOW,
        executions=runs,
        expert_by_id={},
        agent_by_graph=AGENTS,
        persisted=_stored(runs),
    )


def _counts(briefing: HomeBriefing) -> tuple[int, int, int, int]:
    return (
        briefing.completed_count,
        briefing.completed_with_errors_count,
        briefing.failed_count,
        briefing.routine_count,
    )


@pytest.mark.parametrize("compose", [_live, _persisted], ids=["live", "persisted"])
def test_a_run_whose_step_failed_completed_with_errors(
    compose: Callable[[list[GraphExecutionMeta]], HomeBriefing],
) -> None:
    briefing = compose(RUNS)

    assert [(outcome.id, outcome.status) for outcome in briefing.outcomes] == [
        ("broken", "failed"),
        ("partial", "completed_with_errors"),
        ("routine", "completed"),
    ]
    partial = briefing.outcomes[1]
    assert partial.failed_step_count == 2
    # With no AI summary to show, the fallback must not call it a success.
    assert (partial.title, partial.summary) == (
        "Inbox triage finished",
        "Completed with errors: 2 steps failed.",
    )
    assert _counts(briefing) == (1, 1, 1, 0)


def test_the_nightly_cap_keeps_the_run_whose_step_failed() -> None:
    """The job lists at most 10 runs. One that needs a look must make the
    list ahead of newer routine ones, or the briefing would leave out the run
    worth opening while a live recompute leads with it."""
    runs = [_run(f"routine-{index}", hours_ago=1 + index / 10) for index in range(11)]
    runs.append(_run("partial", failed_steps=3, hours_ago=5))

    stored = _stored(runs)
    live, persisted = _live(runs), _persisted(runs)

    assert stored.run_items[0].execution_id == "partial"
    assert stored.run_items[0].failed_step_count == 3
    assert (stored.completed_total, stored.completed_with_errors_total) == (12, 1)
    assert persisted.outcomes == live.outcomes
    assert persisted.outcomes[0].status == "completed_with_errors"
    assert _counts(persisted) == _counts(live) == (11, 1, 0, 8)


def test_runs_with_failed_steps_past_the_cap_still_count() -> None:
    """The stored total carries the ones the job could not list, as it does
    for completions and failures."""
    runs = [
        _run(f"partial-{index}", failed_steps=1, hours_ago=1 + index / 10)
        for index in range(11)
    ]

    stored = _stored(runs)
    live, persisted = _live(runs), _persisted(runs)

    assert {outcome.status for outcome in persisted.outcomes} == {
        "completed_with_errors"
    }
    assert (len(stored.run_items), stored.completed_with_errors_total) == (10, 11)
    assert _counts(persisted) == _counts(live) == (0, 11, 0, 0)


def test_a_row_stored_before_failed_steps_were_counted_still_reads() -> None:
    """Such a row carries no per-run count and no total, so its runs stay the
    plain completions its thread message reported, while a run that finished
    after the row is still told apart."""
    row = _stored([_run("stored-run", hours_ago=1)]).model_dump(mode="json")
    row.pop("completed_with_errors_total", None)
    for item in row["run_items"]:
        item.pop("failed_step_count", None)
    later = _run("partial", failed_steps=1, hours_ago=-1)

    briefing = compose_briefing(
        now=NOW + timedelta(hours=2),
        executions=[later],
        expert_by_id={},
        agent_by_graph=AGENTS,
        persisted=BriefingContent.model_validate(row),
    )

    assert [(outcome.id, outcome.status) for outcome in briefing.outcomes] == [
        ("partial", "completed_with_errors"),
        ("stored-run", "completed"),
    ]
    assert briefing.outcomes[0].summary == "Completed with errors: 1 step failed."
    assert _counts(briefing) == (1, 1, 0, 0)


def test_a_later_failure_leads_the_briefings_run_whose_step_failed() -> None:
    """A failure needs a decision, so one that finished after the briefing
    still sorts above the briefing's own run with failed steps."""
    stored = _stored([_run("partial", failed_steps=1, hours_ago=1)])
    later = _run("broken", status=AgentExecutionStatus.FAILED, hours_ago=-1)

    briefing = compose_briefing(
        now=NOW + timedelta(hours=2),
        executions=[later],
        expert_by_id={},
        agent_by_graph=AGENTS,
        persisted=stored,
    )

    assert [(outcome.id, outcome.status) for outcome in briefing.outcomes] == [
        ("broken", "failed"),
        ("partial", "completed_with_errors"),
    ]
    assert _counts(briefing) == (0, 1, 1, 0)


def test_recent_work_counts_it_apart_and_lists_it_with_the_runs_needing_a_look() -> (
    None
):
    work = compose_recent_work(
        now=NOW,
        executions=RUNS,
        events=[],
        expert_by_id={},
        agent_by_graph=AGENTS,
        session_titles={},
    )

    runs = work.groups[0].runs
    assert [(run.id, run.status) for run in runs] == [
        ("broken", "failed"),
        ("partial", "completed_with_errors"),
        ("routine", "completed"),
    ]
    assert runs[1].failed_step_count == 2
    assert (
        work.completed_count,
        work.completed_with_errors_count,
        work.failed_count,
    ) == (1, 1, 1)
