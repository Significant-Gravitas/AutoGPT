"""Compose the Home "Recent work" feed: one group per actor.

The card answers "who did what this week". Every run that finished and
every durable thing produced — files written, integration actions taken,
schedules set up — is attributed to the expert, workflow, or Otto
that did it, so the two feeds land in the same block instead of describing
the same day from different angles.
"""

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Literal

from backend.api.features.experts.models import Expert
from backend.blocks import get_blocks
from backend.blocks.llm import LLM_PROVIDER_NAMES
from backend.copilot.briefing.models import BriefingRunItem
from backend.copilot.briefing.outcome import as_utc, item_health
from backend.copilot.constants import AUTOPILOT_NAME
from backend.data.activity_event import ActivityEvent
from backend.data.execution import GraphExecutionMeta

from .briefing import live_run_items, to_outcome
from .helpers import UNKNOWN_AGENT, AgentRef, AgentScopeMap, to_home_expert
from .models import (
    HomeBriefingOutcome,
    HomeRecentWork,
    HomeRecentWorkGroup,
    HomeRecentWorkItem,
    HomeWorkActor,
)

_WINDOW = timedelta(days=7)
_MAX_GROUPS = 6
_MAX_RUNS_PER_GROUP = 3
_MAX_ITEMS_PER_GROUP = 4

_ITEM_CATEGORIES: dict[str, Literal["file", "integration", "schedule"]] = {
    "FILE": "file",
    "INTEGRATION": "integration",
    "SCHEDULE": "schedule",
}

ActorKey = tuple[Literal["expert", "workflow", "autopilot"], str]


class _Bucket:
    def __init__(self, actor: HomeWorkActor) -> None:
        self.actor = actor
        self.runs: list[HomeBriefingOutcome] = []
        self.items: list[HomeRecentWorkItem] = []
        self.latest_at: datetime | None = None

    def touch(self, at: datetime | None) -> None:
        if at is None:
            return
        at = as_utc(at)
        if self.latest_at is None or at > self.latest_at:
            self.latest_at = at


def compose_recent_work(
    *,
    now: datetime,
    executions: list[GraphExecutionMeta],
    events: list[ActivityEvent],
    expert_by_id: dict[str, Expert],
    agent_by_graph: AgentScopeMap,
    session_titles: dict[str, str | None],
    organization_id: str | None = None,
) -> HomeRecentWork:
    since = now - _WINDOW
    exec_by_id = {execution.id: execution for execution in executions}
    buckets: dict[ActorKey, _Bucket] = {}

    def bucket(key: ActorKey, actor: HomeWorkActor | None = None) -> _Bucket:
        found = buckets.get(key)
        if found is None:
            found = buckets[key] = _Bucket(
                actor or _actor(key, expert_by_id, agent_by_graph)
            )
        return found

    run_items = live_run_items(executions, since, now, expert_by_id, agent_by_graph)
    for item in run_items:
        target = bucket(_run_key(item))
        target.runs.append(to_outcome(item, expert_by_id))
        target.touch(item.occurred_at)

    displayable = [
        event
        for event in events
        if event.category in _ITEM_CATEGORIES
        and not _is_model_call(event)
        and as_utc(event.created_at) >= since
    ]
    for event in displayable:
        key = _event_key(event, exec_by_id, organization_id)
        actor = (
            _scheduled_workflow_actor(
                key[1], event.organization_id or organization_id, agent_by_graph
            )
            if key[0] == "workflow" and _is_schedule_key(event, organization_id)
            else None
        )
        target = bucket(key, actor)
        if actor is not None and target.actor.link != actor.link:
            # The workflow's runs made this group first. A schedule that can't
            # be pinned to the same installation leaves the group unlinked
            # rather than linked to the wrong one.
            target.actor = target.actor.model_copy(update={"link": None})
        target.items.append(_compose_item(event, session_titles))
        target.touch(event.created_at)

    groups = sorted(
        (_compose_group(found) for found in buckets.values()),
        key=lambda group: group.latest_at,
        reverse=True,
    )
    health = Counter(item_health(item) for item in run_items)
    return HomeRecentWork(
        window_started_at=since,
        completed_count=health["completed"],
        completed_with_errors_count=health["completed_with_errors"],
        failed_count=health["failed"],
        groups=groups[:_MAX_GROUPS],
        total_count=len(displayable),
    )


def _compose_group(found: _Bucket) -> HomeRecentWorkGroup:
    # Runs arrive needing-a-look first then newest-first; events arrive
    # newest-first. Both orders are worth keeping, so the caps slice rather
    # than re-sort.
    categories = [item.category for item in found.items]
    return HomeRecentWorkGroup(
        actor=found.actor,
        latest_at=found.latest_at or datetime.min.replace(tzinfo=timezone.utc),
        runs=found.runs[:_MAX_RUNS_PER_GROUP],
        items=found.items[:_MAX_ITEMS_PER_GROUP],
        run_count=len(found.runs),
        file_count=categories.count("file"),
        integration_count=categories.count("integration"),
        schedule_count=categories.count("schedule"),
    )


def _run_key(item: BriefingRunItem) -> ActorKey:
    if item.expert_id:
        return ("expert", item.expert_id)
    return ("workflow", item.graph_id)


def _event_key(
    event: ActivityEvent,
    exec_by_id: dict[str, GraphExecutionMeta],
    organization_id: str | None,
) -> ActorKey:
    if event.expert_id:
        return ("expert", event.expert_id)
    if event.graph_exec_id:
        # The executor stamps the run, not the expert, so an expert's
        # scheduled workflow lands with the expert only via its execution.
        execution = exec_by_id.get(event.graph_exec_id)
        if execution and execution.expert_id:
            return ("expert", execution.expert_id)
        # A run past the fetch limit still keys by its own execution, so two
        # unknown runs never collapse into one unnamed workflow.
        return ("workflow", execution.graph_id if execution else event.graph_exec_id)
    if graph_id := scheduled_graph_id(event, organization_id):
        return ("workflow", graph_id)
    return ("autopilot", "")


def scheduled_graph_id(event: ActivityEvent, organization_id: str | None) -> str | None:
    """The workflow a ``schedule.created`` row set up, or None for any other row.

    A workflow schedule records its graph as the object and no chat, so one
    made in the Library or over the API belongs to its workflow. A chat's own
    follow-up schedule records its session instead and stays Otto's.

    Only a row from the dashboard's organization is credited to its workflow:
    Home links a workflow to its installation there, which need not be the
    one another organization's schedule was made for. A row from elsewhere
    stays Otto's, as it was before schedules had workflows. Activity rows
    record no team, so a schedule from another team of the same organization
    is still credited here, but it links to an installation only when the
    organization has one for that graph (see ``_scheduled_workflow_actor``).
    """
    if (
        event.category != "SCHEDULE"
        or event.event_type != "schedule.created"
        or event.session_id
    ):
        return None
    if organization_id is not None and event.organization_id not in (
        None,
        organization_id,
    ):
        return None
    return event.object_id or None


def _is_schedule_key(event: ActivityEvent, organization_id: str | None) -> bool:
    """Whether ``_event_key`` credited this row to its workflow as a schedule."""
    return (
        not event.expert_id
        and not event.graph_exec_id
        and scheduled_graph_id(event, organization_id) is not None
    )


def _scheduled_workflow_actor(
    graph_id: str, organization_id: str | None, agent_by_graph: AgentScopeMap
) -> HomeWorkActor:
    """The workflow a schedule row is credited to, linked only when the
    installation it was made for is certain.

    Schedule rows record the organization but no team, so the graph-only
    entry (whichever team's installation was read last) can't stand for it.
    One visible installation in that organization is the one; more than one
    leaves the workflow credited without a link rather than a wrong one.
    """
    installations = {
        ref.library_agent_id: ref
        for key, ref in agent_by_graph.items()
        if isinstance(key, tuple)
        and key[0] == graph_id
        and (organization_id is None or key[1] == organization_id)
        and ref.library_agent_id
    }
    if len(installations) == 1:
        (agent,) = installations.values()
        return _workflow_actor(agent)
    actor = _workflow_actor(agent_by_graph.get(graph_id, UNKNOWN_AGENT))
    if len(installations) > 1:
        return actor.model_copy(update={"link": None})
    return actor


def _workflow_actor(agent: AgentRef) -> HomeWorkActor:
    return HomeWorkActor(
        kind="workflow",
        name=agent.name,
        image_url=agent.image_url,
        link=(
            f"/library/agents/{agent.library_agent_id}"
            if agent.library_agent_id
            else None
        ),
    )


def _actor(
    key: ActorKey, expert_by_id: dict[str, Expert], agent_by_graph: AgentScopeMap
) -> HomeWorkActor:
    kind, ref = key
    if kind == "expert":
        expert = expert_by_id.get(ref)
        if expert is None:
            # The expert was archived or removed after the fact; the work
            # and its attribution kind survive, only the profile is gone.
            return HomeWorkActor(kind="expert", name="Expert")
        return HomeWorkActor(
            kind="expert",
            name=expert.name,
            expert=to_home_expert(expert),
            link=f"/copilot?expertId={expert.id}",
        )
    if kind == "workflow":
        return _workflow_actor(agent_by_graph.get(ref, UNKNOWN_AGENT))
    return HomeWorkActor(kind="autopilot", name=AUTOPILOT_NAME, link="/copilot")


def _is_model_call(event: ActivityEvent) -> bool:
    """Rows written before LLM credential use stopped being recorded."""
    return event.category == "INTEGRATION" and event.provider in LLM_PROVIDER_NAMES


def _integration_title(event: ActivityEvent) -> str:
    """Rows written before the block's display name was recorded carry its
    class name; the block registry still knows what to call it."""
    block_class = get_blocks().get(event.object_id) if event.object_id else None
    if block_class is None or block_class.__name__ != event.title:
        return event.title
    return block_class().display_name


def _compose_item(
    event: ActivityEvent, session_titles: dict[str, str | None]
) -> HomeRecentWorkItem:
    mime_type = event.data.get("mime_type")
    session_id = event.session_id
    return HomeRecentWorkItem(
        id=event.id,
        category=_ITEM_CATEGORIES[event.category],
        event_type=event.event_type,
        title=(
            _integration_title(event)
            if event.category == "INTEGRATION"
            else event.title
        ),
        occurred_at=event.created_at,
        provider=event.provider,
        file_id=event.object_id if event.category == "FILE" else None,
        mime_type=mime_type if isinstance(mime_type, str) else None,
        session_title=session_titles.get(session_id) if session_id else None,
        # A chat missing from the titles was deleted; its link would open nothing.
        link=(
            f"/copilot?sessionId={session_id}" if session_id in session_titles else None
        ),
    )
