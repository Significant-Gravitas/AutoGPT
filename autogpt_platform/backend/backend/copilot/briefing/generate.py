import asyncio
import logging
import uuid
from collections import Counter
from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from typing import NamedTuple, TypedDict
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from backend.api.features.experts.models import Expert
from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.hidden_rows import MODEL_CONTENT_KEY
from backend.copilot.usage_activation import UsageActivationUnavailable
from backend.data.db_accessors import (
    execution_db,
    experts_db,
    library_db,
    review_db,
    user_db,
)
from backend.data.entitlement import is_user_paywalled
from backend.data.execution import ExecutionStatus, GraphExecutionMeta
from backend.data.user import is_user_refused
from backend.util.clients import get_database_manager_async_client
from backend.util.funnel_analytics import emit_funnel_event
from backend.util.posthog_events import PostHogEvent
from backend.util.tenancy_urls import copilot_path
from backend.util.timezone_utils import get_user_timezone_or_utc

from .models import BriefingContent, BriefingDecisionItem, BriefingRunItem
from .narrative import compose_narrative
from .outcome import (
    DEFAULT_AGENT_NAME,
    attention_order,
    compose_run_outcome,
    execution_health,
    run_link,
)
from .render import render_briefing_markdown

logger = logging.getLogger(__name__)

_BRIEFED_STATUSES = [ExecutionStatus.COMPLETED, ExecutionStatus.FAILED]
# Derived so the query filter and the in-Python filter can't drift apart.
_TERMINAL_STATUSES = {str(s) for s in _BRIEFED_STATUSES}
_MAX_RUN_ITEMS = 10
_MAX_DECISION_ITEMS = 10
# Headroom over _MAX_RUN_ITEMS: the fetched window is filtered again in
# Python (expert-owned runs only), so fetching exactly 10 could yield zero
# briefable runs for a user who also runs plain agents.
_EXECUTION_FETCH_LIMIT = 50
# Ceiling on both the decisions considered and the reported decision_total.
_PENDING_REVIEW_PAGE_SIZE = 100
_LIBRARY_LINK = "/library"


class BriefingResult(TypedDict, total=False):
    """Outcome of one :func:`generate_and_deliver_briefing` call.

    ``status`` is always present; the rest depend on it — ``reason`` on a
    skip, ``briefing_id``/``session_id`` on a delivery.
    """

    status: str
    reason: str
    briefing_id: str
    session_id: str | None


class AgentInfo(NamedTuple):
    name: str
    library_agent_id: str | None
    # `name` is the graph's own title (the Library entry keeps none), shown to
    # the user but never sent to the narrative's model provider.
    name_is_graph_title: bool = False


def compose_briefing(
    *,
    experts: list[Expert],
    executions: list[GraphExecutionMeta],
    reviews: list[PendingHumanReviewModel],
    agent_info_by_graph_id: dict[str, AgentInfo],
    generated_at: datetime,
    tz_name: str,
) -> BriefingContent | None:
    experts_by_id = {e.id: e for e in experts}
    zero_expert_fallback = not experts

    # ExecutionStatus (backend.data.execution.ExecutionStatus) is a
    # prisma StrEnum, so str(e.status) already yields the plain value
    # (e.g. "COMPLETED") regardless of whether e.status is a real enum
    # member or a bare string (as in tests).
    terminal = [e for e in executions if str(e.status) in _TERMINAL_STATUSES]
    if not zero_expert_fallback:
        terminal = [e for e in terminal if e.expert_id]
    # Failures first, then runs whose steps failed, the order home lists them
    # in, so the cap keeps the runs that need a look. Stable, so the fetched
    # order survives within each.
    terminal.sort(key=lambda e: attention_order(execution_health(e)))

    run_items = [
        _run_item(execution, agent_info_by_graph_id, experts_by_id)
        for execution in terminal[:_MAX_RUN_ITEMS]
    ]
    # Counted before the cap: home reports "N completed / N failed" off the
    # stored row, and len(run_items) would under-report a busy night.
    health = Counter(execution_health(e) for e in terminal)
    failed_total = health["failed"]

    expert_id_by_exec = {e.id: e.expert_id for e in executions}
    decision_items = []
    # Capped like run_items: an uncapped list turns a user with 100 waiting
    # reviews into a 100-line assistant message that also rides along in
    # every later LLM turn of that session. The renderer points the overflow
    # at the needs-attention list.
    for review in reviews[:_MAX_DECISION_ITEMS]:
        if review.session_id:
            link = copilot_path(
                review.session_id, review.organization_id, review.team_id
            )
        else:
            info = agent_info_by_graph_id.get(review.graph_id or "")
            link = (
                run_link(
                    info.library_agent_id if info else None,
                    review.graph_exec_id or "",
                    review.organization_id,
                    review.team_id,
                )
                or _LIBRARY_LINK
            )
        # _enrich_pending_reviews already resolved expert attribution on the
        # review model (including copilot-session reviews and executions older
        # than the 24h window); the local lookup only backfills gaps.
        fallback = experts_by_id.get(
            review.expert_id or expert_id_by_exec.get(review.graph_exec_id or "") or ""
        )
        decision_items.append(
            BriefingDecisionItem(
                node_exec_id=review.node_exec_id,
                graph_exec_id=review.graph_exec_id,
                title=review.instructions or "Review needed",
                expert_id=review.expert_id or (fallback.id if fallback else None),
                expert_name=review.expert_name or (fallback.name if fallback else None),
                expert_avatar_url=review.expert_avatar_url
                or (fallback.avatar_url if fallback else None),
                link=link,
            )
        )

    if not run_items and not decision_items:
        return None
    return BriefingContent(
        generated_at=generated_at,
        timezone=tz_name,
        zero_expert_fallback=zero_expert_fallback,
        run_items=run_items,
        decision_items=decision_items,
        decision_total=len(reviews),
        completed_total=len(terminal) - failed_total,
        failed_total=failed_total,
        completed_with_errors_total=health["completed_with_errors"],
    )


def _run_item(
    execution: GraphExecutionMeta,
    agent_info_by_graph_id: dict[str, AgentInfo],
    experts_by_id: dict[str, Expert],
) -> BriefingRunItem:
    info = agent_info_by_graph_id.get(execution.graph_id)
    item = compose_run_outcome(
        execution,
        agent_name=info.name if info else DEFAULT_AGENT_NAME,
        library_agent_id=info.library_agent_id if info else None,
        expert=experts_by_id.get(execution.expert_id or ""),
    )
    if info is not None and info.name_is_graph_title:
        return item.model_copy(update={"name_is_graph_title": True})
    return item


# Fixed namespace so the same (user, local calendar date) always derives the
# same message id — retries and double-fires of the scheduler job dedupe via
# append_plain_session_message's message_id uniqueness check.
_BRIEFING_NAMESPACE = uuid.UUID("7f1c2d3e-9a4b-4c5d-8e6f-0a1b2c3d4e5f")


def _merge_agent_info(agent_info: dict[str, AgentInfo], experts: list[Expert]) -> None:
    for expert in experts:
        for wf in expert.workflows:
            if not wf.graph_id:
                continue
            existing = agent_info.get(wf.graph_id)
            # Whichever name wins brings its provenance: a workflow's own name
            # can itself be a graph title, filled in for a builder entry.
            if wf.name:
                name, name_is_graph_title = wf.name, wf.name_is_graph_title
            elif existing is not None:
                name, name_is_graph_title = existing.name, existing.name_is_graph_title
            else:
                name, name_is_graph_title = DEFAULT_AGENT_NAME, False
            agent_info[wf.graph_id] = AgentInfo(
                name,
                wf.library_agent_id
                or (existing.library_agent_id if existing else None),
                name_is_graph_title,
            )


def _names_for_the_model(agent_info: dict[str, AgentInfo]) -> dict[str, AgentInfo]:
    """*agent_info* with each graph title swapped for the placeholder.

    A workflow saved in the builder has no Library name, so the user sees its
    graph title. That title can carry private project or customer wording, so
    the narrative's facts name it the way they did before titles were shown.
    """
    return {
        graph_id: (
            info._replace(name=DEFAULT_AGENT_NAME, name_is_graph_title=False)
            if info.name_is_graph_title
            else info
        )
        for graph_id, info in agent_info.items()
    }


def _model_readable_markdown(content: BriefingContent) -> str:
    """The briefing as the chat's model reads it back, graph titles left out.

    The posted message names each run as the user knows it; a reply in that
    chat sends its history to the model provider, so the copy kept for the
    model names a graph-titled run the way the narrative's facts do.
    """
    return render_briefing_markdown(
        content.model_copy(
            update={
                "run_items": [
                    (
                        item.model_copy(
                            update={
                                "agent_name": DEFAULT_AGENT_NAME,
                                "name_is_graph_title": False,
                            }
                        )
                        if item.name_is_graph_title
                        else item
                    )
                    for item in content.run_items
                ]
            }
        )
    )


def _stored_briefing_content(content: dict) -> BriefingContent | None:
    """Re-validate a stored briefing for redelivery.

    ``None`` means the stored shape is unreadable (written by a different
    composer version) — the caller recomposes instead of failing the run.
    """
    try:
        return BriefingContent.model_validate(content)
    except ValidationError:
        logger.warning(
            "Stored briefing content failed validation; recomposing instead",
            exc_info=True,
        )
        return None


async def _compose_fresh_briefing(
    user_id: str, now_local: datetime, tz_name: str
) -> BriefingContent | None:
    window_start = (now_local - timedelta(hours=24)).astimezone(dt_timezone.utc)
    # The three reads are independent; run them concurrently so the briefing
    # costs one round-trip's latency rather than three. The library lookup
    # can't join them — it needs the graph ids the executions resolve to.
    experts, executions, reviews = await asyncio.gather(
        experts_db().list_experts(user_id, personal_only=True),
        # Filter and bound in the query: a user running minute-crons can
        # accumulate thousands of executions a day, and every one of them
        # would otherwise be serialized over the DatabaseManager RPC just to
        # render at most _MAX_RUN_ITEMS bullets.
        execution_db().get_graph_executions(
            user_id=user_id,
            created_time_gte=window_start,
            statuses=_BRIEFED_STATUSES,
            limit=_EXECUTION_FETCH_LIMIT,
            personal_only=True,
        ),
        # One page, deliberately wider than _MAX_DECISION_ITEMS: the extra
        # rows aren't rendered, they're what makes decision_total (and the
        # "…and N more" line) a real number rather than the render cap.
        # A user past _PENDING_REVIEW_PAGE_SIZE waiting decisions therefore
        # sees the total reported at that ceiling.
        review_db().get_pending_reviews_for_user(
            user_id,
            1,
            _PENDING_REVIEW_PAGE_SIZE,
            personal_only=True,
        ),
    )
    # Resolve only the graphs actually referenced, rather than paging the
    # library: paging it would drop the very agent being briefed for a user
    # with >100 agents, leaving an unlinkable "Agent" row.
    graph_ids = list(
        {e.graph_id for e in executions} | {r.graph_id for r in reviews if r.graph_id}
    )
    refs = await library_db().get_library_agent_refs_by_graph_ids(
        user_id, graph_ids, personal_only=True
    )
    agent_info: dict[str, AgentInfo] = {
        ref.graph_id: AgentInfo(
            ref.name or DEFAULT_AGENT_NAME,
            ref.id,
            bool(ref.name) and ref.name_is_graph_title,
        )
        for ref in refs
    }
    _merge_agent_info(agent_info, experts)

    def compose(info: dict[str, AgentInfo]) -> BriefingContent | None:
        return compose_briefing(
            experts=experts,
            executions=executions,
            reviews=reviews,
            agent_info_by_graph_id=info,
            generated_at=now_local,
            tz_name=tz_name,
        )

    content = compose(agent_info)
    if content is None:
        return None
    # The user's briefing names each run by its title; the model's facts are
    # composed the same way but with graph titles left out.
    model_info = _names_for_the_model(agent_info)
    model_content = content
    if model_info != agent_info:
        model_content = compose(model_info) or content
    # Written here, once, rather than at render time: the thread post and the
    # home card must show the same paragraph, and home must not pay for an LLM
    # call on every poll. `None` on failure — the briefing ships either way.
    try:
        narrative = await compose_narrative(user_id, model_content)
    except UsageActivationUnavailable:
        logger.warning(
            "Briefing narrative usage attribution unavailable for %s", user_id[:8]
        )
        narrative = None
    return content.model_copy(update={"narrative": narrative})


async def generate_and_deliver_briefing(user_id: str) -> BriefingResult:
    if await is_user_refused(user_id):
        return {"status": "skipped", "reason": "banned_or_closed"}
    if await is_user_paywalled(user_id, None):
        return {"status": "skipped", "reason": "paywalled"}

    user = await user_db().get_user_by_id(user_id)
    tz_name = get_user_timezone_or_utc(user.timezone)
    now_local = datetime.now(ZoneInfo(tz_name))
    briefing_date = now_local.date()

    client = get_database_manager_async_client()
    record = await client.get_briefing_for_date(user_id, briefing_date)
    if record and record.delivered_at:
        return {"status": "skipped", "reason": "already_delivered"}

    # An undelivered record means a prior run stored the briefing but the
    # session post failed — redeliver the stored content so the record and
    # the posted message can't diverge.
    stored = _stored_briefing_content(record.content) if record else None
    if record is not None and stored is not None:
        content = stored
    else:
        content = await _compose_fresh_briefing(user_id, now_local, tz_name)
        if content is None:
            if record is not None:
                # An unreadable row whose recompose now yields nothing would
                # otherwise be re-gathered and re-composed on every future
                # run. Stamp it so this user's cron stops reprocessing it.
                await client.mark_briefing_delivered(user_id, record.id)
            emit_funnel_event(
                user_id,
                PostHogEvent.BRIEFING_GENERATED,
                {"run_count": 0, "decision_count": 0, "has_content": False},
                (
                    f"briefing_generated:{record.id}"
                    if record is not None
                    else f"briefing_generated:empty:{briefing_date.isoformat()}"
                ),
            )
            return {"status": "skipped", "reason": "nothing_to_say"}
        if record is None:
            record = await client.create_briefing(
                user_id, briefing_date, content.model_dump(mode="json")
            )
        else:
            # Recompose path: write the fresh content back, or the home card
            # (which re-validates) would keep skipping this row and show an
            # older briefing than the one posted into the thread.
            await client.update_briefing_content(
                user_id, record.id, content.model_dump(mode="json")
            )
        emit_funnel_event(
            user_id,
            PostHogEvent.BRIEFING_GENERATED,
            {
                "run_count": content.completed_total + content.failed_total,
                "decision_count": content.decision_total,
                "has_content": True,
            },
            f"briefing_generated:{record.id}",
        )

    message_id = str(
        uuid.uuid5(
            _BRIEFING_NAMESPACE,
            f"morning-briefing:{user_id}:{briefing_date.isoformat()}",
        )
    )
    markdown = render_briefing_markdown(content)
    metadata: dict[str, str] = {"kind": "morning_briefing", "briefing_id": record.id}
    model_markdown = _model_readable_markdown(content)
    if model_markdown != markdown:
        metadata[MODEL_CONTENT_KEY] = model_markdown
    session_id = await client.append_plain_session_message(
        user_id=user_id,
        content=markdown,
        message_id=message_id,
        metadata=metadata,
        title=f"Morning briefing — {briefing_date.isoformat()}",
    )
    await client.mark_briefing_delivered(user_id, record.id)
    emit_funnel_event(
        user_id,
        PostHogEvent.BRIEFING_DELIVERED,
        {"briefing_id": record.id},
        f"briefing_delivered:{record.id}",
    )
    return {
        "status": "delivered",
        "briefing_id": record.id,
        "session_id": session_id,
    }
