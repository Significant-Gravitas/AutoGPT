import json
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

from pydantic import ValidationError

from backend.api.features.experts.models import Expert
from backend.api.features.experts.spend_approval import is_spend_review
from backend.api.features.experts.team_expert_attention import TeamExpertNeed
from backend.api.features.experts.team_routine_approvals import (
    cant_run,
    cant_run_for,
)
from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.briefing.outcome import as_utc, run_link
from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.gate.review import GATE_NODE_PREFIX, GateReviewPayload
from backend.copilot.model import ChatSessionInfo, PendingQuestion
from backend.copilot.scheduled_chats.service import PausedScheduledChat
from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo
from backend.util.tenancy_urls import copilot_path

from .helpers import setup_count, to_home_expert
from .models import (
    HomeAction,
    HomeAttentionItem,
    HomeExpert,
    HomeHeadline,
    HomeTeamExpertAction,
)

# Longest payload preview we return before clipping it with an ellipsis.
_PREVIEW_MAX = 140


def compose_attention_items(
    *,
    now: datetime,
    experts: list[Expert],
    reviews: list[PendingHumanReviewModel],
    schedules: list[GraphExecutionJobInfo | CopilotTurnJobInfo],
    credits_balance: int | None,
    questions: list[ChatSessionInfo] | None = None,
    paused_chats: list[PausedScheduledChat] | None = None,
    team_expert_needs: list[TeamExpertNeed] | None = None,
    team_experts_asking: list[Expert] | None = None,
) -> list[HomeAttentionItem]:
    asker_by_id = {
        expert.id: expert for expert in [*experts, *(team_experts_asking or [])]
    }
    items = [_review_attention(review, now) for review in reviews]
    items.extend(
        _expert_attention(expert) for expert in experts if _needs_attention(expert)
    )
    items.extend(_paused_chat_attention(chat) for chat in paused_chats or [])
    items.extend(_team_expert_attention(need) for need in team_expert_needs or [])
    items.extend(
        _question_attention(session, question, asker_by_id)
        for session, question in _open_questions(questions or [])
        if _is_answerable(session, asker_by_id)
    )
    # Chat follow-ups bill the plan's allowance, not credits; only workflow
    # schedules stop on an empty balance.
    workflow_schedules = sum(schedule.kind == "graph" for schedule in schedules)
    if credits_balance is not None and credits_balance <= 0 and workflow_schedules:
        items.append(_credits_attention(workflow_schedules))
    return sorted(items, key=_attention_sort_key)


def _review_attention(
    review: PendingHumanReviewModel, now: datetime
) -> HomeAttentionItem:
    if gate := _gate_payload(review):
        return _gate_attention(review, gate, now)
    title = (
        review.action
        or review.instructions
        or review.agent_name
        or "Review a workflow step"
    )
    created_at = as_utc(review.created_at)
    if is_spend_review(review.node_exec_id):
        description = "Spending threshold reached; this work is on hold."
        why_it_matters = "It runs once you approve; declining cancels it."
    else:
        description = f"{_waiting_on(review)} is waiting for your approval."
        why_it_matters = "The task cannot continue until you approve or decline it."
    return HomeAttentionItem(
        id=f"approval-{review.node_exec_id}",
        kind="approval",
        priority=("high" if now - created_at > timedelta(hours=24) else "normal"),
        title=title,
        description=description,
        why_it_matters=why_it_matters,
        expert=_review_expert(review),
        agent_name=review.agent_name,
        created_at=created_at,
        preview=_payload_preview(review.payload),
        review=review,
        primary_action=HomeAction(label="Review", href=_review_link(review)),
    )


def _gate_attention(
    review: PendingHumanReviewModel, gate: GateReviewPayload, now: datetime
) -> HomeAttentionItem:
    """A held AutoPilot call: the card's own headline and reason, and its inputs
    as the preview, because Home answers it without opening the chat."""
    created_at = as_utc(review.created_at)
    return HomeAttentionItem(
        id=f"approval-{review.node_exec_id}",
        kind="approval",
        priority=("high" if now - created_at > timedelta(hours=24) else "normal"),
        title=gate.headline.text,
        headline=HomeHeadline(ask=gate.headline.ask, object=gate.headline.object),
        description=_gate_reason(gate, review),
        why_it_matters="Nothing runs until you approve it.",
        expert=_review_expert(review),
        created_at=created_at,
        preview=_clip(
            " · ".join(
                f"{field.label}: {_named_value(gate, field.key) or _preview_value(gate.arguments[field.key])}"
                for field in gate.fields
                if field.key != gate.headline.object_key
                and gate.arguments.get(field.key) not in (None, "", [], {})
            )
        )
        or None,
        review=_without_held_bytes(review),
        primary_action=HomeAction(label="Open chat", href=_review_link(review)),
    )


def _without_held_bytes(review: PendingHumanReviewModel) -> PendingHumanReviewModel:
    # A held read's `content` is up to 70k chars the card never shows (it renders
    # `passage`), shipped per row on every Home poll.
    if not isinstance(review.payload, dict) or "content" not in review.payload:
        return review
    payload = {k: v for k, v in review.payload.items() if k != "content"}
    return review.model_copy(update={"payload": payload})


def _gate_payload(review: PendingHumanReviewModel) -> GateReviewPayload | None:
    if not review.node_exec_id.startswith(GATE_NODE_PREFIX):
        return None
    try:
        return GateReviewPayload.model_validate(review.payload)
    except ValidationError:
        # A row written before the payload carried a headline.
        return None


def _gate_reason(gate: GateReviewPayload, review: PendingHumanReviewModel) -> str:
    if gate.plain_words:
        return f"Automatic summary: {gate.plain_words.title}"
    if gate.reason_kind == "supervisor" and gate.reason:
        return f"Not sure this is safe: {gate.reason}"
    if gate.reason_kind in ("subject", "rule", "content") and gate.reason:
        return gate.reason
    return f"{review.expert_name or AUTOPILOT_NAME} is waiting for your approval."


def _named_value(gate: GateReviewPayload, key: str) -> str | None:
    """An id argument as the names it resolved to, as the card shows it."""
    refs = [ref for ref in gate.references if ref.key == key]
    if not any(ref.name for ref in refs):
        return None
    more = gate.reference_totals.get(key, len(refs)) - len(refs)
    text = ", ".join(ref.name or ref.id for ref in refs)
    return f"{text} +{more} more" if more > 0 else text


def _preview_value(value: object) -> str:
    """As the card shows it: a list of names joined, never a Python repr."""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(
        isinstance(v, (str, int, float)) and not isinstance(v, bool) for v in value
    ):
        return ", ".join(str(v) for v in value)
    if isinstance(value, bool):
        return "Yes" if value else "No"
    return json.dumps(value, default=str, ensure_ascii=False)


def _waiting_on(review: PendingHumanReviewModel) -> str:
    if review.session_id:
        return review.expert_name or AUTOPILOT_NAME
    if review.agent_name:
        return f"Workflow “{review.agent_name}”"
    return "A workflow"


def _expert_attention(expert: Expert) -> HomeAttentionItem:
    summary = to_home_expert(expert)
    if expert.schedules_paused_at:
        budget = expert.weekly_budget
        description = (
            f"Weekly budget reached: {expert.weekly_spend} of {budget} credits."
            if budget is not None and expert.weekly_spend >= budget
            else "Scheduled work is paused."
        )
        return HomeAttentionItem(
            id=f"paused-{expert.id}",
            kind="paused",
            priority="high",
            title=f"Review {expert.name}'s paused work",
            description=description,
            why_it_matters="Upcoming tasks will not run while this expert is paused.",
            expert=summary,
            created_at=as_utc(expert.schedules_paused_at),
            primary_action=HomeAction(
                label="Review budget", href=f"/team/{quote(expert.id)}"
            ),
        )
    count = setup_count(expert)
    return HomeAttentionItem(
        id=f"setup-{expert.id}",
        kind="setup",
        priority="normal",
        title=f"Finish setting up {expert.name}",
        description=(
            "1 scheduled workflow needs setup."
            if count == 1
            else f"{count} scheduled workflows need setup."
        ),
        why_it_matters="Those workflows cannot run until their connections are ready.",
        expert=summary,
        # The Team page carries the setup card that names and fixes the gap.
        primary_action=HomeAction(label="Finish setup", href="/team"),
    )


def _paused_chat_attention(chat: PausedScheduledChat) -> HomeAttentionItem:
    """A scheduled chat paused after failing the same way three runs in a
    row (SECRT-2879). The fix is on the card in its chat, so that is where
    the item goes."""
    href = (
        f"/copilot?sessionId={quote(chat.session_id)}"
        if chat.session_id
        else "/library/followups"
    )
    return HomeAttentionItem(
        id=f"paused-chat-{chat.schedule_key}",
        kind="paused",
        priority="high",
        title=f"Scheduled chat “{chat.title}”",
        description=chat.summary,
        why_it_matters="It won't run again until it is fixed and resumed.",
        created_at=as_utc(chat.paused_at),
        primary_action=HomeAction(label="Fix it", href=href),
    )


def _team_expert_attention(need: TeamExpertNeed) -> HomeAttentionItem:
    """What a team's expert needs from anyone who manages the team's experts."""
    name = need.expert.name
    if need.action == "take_over" and need.why == "approvals_off":
        id = f"team-routine-{need.routine_id}"
        title = f"“{need.routine_title}” isn't running"
        description = cant_run_for(name, need.responsible_name)
        with_a_time = " with a new time" if need.needs_a_new_time else ""
        # Promised only when it is known.
        why = (
            f"Take it over{with_a_time}, and it runs for you."
            if need.would_run
            else f"It doesn't run until someone takes it over{with_a_time}."
        )
    elif need.action == "take_over":
        id = f"team-routine-{need.routine_id}"
        title = f"“{need.routine_title}” needs someone responsible"
        gone = (
            "has no account any more"
            if need.why == "nobody_responsible"
            else "no longer manages the team's experts"
        )
        description = f"{name} has stopped doing it: whoever was responsible {gone}."
        why = (
            "Its time has passed. It runs once someone takes it over with a new time."
            if need.needs_a_new_time
            else "It doesn't run until someone takes it over."
        )
    elif need.action == "approve_more":
        id = f"team-spending-{need.expert.id}"
        title = f"{name} needs approval to spend more"
        description = (
            f"It has used {need.spent} credits, and works on past {need.limit} "
            "only with approval."
        )
        why = "Its paid work is refused for the whole team until someone approves."
    else:
        id = f"team-paused-{need.expert.id}"
        title = f"{name} is paused"
        outside = ", from outside the team" if need.from_outside else ""
        description = (
            f"Weekly budget reached: {need.spent} of {need.limit} credits."
            if need.paused_by is None
            else f"{need.paused_by} paused it{outside}."
        )
        why = "Its routines, workflows and paid tools don't run for anyone in the team."
    return HomeAttentionItem(
        id=id,
        kind="approval" if need.action == "approve_more" else "paused",
        # One paused by hand is how somebody wanted it.
        priority="normal" if need.paused_by else "high",
        title=title,
        description=description,
        why_it_matters=why,
        expert=to_home_expert(need.expert),
        created_at=as_utc(need.since) if need.since else None,
        team_expert=HomeTeamExpertAction(
            action=need.action,
            organization_id=need.organization_id,
            team_id=need.team_id,
            expert_id=need.expert.id,
            routine_id=need.routine_id,
            needs_a_new_time=need.needs_a_new_time,
            refused=need.refused,
            refusal=cant_run(name) if need.refused else None,
            paused_by_a_person=need.paused_by is not None,
        ),
        primary_action=HomeAction(label="Open team", href="/team"),
    )


def _open_questions(
    sessions: list[ChatSessionInfo],
) -> list[tuple[ChatSessionInfo, PendingQuestion]]:
    """The questions still waiting on the user, one row per session.

    Answering clears ``pending_question``, so a session without one has
    nothing left to show. A session that asked twice keeps only its latest
    question, and collapses to a single row here even if the caller hands us
    the same session more than once — the item id is keyed on the session, so
    two rows would be two cards with the same id.
    """
    latest: dict[str, tuple[ChatSessionInfo, PendingQuestion]] = {}
    for session in sessions:
        question = session.metadata.pending_question
        if question is None:
            continue
        seen = latest.get(session.session_id)
        if seen is None or seen[1].asked_at <= question.asked_at:
            latest[session.session_id] = (session, question)
    return list(latest.values())


def _question_attention(
    session: ChatSessionInfo,
    question: PendingQuestion,
    asker_by_id: dict[str, Expert],
) -> HomeAttentionItem:
    """A chat that ended waiting on the user. Replying there is the only fix,
    so the item links straight back into the thread and has no own action."""
    asker = asker_by_id.get(session.expert_id) if session.expert_id else None
    return HomeAttentionItem(
        id=f"question-{session.session_id}",
        kind="question",
        priority="normal",
        title=f"{asker.name if asker else AUTOPILOT_NAME} has a question",
        description=_clip(question.text),
        why_it_matters="The work is paused until you answer in the chat.",
        expert=to_home_expert(asker) if asker else None,
        created_at=as_utc(question.asked_at),
        primary_action=HomeAction(
            label="Answer",
            href=copilot_path(
                session.session_id,
                session.organization_id,
                session.team_id,
            ),
        ),
    )


def _is_answerable(session: ChatSessionInfo, asker_by_id: dict[str, Expert]) -> bool:
    """Whether replying in the thread can still clear the question.

    ``asker_by_id`` holds only active experts, and a team's only while the person
    may chat with it, so a missing entry means the asking teammate was archived or
    is out of their reach. That thread now fails its expert-identity
    build before the reply reaches ``clear_pending_question``, so the card
    would survive every answer the user gives it and nothing else on Home can
    dismiss it. Dropping it is the only way it ever goes away.
    """
    return session.expert_id is None or session.expert_id in asker_by_id


def _credits_attention(schedule_count: int) -> HomeAttentionItem:
    return HomeAttentionItem(
        id="credits",
        kind="credits",
        priority="high",
        title="Add credits for scheduled work",
        description=(
            f"{schedule_count} upcoming task{'s' if schedule_count != 1 else ''} may not run."
        ),
        why_it_matters="Experts and workflows need a positive balance before paid blocks can start.",
        primary_action=HomeAction(label="Add credits", href="/profile/credits"),
    )


def _review_expert(review: PendingHumanReviewModel) -> HomeExpert | None:
    if not review.expert_id or not review.expert_name:
        return None
    return HomeExpert(
        id=review.expert_id,
        name=review.expert_name,
        role="Expert",
        avatar_url=review.expert_avatar_url,
    )


def _needs_attention(expert: Expert) -> bool:
    return bool(expert.schedules_paused_at or setup_count(expert) > 0)


def _payload_preview(payload: object) -> str | None:
    if payload is None:
        return None
    rendered = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    return _clip(rendered)


def _clip(text: str) -> str:
    compact = " ".join(text.split())
    if len(compact) <= _PREVIEW_MAX:
        return compact
    return f"{compact[: _PREVIEW_MAX - 3]}…"


def _attention_sort_key(item: HomeAttentionItem) -> tuple[int, datetime]:
    priority = 0 if item.priority == "high" else 1
    created = item.created_at or datetime.max.replace(tzinfo=timezone.utc)
    return priority, created


def _review_link(review: PendingHumanReviewModel) -> str:
    if review.session_id:
        return copilot_path(
            review.session_id,
            review.organization_id,
            review.team_id,
        )
    if review.library_agent_id and review.graph_exec_id:
        return (
            run_link(
                review.library_agent_id,
                review.graph_exec_id,
                review.organization_id,
                review.team_id,
            )
            or "/library"
        )
    return "/library"
