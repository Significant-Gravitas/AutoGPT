"""A task as the chat card and Home show it, from the saved record plus what
is true right now: whether its chat runs a turn, whether its approvals still
wait. Pure: every input is read beforehand, in bulk."""

from datetime import datetime

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.data.expert_task_models import (
    OPEN_STATUSES,
    ExpertTask,
    ExpertTaskEvent,
    ExpertTaskLink,
)
from backend.data.expert_task_reads import TaskChat

from .models import ApprovalLinkView, TaskDetail, TaskEventView, TaskExpert, TaskView

_BUSY = frozenset({"running", "queued"})


class ViewInputs(BaseModel):
    """Everything views need besides the tasks, read in bulk beforehand."""

    links: dict[str, list[ExpertTaskLink]] = Field(default_factory=dict)
    """By task id."""
    chats: dict[str, TaskChat] = Field(default_factory=dict)
    """The user's chats, by session id."""
    reviews: dict[str, PendingHumanReviewModel] = Field(default_factory=dict)
    """Approval cards still waiting, by review id."""
    experts: dict[str, TaskExpert] = Field(default_factory=dict)
    """Every Expert the user has had, by id."""
    next_runs: dict[str, datetime] = Field(default_factory=dict)
    """A scheduled task's next run, by task id."""


def task_view(task: ExpertTask, inputs: ViewInputs) -> TaskView:
    links = inputs.links.get(task.id, [])
    return TaskView(
        id=task.id,
        title=task.title,
        status=task.status,
        live_status=live_status(task, inputs.chats.get(task.session_id)),
        origin=task.origin,
        expert=expert_of(task.expert_id, inputs.experts),
        session_id=task.session_id,
        from_session_id=task.from_session_id,
        start_message_id=task.start_message_id,
        start_sequence=task.start_sequence,
        steps=task.steps,
        steps_done=sum(step.state == "done" for step in task.steps),
        steps_total=len(task.steps),
        standing=task.standing,
        waiting_on=task.waiting_on,
        result=task.result,
        next_step=task.next_step,
        approvals=[
            _approval_view(link, inputs.reviews)
            for link in links
            if link.kind == "approval"
        ],
        skipped=is_skipped(task),
        seen=task.seen_at is not None,
        next_run_at=inputs.next_runs.get(task.id),
        created_at=task.created_at,
        updated_at=task.updated_at,
        finished_at=task.finished_at,
    )


def task_detail(
    task: ExpertTask, inputs: ViewInputs, events: list[ExpertTaskEvent]
) -> TaskDetail:
    return TaskDetail(
        **task_view(task, inputs).model_dump(),
        events=[
            TaskEventView(
                id=event.id,
                kind=event.kind,
                level=event.level,
                data=event.data,
                created_at=event.created_at,
            )
            for event in events
        ],
    )


def live_status(task: ExpertTask, chat: TaskChat | None) -> ExpertTaskStatus:
    """The stored status, except: an open task in an archived chat reads as
    cancelled, and one whose chat runs a turn reads as working."""
    if task.status not in OPEN_STATUSES:
        return task.status
    if chat is not None and chat.archived:
        return ExpertTaskStatus.CANCELLED
    if chat is not None and chat.chat_status in _BUSY:
        return ExpertTaskStatus.WORKING
    return task.status


def is_skipped(task: ExpertTask) -> bool:
    """Skipped on Home and nothing happened in its chat since: a turn after
    the skip brings the card back to its place."""
    if task.skipped_at is None or task.status not in OPEN_STATUSES:
        return False
    return task.last_turn_at is None or task.skipped_at >= task.last_turn_at


def expert_of(
    expert_id: str | None, experts: dict[str, TaskExpert]
) -> TaskExpert | None:
    """Who does the task; None is Otto. An Expert whose details did not load
    keeps their id with no name: never Otto."""
    if expert_id is None:
        return None
    return experts.get(expert_id) or TaskExpert(id=expert_id, name="", role="")


def waiting_review(
    link: ExpertTaskLink, reviews: dict[str, PendingHumanReviewModel]
) -> PendingHumanReviewModel | None:
    """The waiting card this approval link is for. Review ids repeat across
    parks, so a card parked by another call is not this link's."""
    review = reviews.get(link.ref_id)
    if review is None or link.state not in (None, "waiting"):
        return None
    payload = review.payload if isinstance(review.payload, dict) else {}
    call_id = payload.get("tool_call_id")
    if link.tool_call_id and call_id and call_id != link.tool_call_id:
        return None
    return review


def link_text(link: ExpertTaskLink, key: str) -> str:
    value = link.data.get(key)
    return value if isinstance(value, str) else ""


def _approval_view(
    link: ExpertTaskLink, reviews: dict[str, PendingHumanReviewModel]
) -> ApprovalLinkView:
    return ApprovalLinkView(
        review_id=link.ref_id,
        tool_call_id=link.tool_call_id,
        tool=link_text(link, "tool"),
        headline=link_text(link, "headline"),
        state=link.state,
        waiting=waiting_review(link, reviews) is not None,
    )
