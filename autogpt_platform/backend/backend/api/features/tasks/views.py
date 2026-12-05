"""A task as the chat card and Home show it, from the saved record plus what
is true right now: whether its chat runs a turn, whether its approvals still
wait. A record with no words yet (a row from before the keeper wrote them,
or one the small model did not word) reads with the plain ones the keeper
writes (``copilot/tasks/words.py``). Pure: every input is read beforehand,
in bulk."""

from collections.abc import Sequence
from datetime import datetime

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.tasks.words import fallback_result, fallback_standing
from backend.data.expert_task_links import WaitingCard, card_links
from backend.data.expert_task_models import (
    OPEN_STATUSES,
    ExpertTask,
    ExpertTaskEvent,
    ExpertTaskLink,
    ExpertTaskResult,
)
from backend.data.expert_task_reads import TaskChat

from .models import ApprovalLinkView, TaskDetail, TaskEventView, TaskExpert, TaskView

_BUSY = frozenset({"running", "queued"})


class TaskCadence(BaseModel):
    """How often a scheduled task runs: its jobs' crons, in their zone."""

    crons: list[str]
    timezone: str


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
    cadences: dict[str, TaskCadence] = Field(default_factory=dict)
    """How often a scheduled task runs, by task id."""


def task_view(task: ExpertTask, inputs: ViewInputs) -> TaskView:
    links = inputs.links.get(task.id, [])
    waiting = {link.id for link in waiting_links(links, inputs.reviews)}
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
        standing=shown_standing(task),
        waiting_on=task.waiting_on,
        result=shown_result(task),
        next_step=task.next_step,
        approvals=[
            _approval_view(link, waiting) for link in links if link.kind == "approval"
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


def shown_standing(task: ExpertTask) -> str | None:
    """The stored standing line; an open task with none shows the plain one
    the keeper writes for it (the step in progress, or what it waits on). A
    closed task has none."""
    if task.standing or task.status not in OPEN_STATUSES:
        return task.standing
    return fallback_standing(task.steps, task.status, task.waiting_on)


def shown_result(task: ExpertTask) -> ExpertTaskResult | None:
    """The stored result; a finished task with no result line shows the plain
    one ("Finished" and the files it saved), its counts kept."""
    if task.status != ExpertTaskStatus.DONE:
        return task.result
    if task.result is not None and task.result.summary:
        return task.result
    result = task.result or ExpertTaskResult()
    return result.model_copy(update={"summary": fallback_result(task.result)})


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


def waiting_links(
    links: Sequence[ExpertTaskLink], reviews: dict[str, PendingHumanReviewModel]
) -> list[ExpertTaskLink]:
    """The approval links that wait on a card still waiting, one per card
    (``card_links``): review ids repeat across parks, so a card parked by
    another call is not a link's, and a card that names no call is held by
    each identical proposal's link but shows once."""
    cards = {
        ref: WaitingCard(payload=review.payload, parked_at=review.created_at)
        for ref, review in reviews.items()
    }
    return card_links(links, cards)


def link_text(link: ExpertTaskLink, key: str) -> str:
    value = link.data.get(key)
    return value if isinstance(value, str) else ""


def _approval_view(link: ExpertTaskLink, waiting: set[str]) -> ApprovalLinkView:
    return ApprovalLinkView(
        review_id=link.ref_id,
        tool_call_id=link.tool_call_id,
        tool=link_text(link, "tool"),
        headline=link_text(link, "headline"),
        state=link.state,
        waiting=link.id in waiting,
    )
