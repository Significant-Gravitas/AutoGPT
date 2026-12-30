"""A task as the chat card and Home show it, from the saved record plus what
is true right now: whether its chat runs a turn, whether its approvals still
wait, whether the person answered since the keeper last read it. A record with no words yet (a row from before the keeper wrote them,
or one the small model did not word) reads with the plain ones the keeper
writes (``copilot/tasks/words.py``). Pure: every input is read beforehand,
in bulk."""

from collections.abc import Mapping, Sequence
from datetime import datetime

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.service import strip_injected_context_for_display
from backend.copilot.tasks.level1 import SETUP_CLOSED
from backend.copilot.tasks.sign_ins import asked_during_the_reply
from backend.copilot.tasks.words import (
    GETTING_STARTED,
    fallback_result,
    fallback_standing,
    trim_words,
)
from backend.data.expert_task_cards import WaitingCard, card_links
from backend.data.expert_task_models import (
    OPEN_STATUSES,
    ExpertTask,
    ExpertTaskEvent,
    ExpertTaskLink,
    ExpertTaskResult,
)
from backend.data.expert_task_reads import AskingText, GateAnswerRow, TaskChat

from . import card_copy
from .answered import TaskAnswered, answers_in_flight
from .models import (
    ApprovalLinkView,
    TaskAnsweredView,
    TaskCancelReason,
    TaskDetail,
    TaskEventView,
    TaskExpert,
    TaskMovedTo,
    TaskView,
)

_CANCEL_REASONS: dict[str, TaskCancelReason] = {
    "untracked": "untracked",
    "reassigned": "reassigned",
    "expert_reset": "expert_reset",
}
START_TEXT_MAX_CHARS = 200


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
    moved_chats: dict[str, TaskChat] = Field(default_factory=dict)
    """The chats tasks given to someone else went to, by session id."""
    reviews: dict[str, PendingHumanReviewModel] = Field(default_factory=dict)
    """Approval cards still waiting, by review id."""
    experts: dict[str, TaskExpert] = Field(default_factory=dict)
    """Every Expert the user has had, by id."""
    next_runs: dict[str, datetime] = Field(default_factory=dict)
    """A scheduled task's next run, by task id."""
    cadences: dict[str, TaskCadence] = Field(default_factory=dict)
    """How often a scheduled task runs, by task id."""
    close_events: dict[str, list[ExpertTaskEvent]] = Field(default_factory=dict)
    """A cancelled task's ``cancelled`` and ``reassigned`` events, by task id."""
    start_texts: dict[str, str] = Field(default_factory=dict)
    """The saved text of the messages tasks started from, by message id."""
    asking_texts: dict[str, AskingText] | None = Field(default_factory=dict)
    """What a chat whose question one pick answers wrote when it asked, by
    session id; absent when it wrote nothing; None when it could not be read
    (Home only)."""
    answered: dict[str, TaskAnswered] = Field(default_factory=dict)
    """Answers no keeper run has read yet, by task id (``answered.py``)."""
    deliveries: dict[str, list[datetime]] = Field(default_factory=dict)
    """When a scheduled task's runs delivered, in the last 26 weeks, by task
    id (Home only)."""


def task_view(task: ExpertTask, inputs: ViewInputs) -> TaskView:
    links = inputs.links.get(task.id, [])
    waiting = {link.id for link in waiting_links(links, inputs.reviews)}
    chat = inputs.chats.get(task.session_id)
    answered = inputs.answered.get(task.id)
    live = live_status(task, chat, answered)
    reason = cancel_reason(live, chat, inputs.close_events.get(task.id, []))
    expert = expert_of(task.expert_id, inputs.experts)
    carrying = (
        _answered_view(answered, expert) if live == ExpertTaskStatus.WORKING else None
    )
    view = TaskView(
        id=task.id,
        title=task.title,
        status=task.status,
        live_status=live,
        chat_running=chat is not None and chat.busy,
        origin=task.origin,
        expert=expert,
        session_id=task.session_id,
        organization_id=chat.organization_id if chat else None,
        team_id=chat.team_id if chat else None,
        from_session_id=task.from_session_id,
        start_message_id=task.start_message_id,
        start_sequence=task.start_sequence,
        steps=task.steps,
        steps_done=sum(step.state == "done" for step in task.steps),
        steps_total=len(task.steps),
        standing=live_standing(task, live, carrying),
        waiting_on=task.waiting_on,
        result=shown_result(task),
        plain_result=_plain_result(task),
        next_step=task.next_step,
        approvals=[
            _approval_view(link, waiting) for link in links if link.kind == "approval"
        ],
        skipped=is_skipped(task),
        seen=task.seen_at is not None,
        next_run_at=inputs.next_runs.get(task.id),
        cancel_reason=reason,
        moved_to=(
            moved_to(inputs.close_events.get(task.id, []), inputs)
            if reason == "reassigned"
            else None
        ),
        start_text=start_text(task, inputs.start_texts),
        answered=carrying,
        created_at=task.created_at,
        updated_at=task.updated_at,
        finished_at=task.finished_at,
    )
    if task.status != ExpertTaskStatus.DONE:
        return view
    return view.model_copy(update={"result_lead": card_copy.result_lead(view)})


def answers_by_task(
    tasks: Sequence[ExpertTask],
    inputs: ViewInputs,
    answered_reviews: dict[str, PendingHumanReviewModel],
    now: datetime,
    gate_rows: dict[str, list[GateAnswerRow]] | None = None,
) -> dict[str, TaskAnswered]:
    """The answers each open task of *tasks* carries that no keeper run has
    read yet (``answered.answers_in_flight``), by task id: *inputs* hold the
    waiting cards, *answered_reviews* those answered since, *gate_rows* the
    rows the gate wrote for answers, by session id."""
    rows = gate_rows or {}
    return {
        task.id: answered
        for task in tasks
        if task.is_open
        and (
            answered := _in_flight(
                task, inputs, answered_reviews, now, rows.get(task.session_id, [])
            )
        )
        is not None
    }


def _in_flight(
    task: ExpertTask,
    inputs: ViewInputs,
    answered_reviews: dict[str, PendingHumanReviewModel],
    now: datetime,
    gate_rows: list[GateAnswerRow],
) -> TaskAnswered | None:
    links = inputs.links.get(task.id, [])
    waiting = waiting_links(links, inputs.reviews)
    chat = inputs.chats.get(task.session_id)
    return answers_in_flight(
        task, links, waiting, answered_reviews, chat, now, gate_rows
    )


def _answered_view(
    answered: TaskAnswered | None, expert: TaskExpert | None
) -> TaskAnsweredView | None:
    if answered is None:
        return None
    name = expert.name if expert is not None else "Otto"
    return TaskAnsweredView(
        approved=answered.approved,
        declined=answered.declined,
        line=card_copy.answered_line(answered, name),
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


def live_standing(
    task: ExpertTask, live: ExpertTaskStatus, carrying: TaskAnsweredView | None
) -> str | None:
    """Where the task stands now: the answer it carries ("3 approved. Max is
    on it."); what it waits on when a sign-in asked during the reply needs
    the person ("Waiting on you to connect GitHub"), as its stored line
    still names the step; the step in progress while it works only because
    its chat runs a turn, as its stored line still says what it waited on
    (a sign-in, a pause, approvals), which no card asks while the chat runs;
    else its stored line."""
    if carrying is not None:
        return carrying.line
    if live == ExpertTaskStatus.NEEDS_YOU and task.status == ExpertTaskStatus.WORKING:
        return fallback_standing(task.steps, live, task.waiting_on)
    if live == ExpertTaskStatus.WORKING and task.status != ExpertTaskStatus.WORKING:
        return fallback_standing(task.steps, ExpertTaskStatus.WORKING, None)
    return shown_standing(task)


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


def _plain_result(task: ExpertTask) -> bool:
    """Whether a finished task shows only the plain result line."""
    result = shown_result(task)
    if task.status != ExpertTaskStatus.DONE or result is None:
        return False
    return result.summary == fallback_result(task.result)


def live_status(
    task: ExpertTask, chat: TaskChat | None, answered: TaskAnswered | None = None
) -> ExpertTaskStatus:
    """The stored status, except: an open task in an archived chat reads as
    cancelled; one stored Working with a sign-in asked during the reply
    (``sign_ins.asked_during_the_reply``) needs the person at once, while
    the reply goes on; and one whose chat runs a turn, or that carries an
    answer no keeper run has read yet, reads as working."""
    if task.status not in OPEN_STATUSES:
        return task.status
    if chat is not None and chat.archived:
        return ExpertTaskStatus.CANCELLED
    if asked_during_the_reply(task):
        return ExpertTaskStatus.NEEDS_YOU
    if (chat is not None and chat.busy) or answered is not None:
        return ExpertTaskStatus.WORKING
    return task.status


def cancel_reason(
    live: ExpertTaskStatus,
    chat: TaskChat | None,
    events: list[ExpertTaskEvent],
) -> TaskCancelReason | None:
    """Why the task closed without finishing, by its newest ``cancelled``
    event; one that gives no reason (the keeper's, for an archived chat), an
    open task in an archived chat, or a stopped one whose chat was archived
    since, closed with its chat."""
    if live != ExpertTaskStatus.CANCELLED:
        return None
    said = next(
        (
            event.data.get("reason")
            for event in reversed(events)
            if event.kind == "cancelled"
        ),
        None,
    )
    archived = chat is not None and chat.archived
    # Stopped tracking says it can be tracked again, which needs the chat.
    if isinstance(said, str) and said in _CANCEL_REASONS:
        if not (said == "untracked" and archived):
            return _CANCEL_REASONS[said]
    return "archived" if archived else None


def moved_to(events: list[ExpertTaskEvent], inputs: ViewInputs) -> TaskMovedTo | None:
    """Where the task went, from its newest ``reassigned`` event, in the
    organization and team its new chat is in now."""
    moved = _newest_move(events)
    task_id, session_id = moved.get("to_task_id"), moved.get("to_session_id")
    if not isinstance(task_id, str) or not isinstance(session_id, str):
        return None
    expert_id = moved.get("to_expert_id")
    expert_id = expert_id if isinstance(expert_id, str) else None
    expert = expert_of(expert_id, inputs.experts)
    chat = inputs.moved_chats.get(session_id)
    return TaskMovedTo(
        task_id=task_id,
        session_id=session_id,
        organization_id=chat.organization_id if chat else None,
        team_id=chat.team_id if chat else None,
        expert_id=expert_id,
        expert_name=expert.name if expert else "Otto",
    )


def moved_session_ids(close_events: Mapping[str, list[ExpertTaskEvent]]) -> list[str]:
    """The chats the tasks given to someone else went to."""
    return sorted(
        {
            session_id
            for events in close_events.values()
            if isinstance(session_id := _newest_move(events).get("to_session_id"), str)
        }
    )


def _newest_move(events: list[ExpertTaskEvent]) -> dict:
    return next(
        (event.data for event in reversed(events) if event.kind == "reassigned"),
        {},
    )


def start_text(task: ExpertTask, texts: dict[str, str]) -> str | None:
    """The message the task started from, without the context the server put
    in front of it, on one line and shortened for a quote."""
    saved = texts.get(task.start_message_id or "")
    if not saved:
        return None
    words = " ".join(strip_injected_context_for_display(saved).split())
    return trim_words(words, START_TEXT_MAX_CHARS) or None


def is_skipped(task: ExpertTask) -> bool:
    """Skipped on Home and nothing happened in its chat since: a turn after
    the skip brings the card back to its place."""
    if task.skipped_at is None or task.status not in OPEN_STATUSES:
        return False
    return task.last_turn_at is None or task.skipped_at >= task.last_turn_at


def closed_placeholder(task: ExpertTask) -> bool:
    """Cancelled while still an Expert's opening question, titled as one with
    no start message (``facts.placeholder_title``): level 1 closed it quietly,
    or the person stopped tracking it or gave it to someone else."""
    return (
        task.status == ExpertTaskStatus.CANCELLED
        and task.title == GETTING_STARTED
        and task.start_message_id is None
    )


def closed_quietly(task: ExpertTask, status_reasons: Mapping[str, str]) -> bool:
    """An Expert's opening question level 1 closed with nothing to show
    (``setup_closed``, the reason of its newest status change in
    *status_reasons*): it was never work, so its chat shows no card. One
    stopped or given to someone else keeps its card, which offers to track
    the chat again or says where the task went."""
    return closed_placeholder(task) and status_reasons.get(task.id) == SETUP_CLOSED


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
