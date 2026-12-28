"""What task views need besides the tasks (``ViewInputs``), read in bulk: a
fixed number of queries whatever the number of tasks. Links and chats must
load; the rest (why tasks closed, the messages they started from, approval
cards, schedules, what a question is about) cost their part of the view when
they fail, never the view."""

import asyncio
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from prisma.enums import ExpertTaskStatus

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.api.features.home.helpers import parse_datetime
from backend.data import expert_task_reads
from backend.data import human_review as review_db
from backend.data.expert_task_models import ExpertTask, ExpertTaskEvent, ExpertTaskLink
from backend.data.expert_task_reads import AskingText, GateAnswerRow, TaskChat
from backend.data.expert_task_scope import TaskScope
from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo
from backend.util.clients import get_scheduler_client
from backend.util.settings import Settings

from .answered import read_point
from .cadences import job_cadence, routine_cadences
from .deliveries import DELIVERIES_WEEKS
from .models import TaskExpert
from .question_reads import with_asked_questions
from .views import TaskCadence, ViewInputs, answers_by_task, moved_session_ids

logger = logging.getLogger(__name__)
settings = Settings()

_LOG_ID_CHARS = 12
_Reviews = dict[str, PendingHumanReviewModel]


async def load_inputs(
    user_id: str,
    tasks: Sequence[ExpertTask],
    experts: dict[str, TaskExpert],
    *,
    home: bool = False,
    scope: TaskScope | None = None,
) -> ViewInputs:
    """Links, chats, why closed ones closed, waiting approval cards (and the
    answers no keeper run has read yet), next runs and cadences for *tasks*;
    for the chat, the messages they started from; for *home*, what each
    question with choices is about, the questions a chat's stored ask cannot
    say, and when each repeat's runs delivered. With *scope* (Home's
    workspace), what is read about a chat is read only for chats in it."""
    links, chats, close_events, start_texts = await asyncio.gather(
        expert_task_reads.list_links_for_tasks(
            [task.id for task in tasks], user_id, scope
        ),
        expert_task_reads.get_task_chats(
            user_id, [task.session_id for task in tasks], scope
        ),
        _close_events(user_id, tasks),
        _no_texts() if home else _start_texts(user_id, tasks),
    )
    open_ids = {task.id for task in tasks if task.is_open}
    review_ids = sorted(
        {
            link.ref_id
            for task_id, task_links in links.items()
            if task_id in open_ids
            for link in task_links
            if link.kind == "approval" and link.state in (None, "waiting")
        }
    )
    scheduled = [task for task in tasks if task.status == ExpertTaskStatus.SCHEDULED]
    cards, (next_runs, cadences), asking_texts, deliveries, chats, moved_chats = (
        await asyncio.gather(
            _linked_reviews(user_id, review_ids),
            _schedules(user_id, scheduled, links, scope),
            _asking_texts(user_id, chats, scope) if home else _not_asking(),
            _deliveries(user_id, scheduled, scope) if home else _no_deliveries(),
            with_asked_questions(user_id, tasks if home else [], chats, scope),
            _moved_chats(user_id, close_events),
        )
    )
    reviews, answered = cards or ({}, {})
    inputs = ViewInputs(
        links=links,
        chats=chats,
        moved_chats=moved_chats,
        reviews=reviews,
        experts=experts,
        next_runs=next_runs,
        cadences=cadences,
        close_events=close_events,
        start_texts=start_texts,
        asking_texts=asking_texts,
        deliveries=deliveries,
    )
    if cards is None:
        # Unread, any card could still wait: no answer reads as carried.
        return inputs
    gate_rows = await _gate_answer_rows(
        user_id, tasks, links, (reviews, answered), scope
    )
    in_flight = answers_by_task(tasks, inputs, answered, datetime.now(UTC), gate_rows)
    return inputs.model_copy(update={"answered": in_flight})


async def _gate_answer_rows(
    user_id: str,
    tasks: Sequence[ExpertTask],
    links: dict[str, list[ExpertTaskLink]],
    cards: tuple[_Reviews, _Reviews],
    scope: TaskScope | None,
) -> dict[str, list[GateAnswerRow]]:
    """The rows the gate wrote for answers after the keeper's read point, in
    the chats of the tasks that wait on approvals whose cards are gone: the
    turn an answer started spends the card when it runs the call. Read only
    for those, each chat from the earliest read point of its tasks; a failed
    read costs the answers in flight. *cards* are those waiting and those
    answered."""
    waiting, answered = cards
    spent = [
        task
        for task in tasks
        if task.status == ExpertTaskStatus.NEEDS_YOU
        and any(
            link.kind == "approval"
            and link.state in (None, "waiting")
            and link.ref_id not in waiting
            and link.ref_id not in answered
            for link in links.get(task.id, [])
        )
    ]
    after: dict[str, int] = {}
    for task in spent:
        point = read_point(task)
        after[task.session_id] = min(after.get(task.session_id, point), point)
    if not after:
        return {}
    try:
        return await expert_task_reads.get_gate_answer_rows(user_id, after, scope)
    except Exception:
        logger.warning(f"Tasks could not load the chats' answers for {_log(user_id)}")
        return {}


async def _schedules(
    user_id: str,
    scheduled: Sequence[ExpertTask],
    links: dict[str, list[ExpertTaskLink]],
    scope: TaskScope | None,
) -> tuple[dict[str, datetime], dict[str, TaskCadence]]:
    """Each scheduled task's next run and how often it runs, from its jobs.
    With the scheduler unread, a routine's own row still says how often it
    runs; its next run is the scheduler's alone."""
    jobs = await _turn_jobs(user_id, scheduled, links)
    if jobs is None:
        organization_id = scope.organization_id if scope else None
        return {}, await routine_cadences(user_id, scheduled, links, organization_id)
    next_runs = {
        task_id: run
        for task_id, task_jobs in jobs.items()
        if (run := _next_run(task_jobs)) is not None
    }
    cadences = {
        task_id: cadence
        for task_id, task_jobs in jobs.items()
        if (cadence := job_cadence(task_jobs)) is not None
    }
    return next_runs, cadences


async def _close_events(
    user_id: str, tasks: Sequence[ExpertTask]
) -> dict[str, list[ExpertTaskEvent]]:
    """Why the cancelled ones closed; read only when one is cancelled."""
    cancelled = [task.id for task in tasks if task.status == ExpertTaskStatus.CANCELLED]
    if not cancelled:
        return {}
    try:
        return await expert_task_reads.list_close_events(user_id, cancelled)
    except Exception:
        logger.warning(f"Tasks could not load why tasks closed for {_log(user_id)}")
        return {}


async def _moved_chats(
    user_id: str, close_events: dict[str, list[ExpertTaskEvent]]
) -> dict[str, TaskChat]:
    """The chats tasks given to someone else went to, wherever they are now,
    for the organization and team their links open in."""
    moved = moved_session_ids(close_events)
    if not moved:
        return {}
    try:
        return await expert_task_reads.get_task_chats(user_id, moved)
    except Exception:
        logger.warning(f"Tasks could not load where tasks went for {_log(user_id)}")
        return {}


async def _start_texts(user_id: str, tasks: Sequence[ExpertTask]) -> dict[str, str]:
    starts = [task.start_message_id for task in tasks if task.start_message_id]
    if not starts:
        return {}
    try:
        return await expert_task_reads.get_start_texts(user_id, starts)
    except Exception:
        logger.warning(f"Tasks could not load start messages for {_log(user_id)}")
        return {}


async def _asking_texts(
    user_id: str, chats: dict[str, TaskChat], scope: TaskScope | None
) -> dict[str, AskingText] | None:
    """What each chat asking a question one pick answers wrote when it asked;
    None when it could not be read, so no card offers a pick blind."""
    asking = [
        chat.session_id
        for chat in chats.values()
        if chat.question and chat.question_options and not chat.question_allow_multiple
    ]
    if not asking:
        return {}
    try:
        return await expert_task_reads.get_asking_texts(user_id, asking, scope)
    except Exception:
        logger.warning(
            f"Tasks could not load what questions are about for {_log(user_id)}"
        )
        return None


async def _deliveries(
    user_id: str, scheduled: Sequence[ExpertTask], scope: TaskScope | None
) -> dict[str, list[datetime]]:
    """When each repeat's runs delivered, over the weeks Home counts; a
    failed read costs only the weeks in a row."""
    if not scheduled:
        return {}
    since = datetime.now(UTC) - timedelta(weeks=DELIVERIES_WEEKS)
    try:
        return await expert_task_reads.list_deliveries(
            user_id, [task.id for task in scheduled], since, scope
        )
    except Exception:
        logger.warning(f"Tasks could not load delivered runs for {_log(user_id)}")
        return {}


async def _no_deliveries() -> dict[str, list[datetime]]:
    return {}


async def _no_texts() -> dict[str, str]:
    return {}


async def _not_asking() -> dict[str, AskingText]:
    return {}


def _log(user_id: str) -> str:
    return user_id[:_LOG_ID_CHARS]


async def _linked_reviews(
    user_id: str, review_ids: list[str]
) -> tuple[_Reviews, _Reviews] | None:
    """The cards of links the keeper has not read an answer for: those still
    waiting, and those answered since (approved or declined), in one read.
    None when it failed: no card is known to wait, or to be gone."""
    if not review_ids:
        return {}, {}
    try:
        reviews = await review_db.get_reviews_by_node_exec_ids(review_ids, user_id)
    except Exception:
        logger.warning(f"Tasks could not load approval cards for {_log(user_id)}")
        return None
    waiting = {
        review_id: review
        for review_id, review in reviews.items()
        if str(review.status) == "WAITING"
    }
    answered = {
        review_id: review
        for review_id, review in reviews.items()
        if str(review.status) in ("APPROVED", "REJECTED")
    }
    return waiting, answered


async def _turn_jobs(
    user_id: str,
    scheduled: Sequence[ExpertTask],
    links: dict[str, list[ExpertTaskLink]],
) -> dict[str, list[CopilotTurnJobInfo]] | None:
    """Each scheduled task's jobs: those of its routine or follow-up. The
    person's own schedules only: *scheduled* is already limited to the
    workspace, and an organization-wide read would fetch every member's.
    Asks the scheduler only when a task is scheduled; None when it cannot be
    read."""
    if not scheduled:
        return {}
    try:
        jobs = await asyncio.wait_for(
            get_scheduler_client().get_execution_schedules(user_id=user_id),
            timeout=settings.config.schedule_read_timeout_seconds,
        )
    except Exception:
        logger.warning(f"Tasks could not load schedules for {_log(user_id)}")
        return None
    return {task.id: _jobs_of(links.get(task.id, []), jobs) for task in scheduled}


def _jobs_of(
    links: Sequence[ExpertTaskLink],
    jobs: Sequence[GraphExecutionJobInfo | CopilotTurnJobInfo],
) -> list[CopilotTurnJobInfo]:
    refs = {link.ref_id for link in links if link.kind in ("routine", "followup")}
    return [
        job
        for job in jobs
        if isinstance(job, CopilotTurnJobInfo)
        and refs & {job.id, job.schedule_id, job.routine_id}
    ]


def _next_run(jobs: Sequence[CopilotTurnJobInfo]) -> datetime | None:
    runs = [
        run for job in jobs if (run := parse_datetime(job.next_run_time)) is not None
    ]
    return min(runs, default=None)
