"""Reads behind the tasks API, in bulk: a fixed number of queries whatever the
number of tasks. The task reads themselves must succeed; the rest (approval
cards, schedules, ideas, names, the old Home's rows) cost their part of the
page when they fail, never the page."""

import asyncio
import logging
from collections.abc import Sequence
from datetime import datetime, timedelta

from autogpt_libs.auth.models import RequestContext
from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.api.features.home.helpers import parse_datetime
from backend.api.features.home.models import HomeAttentionItem
from backend.api.features.home.service import build_attention_items
from backend.api.features.onboarding_dump import suggested_tasks
from backend.data import expert_task_reads, expert_tasks
from backend.data import human_review as review_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskEvent,
    ExpertTaskLink,
)
from backend.data.expert_task_reads import AskingText, TaskChat
from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo
from backend.util.clients import get_scheduler_client
from backend.util.settings import Settings

from .feed import compose_home_feed, to_ideas
from .models import HomeFeed, HomeIdea, TaskDetail, TaskExpert, TaskView
from .views import ViewInputs, task_detail, task_view

logger = logging.getLogger(__name__)
settings = Settings()

OPEN_LIMIT = 100
"""Working and scheduled tasks, newest first; asks are read apart."""
WAITING_LIMIT = 500
FINISHED_LIMIT = 50
_UNASKING = [ExpertTaskStatus.WORKING, ExpertTaskStatus.SCHEDULED]
_WEEK = timedelta(days=7)
_LOG_ID_CHARS = 12


class _People(BaseModel):
    experts: dict[str, TaskExpert]
    """Everyone the user has hired, archived included, by id."""
    roster: list[TaskExpert]
    """Those still on the team, in the order they joined."""


class _FeedReads(BaseModel):
    open_tasks: list[ExpertTask]
    finished: list[ExpertTask]
    finished_this_week: int
    people: _People
    attention: list[HomeAttentionItem]


async def load_home_feed(
    user_id: str, now: datetime, ctx: RequestContext | None = None
) -> HomeFeed:
    """The Home feed: open tasks, the newest finished, who is on the team and
    what else needs the customer. Ideas are read only on a quiet day."""
    reads = await _read_feed(user_id, now, ctx)
    tasks = [*reads.open_tasks, *reads.finished]
    inputs = await load_inputs(user_id, tasks, reads.people.experts, home=True)

    def compose(ideas: list[HomeIdea]) -> HomeFeed:
        return compose_home_feed(
            open_tasks=reads.open_tasks,
            finished_tasks=reads.finished,
            finished_this_week=reads.finished_this_week,
            inputs=inputs,
            roster=reads.people.roster,
            ideas=ideas,
            attention=reads.attention,
        )

    feed = compose([])
    if feed.cards or feed.attention:
        return feed
    return compose(await _ideas(user_id, reads.people.experts))


async def _read_feed(
    user_id: str, now: datetime, ctx: RequestContext | None
) -> _FeedReads:
    """Asks are read apart from working and scheduled tasks, so however many
    repeats pile up, no ask drops off Home."""
    waiting, unasking, finished, week, people, attention = await asyncio.gather(
        expert_task_reads.list_waiting_tasks(user_id, limit=WAITING_LIMIT),
        expert_tasks.list_expert_tasks(user_id, statuses=_UNASKING, limit=OPEN_LIMIT),
        expert_task_reads.list_finished_tasks(user_id, limit=FINISHED_LIMIT),
        expert_task_reads.count_finished_tasks(user_id, now - _WEEK),
        _people(user_id),
        build_attention_items(user_id=user_id, ctx=ctx, now=now),
    )
    return _FeedReads(
        open_tasks=[*waiting, *unasking],
        finished=finished,
        finished_this_week=week,
        people=people,
        attention=attention,
    )


async def load_views(user_id: str, tasks: Sequence[ExpertTask]) -> list[TaskView]:
    """*tasks* as the chat card shows them, in the order given."""
    people = await _people(user_id)
    inputs = await load_inputs(user_id, tasks, people.experts)
    return [task_view(task, inputs) for task in tasks]


async def load_detail(
    user_id: str, task: ExpertTask, events: Sequence[ExpertTaskEvent]
) -> TaskDetail:
    people = await _people(user_id)
    inputs = await load_inputs(user_id, [task], people.experts)
    return task_detail(task, inputs, list(events))


async def load_inputs(
    user_id: str,
    tasks: Sequence[ExpertTask],
    experts: dict[str, TaskExpert],
    *,
    home: bool = False,
) -> ViewInputs:
    """Links, chats, why closed ones closed, waiting approval cards and next
    runs for *tasks*; for the chat, the messages they started from; for
    *home*, what each question with choices is about."""
    links, chats, close_events, start_texts = await asyncio.gather(
        expert_task_reads.list_links_for_tasks([task.id for task in tasks], user_id),
        expert_task_reads.get_task_chats(user_id, [task.session_id for task in tasks]),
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
    reviews, next_runs, asking_texts = await asyncio.gather(
        _waiting_reviews(user_id, review_ids),
        _next_runs(user_id, scheduled, links),
        _asking_texts(user_id, chats) if home else _not_asking(),
    )
    return ViewInputs(
        links=links,
        chats=chats,
        reviews=reviews,
        experts=experts,
        next_runs=next_runs,
        close_events=close_events,
        start_texts=start_texts,
        asking_texts=asking_texts,
    )


async def _people(user_id: str) -> _People:
    try:
        identities = await experts_db.list_expert_identities(user_id)
    except Exception:
        logger.warning(f"Tasks could not load the team of {user_id[:_LOG_ID_CHARS]}")
        return _People(experts={}, roster=[])
    experts = {
        identity.id: TaskExpert(
            id=identity.id,
            name=identity.name,
            role=identity.role,
            avatar_url=identity.avatar_url,
        )
        for identity in identities
    }
    joined = sorted(
        (identity for identity in identities if not identity.is_archived),
        key=lambda identity: (identity.created_at is None, identity.created_at),
    )
    return _People(experts=experts, roster=[experts[i.id] for i in joined])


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
    user_id: str, chats: dict[str, TaskChat]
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
        return await expert_task_reads.get_asking_texts(user_id, asking)
    except Exception:
        logger.warning(
            f"Tasks could not load what questions are about for {_log(user_id)}"
        )
        return None


async def _no_texts() -> dict[str, str]:
    return {}


async def _not_asking() -> dict[str, AskingText]:
    return {}


def _log(user_id: str) -> str:
    return user_id[:_LOG_ID_CHARS]


async def _waiting_reviews(
    user_id: str, review_ids: list[str]
) -> dict[str, PendingHumanReviewModel]:
    if not review_ids:
        return {}
    try:
        reviews = await review_db.get_reviews_by_node_exec_ids(review_ids, user_id)
    except Exception:
        logger.warning(
            f"Tasks could not load approval cards for {user_id[:_LOG_ID_CHARS]}"
        )
        return {}
    return {
        review_id: review
        for review_id, review in reviews.items()
        if str(review.status) == "WAITING"
    }


async def _next_runs(
    user_id: str,
    scheduled: Sequence[ExpertTask],
    links: dict[str, list[ExpertTaskLink]],
) -> dict[str, datetime]:
    """Each scheduled task's next run, from the jobs of its routine or
    follow-up. Asks the scheduler only when a task is scheduled."""
    if not scheduled:
        return {}
    try:
        jobs = await asyncio.wait_for(
            get_scheduler_client().get_execution_schedules(user_id=user_id),
            timeout=settings.config.schedule_read_timeout_seconds,
        )
    except Exception:
        logger.warning(f"Tasks could not load schedules for {user_id[:_LOG_ID_CHARS]}")
        return {}
    runs = {task.id: _next_run(links.get(task.id, []), jobs) for task in scheduled}
    return {task_id: run for task_id, run in runs.items() if run is not None}


def _next_run(
    links: Sequence[ExpertTaskLink],
    jobs: Sequence[GraphExecutionJobInfo | CopilotTurnJobInfo],
) -> datetime | None:
    refs = {link.ref_id for link in links if link.kind in ("routine", "followup")}
    runs = [
        run
        for job in jobs
        if job.kind == "copilot_turn"
        and refs & {job.id, job.schedule_id, job.routine_id}
        and (run := parse_datetime(job.next_run_time)) is not None
    ]
    return min(runs, default=None)


async def _ideas(user_id: str, experts: dict[str, TaskExpert]) -> list[HomeIdea]:
    try:
        suggested = await suggested_tasks.get_suggested_tasks(user_id)
    except Exception:
        logger.warning(f"Tasks could not load ideas for {user_id[:_LOG_ID_CHARS]}")
        return []
    return to_ideas(suggested.tasks, experts)
