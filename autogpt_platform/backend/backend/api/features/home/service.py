import asyncio
import itertools
import logging
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, check_org_permission
from cachetools import TTLCache
from pydantic import BaseModel, ValidationError

from backend.api.features.experts import experts_db
from backend.api.features.experts.models import Expert
from backend.api.features.experts.team_expert_attention import (
    TeamExpertNeed,
    list_team_expert_needs,
)
from backend.api.features.experts.team_expert_chats import team_experts_to_answer
from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.api.features.library import db as library_db
from backend.copilot import db as chat_db
from backend.copilot.briefing.models import BriefingContent
from backend.copilot.model import ChatSessionInfo
from backend.copilot.scheduled_chats import service as scheduled_chats
from backend.copilot.scheduled_chats.service import PausedScheduledChat
from backend.data import activity_event as activity_db
from backend.data import briefing as briefing_db
from backend.data import execution as execution_db
from backend.data import human_review as review_db
from backend.data import user as user_db
from backend.data import workspace as workspace_db
from backend.data.credit import get_credit_model
from backend.data.execution import GraphExecutionMeta
from backend.data.execution_cost_summary import (
    UserExecutionCostSummary,
    get_user_cost_summary,
)
from backend.data.personal_scope import personal_org_ids
from backend.data.tenancy import get_user_team_ids, is_own_personal_org
from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo
from backend.util.clients import get_scheduler_client
from backend.util.settings import Settings
from backend.util.timezone_utils import get_user_timezone_or_utc

from .compose import compose_home_dashboard
from .models import HomeDashboardResponse
from .recent_work import RECENT_WORK_WINDOW, scheduled_graph_id

logger = logging.getLogger(__name__)
settings = Settings()

_EXECUTION_LIMIT = 300
_REVIEW_LIMIT = 100
_WORK_EVENT_LIMIT = 200
# Schedules missing from the active list that one Home load checks, all in
# one scheduler call.
_MAX_SCHEDULE_LOOKUPS = 20
# Three process-local, best-effort records of the schedule checks, all keyed
# by ``(user_id, schedule_id, graph_id)`` and touched from the event loop
# alone.
#
# ``_SCHEDULE_CHECKS`` orders the lookups: when each row was last checked and
# answered, whatever the answer (stored, paused or not, unreadable, or
# deleted), as a sequence number. Home reads active schedules only, so a
# paused schedule is missing from that read on every load, and the activity
# rows of a deleted one are read again on every load too: without this, the
# newest twenty such rows would take every lookup on every load, and an older
# deleted row would never be checked. Rows never checked go first, then the
# longest-unchecked, so the lookups rotate through every row whatever the
# answers were, rows already answered deleted included. Losing an entry only
# costs a row its turn.
#
# ``_SCHEDULE_DELETIONS`` is the evidence: the rows a check answered deleted,
# each with when that lookup was asked. They stay hidden on later loads
# whether or not the rotation gives them a lookup, and while the schedule read
# fails, but only rows created by then: a replacement created under the same
# id afterwards shows. The evidence lasts as long as the activity rows it
# hides are read, and is dropped when the schedule is back in the active list
# or a later check answers that it is stored or unreadable; a failed call
# records nothing. It is still best-effort: an entry evicted at ``maxsize``, a
# process restart, or a load served by another replica has none, so there a
# deleted row may reappear until the scheduler answers for it again.
#
# ``_SCHEDULE_OBSERVATIONS`` keeps the order of what each row was last seen
# to be: the sequence number taken before the newest observation that applied
# to it (a lookup's answer, or the row in the active list). Overlapping Home
# loads can finish out of order, so a lookup answered after a newer
# observation is ignored rather than restoring or clearing evidence that
# observation already settled.
_SCHEDULE_CHECKS = TTLCache[tuple[str, str, str], int](maxsize=10_000, ttl=60 * 60)
_SCHEDULE_DELETIONS = TTLCache[tuple[str, str, str], datetime](
    maxsize=10_000, ttl=RECENT_WORK_WINDOW.total_seconds()
)
_SCHEDULE_OBSERVATIONS = TTLCache[tuple[str, str, str], int](
    maxsize=10_000, ttl=RECENT_WORK_WINDOW.total_seconds()
)
_SCHEDULE_CHECK_SEQUENCE = itertools.count()
# Enough of a user id to correlate log lines for one user without writing the
# whole identifier into logs that are retained and widely readable.
_LOG_ID_CHARS = 12


class HomeSourceData(BaseModel):
    experts: list[Expert]
    executions: list[GraphExecutionMeta]
    reviews: list[PendingHumanReviewModel]
    cost_summary: UserExecutionCostSummary
    schedules: list[GraphExecutionJobInfo | CopilotTurnJobInfo]
    schedules_unavailable: bool = False
    credits_balance: int | None
    questions: list[ChatSessionInfo]
    work_events: list[activity_db.ActivityEvent]
    paused_chats: list[PausedScheduledChat]
    team_expert_needs: list[TeamExpertNeed]
    timezone_name: str


async def build_home_dashboard(
    *,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    ctx: RequestContext | None = None,
) -> HomeDashboardResponse:
    now = datetime.now(timezone.utc)
    week_start = now - timedelta(days=7)
    personal_workspace = await _is_personal_workspace(user_id, organization_id)
    data = await _load_home_source_data(
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
        personal_workspace=personal_workspace,
        ctx=ctx,
        now=now,
        week_start=week_start,
    )
    graph_ids = list(
        {execution.graph_id for execution in data.executions}
        | {review.graph_id for review in data.reviews if review.graph_id}
        # A schedule's own workflow names its Recent work group.
        | {
            graph_id
            for event in data.work_events
            if (graph_id := scheduled_graph_id(event, organization_id))
        }
    )
    work_session_ids = list(
        {event.session_id for event in data.work_events if event.session_id}
    )
    # All depend on the gathered data (graph ids / session ids / timezone) but
    # not on each other, so these reads cost no extra round-trip.
    (
        library_refs,
        persisted_briefing,
        session_titles,
        team_experts_asking,
    ) = await asyncio.gather(
        # Removed agents keep naming their past runs on the Recent work card.
        library_db.get_library_agent_refs_by_graph_ids(
            user_id,
            graph_ids,
            include_deleted=True,
            organization_id=organization_id,
            team_id_restriction=team_id,
        ),
        _persisted_briefing(
            user_id=user_id,
            personal_workspace=personal_workspace,
            timezone_name=data.timezone_name,
            now=now,
        ),
        _get_session_titles(user_id=user_id, session_ids=work_session_ids),
        _get_team_experts_asking(
            user_id=user_id,
            organization_id=None if personal_workspace else organization_id,
            questions=data.questions,
        ),
    )

    return compose_home_dashboard(
        now=now,
        experts=data.experts,
        executions=data.executions,
        reviews=data.reviews,
        schedules=data.schedules,
        library_refs=library_refs,
        cost_summary=data.cost_summary,
        credits_balance=data.credits_balance,
        timezone_name=data.timezone_name,
        questions=data.questions,
        persisted_briefing=persisted_briefing,
        work_events=data.work_events,
        session_titles=session_titles,
        paused_chats=data.paused_chats,
        team_expert_needs=data.team_expert_needs,
        team_experts_asking=team_experts_asking,
        schedules_unavailable=data.schedules_unavailable,
        organization_id=organization_id,
    )


async def _is_personal_workspace(user_id: str, organization_id: str | None) -> bool:
    """Whether this Home is the caller's own: no org, or their own personal org.

    The stored briefing belongs to the user, untagged by org, and the activity
    log doesn't say in which team of an org something was made, so a team
    org's Home leaves both out. A check that cannot answer leaves them out
    too: it costs those two cards, not the page.
    """
    if organization_id is None:
        return True
    try:
        return await is_own_personal_org(user_id, organization_id)
    except Exception:
        logger.warning(
            "Home could not check the workspace for user %s",
            user_id[:_LOG_ID_CHARS],
        )
        return False


async def _persisted_briefing(
    *,
    user_id: str,
    personal_workspace: bool,
    timezone_name: str,
    now: datetime,
) -> BriefingContent | None:
    """Today's stored briefing, or None when home should compute live instead.

    None covers every way the anchor can be missing: no row yet (a pre-9am
    signup), a job that failed, and — mirroring `briefings/routes.py` — stored
    content written by a different composer version that no longer validates.

    `delivered_at` is deliberately not part of that test. An unstamped row
    means the content was stored but the thread post failed, and
    `generate_and_deliver_briefing` redelivers *that same stored content* on
    its next run rather than recomposing it. The undelivered row is therefore
    already the canonical story; skipping it would put home back on a live
    recompute that drifts from the message the user is about to receive —
    exactly the divergence this card exists to remove.

    The date comes off the request's own `now` rather than a second clock read:
    loading the source data takes long enough to cross local midnight, and the
    card would then look up tomorrow's row for a dashboard composed against
    yesterday.
    """
    if not personal_workspace:
        return None
    briefing_date = now.astimezone(ZoneInfo(timezone_name)).date()
    try:
        record = await briefing_db.get_briefing_for_date(user_id, briefing_date)
    except Exception:
        logger.warning(
            "Home could not load the briefing for user %s", user_id[:_LOG_ID_CHARS]
        )
        return None
    if record is None:
        return None
    try:
        content = BriefingContent.model_validate(record.content)
    except ValidationError:
        logger.warning(
            "Briefing %s failed to validate against BriefingContent; "
            "home is composing its card live instead",
            record.id,
        )
        return None
    return content


async def _load_home_source_data(
    *,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    personal_workspace: bool,
    ctx: RequestContext | None,
    now: datetime,
    week_start: datetime,
) -> HomeSourceData:
    team_ids = (
        [team_id]
        if team_id is not None
        else (
            await get_user_team_ids(user_id, organization_id)
            if organization_id is not None
            else []
        )
    )
    experts_task = asyncio.create_task(
        experts_db.list_experts(
            user_id,
            organization_id=organization_id,
            team_id_restriction=team_id,
            team_ids=team_ids,
        )
    )
    executions_task = asyncio.create_task(
        execution_db.get_graph_executions(
            user_id=user_id,
            organization_id=organization_id,
            team_id=team_id,
            created_time_gte=week_start,
            created_time_lte=now,
            limit=_EXECUTION_LIMIT,
        )
    )
    reviews_task = asyncio.create_task(
        review_db.get_pending_reviews_for_user(
            user_id,
            page=1,
            page_size=_REVIEW_LIMIT,
            organization_id=organization_id,
            team_id_restriction=team_id,
            team_ids=team_ids,
        )
    )
    cost_summary_task = asyncio.create_task(
        get_user_cost_summary(
            user_id=user_id,
            since=week_start,
            until=now,
            include_by_expert=True,
            organization_id=organization_id,
            team_id_restriction=team_id,
        )
    )
    schedules_task = asyncio.create_task(
        _get_schedules(
            user_id=user_id,
            organization_id=organization_id,
            team_ids=team_ids,
        )
    )
    credits_task = asyncio.create_task(_get_credits(user_id=user_id, ctx=ctx))
    questions_task = asyncio.create_task(
        _get_pending_questions(
            user_id=user_id,
            organization_id=organization_id,
            team_ids=team_ids,
        )
    )
    work_events_task = asyncio.create_task(
        _get_work_events(
            user_id=user_id,
            since=week_start,
            organization_id=organization_id,
            personal_workspace=personal_workspace,
        )
    )
    paused_chats_task = asyncio.create_task(
        _get_paused_chats(
            user_id=user_id,
            organization_id=organization_id,
            team_ids=team_ids,
        )
    )
    needs_task = asyncio.create_task(
        _get_team_expert_needs(
            user_id=user_id,
            organization_id=None if personal_workspace else organization_id,
        )
    )
    user_task = asyncio.create_task(user_db.get_user_by_id(user_id))

    async def work_events_still_scheduled() -> list[activity_db.ActivityEvent]:
        # Starts once its own two reads are in, not after every other card's.
        events, schedules = await asyncio.gather(work_events_task, schedules_task)
        return await _without_deleted_schedules(
            user_id=user_id,
            organization_id=organization_id,
            events=events,
            schedules=schedules,
        )

    filtered_work_events_task = asyncio.create_task(work_events_still_scheduled())
    # Gather rather than awaiting one by one: a failure in the first task would
    # otherwise leave the rest detached with their exceptions never retrieved.
    started: list[asyncio.Task[Any]] = [
        experts_task,
        executions_task,
        reviews_task,
        cost_summary_task,
        schedules_task,
        credits_task,
        questions_task,
        work_events_task,
        paused_chats_task,
        needs_task,
        user_task,
        filtered_work_events_task,
    ]
    await asyncio.gather(*started)
    user = user_task.result()
    schedules = schedules_task.result()
    return HomeSourceData(
        experts=experts_task.result(),
        executions=executions_task.result(),
        reviews=reviews_task.result(),
        cost_summary=cost_summary_task.result(),
        schedules=schedules or [],
        schedules_unavailable=schedules is None,
        credits_balance=credits_task.result(),
        questions=questions_task.result(),
        work_events=filtered_work_events_task.result(),
        paused_chats=paused_chats_task.result(),
        team_expert_needs=needs_task.result(),
        timezone_name=get_user_timezone_or_utc(user.timezone if user else None),
    )


async def _get_schedules(
    *,
    user_id: str,
    organization_id: str | None,
    team_ids: list[str],
) -> list[GraphExecutionJobInfo | CopilotTurnJobInfo] | None:
    # Deliberately owner-scoped: executions, reviews and cost totals on this page
    # are all personal, so org/team schedules would surface upcoming runs whose
    # outcomes and approvals could never appear anywhere else on the dashboard.
    # Bounded like the library's schedule badges: a slow scheduler costs the
    # upcoming-runs rows, not the whole dashboard. None means it didn't answer:
    # the rows are unknown, not absent.
    try:
        return await asyncio.wait_for(
            get_scheduler_client().get_execution_schedules(
                user_id=user_id, organization_id=organization_id, team_ids=team_ids
            ),
            timeout=settings.config.schedule_read_timeout_seconds,
        )
    except Exception:
        logger.warning(
            "Home could not load schedules for user %s", user_id[:_LOG_ID_CHARS]
        )
        return None


async def _without_deleted_schedules(
    *,
    user_id: str,
    organization_id: str | None,
    events: list[activity_db.ActivityEvent],
    schedules: list[GraphExecutionJobInfo | CopilotTurnJobInfo] | None,
) -> list[activity_db.ActivityEvent]:
    """Drop the ``schedule.created`` rows of workflow schedules that were
    deleted since. Deleting one writes no row, so the log alone can't tell.

    Only rows this Home's schedule read can see are judged: a schedule made
    in another workspace is missing from that read without being deleted.
    Home reads active schedules only, so the rows whose schedule isn't among
    them are checked by id, paused ones included, in one scheduler call. That
    read neither scans the jobstore nor restores parked jobs, as a paused
    listing would. A missing or replaced job drops a row, as does one
    another account now holds under the id, which Home can't tell from a
    vacant one; a call that fails or times out, or a job the scheduler can't
    read, keeps it: a deleted schedule listed a while longer beats a live one
    hidden. A row answered deleted on an earlier load stays hidden without
    another lookup (``_SCHEDULE_DELETIONS``), even while the schedule read
    fails, until its schedule is active again or a later check finds it
    stored or unreadable. A schedule read that fails starts no lookup.
    """

    def event_key(event: activity_db.ActivityEvent) -> tuple[str, str] | None:
        # Another organization's row is Otto's on this Home and missing from
        # its schedule read without being deleted, so it is never judged here.
        graph_id = scheduled_graph_id(event, organization_id)
        if not event.schedule_id or not graph_id:
            return None
        # A caller can reuse a deleted job's ID for another workflow. A
        # schedule's graph, unlike its name or timing, never changes in place.
        return event.schedule_id, graph_id

    def without_confirmed_deletions() -> list[activity_db.ActivityEvent]:
        return [
            event
            for event in events
            if (key := event_key(event)) is None
            or not _confirmed_deleted(user_id, key, event)
        ]

    if schedules is None:
        # The active list is unknown, so nothing is checked or recorded, but
        # what earlier checks confirmed still holds.
        return without_confirmed_deletions()

    # Taken before anything is awaited: an observation made by a load that
    # started later carries a larger number and wins over this one.
    observed = next(_SCHEDULE_CHECK_SEQUENCE)
    known = _graph_schedule_ids(schedules)
    keys = list(
        dict.fromkeys(key for event in events if (key := event_key(event)) is not None)
    )
    # A schedule back in the active list was recreated (or never gone):
    # whatever an earlier check said about it no longer holds.
    for key in keys:
        if key in known:
            entry = (user_id, *key)
            _SCHEDULE_DELETIONS.pop(entry, None)
            _SCHEDULE_OBSERVATIONS[entry] = observed
    # Events arrive newest-first; keep that order so the checks go to the
    # rows nearest the top of the feed.
    missing = [key for key in keys if key not in known]
    if not missing:
        return events
    # Rows past the cap stay, unchecked, rather than cost each Home load more;
    # they go first on a later load (``_SCHEDULE_CHECKS``).
    checked = _schedules_to_check(user_id, missing)[:_MAX_SCHEDULE_LOOKUPS]
    asked_at = datetime.now(timezone.utc)
    found = await _schedules_exist(schedules=checked, user_id=user_id)
    if found is None or None in found:
        logger.warning(
            "Home could not check every schedule for user %s",
            user_id[:_LOG_ID_CHARS],
        )
    if found is not None:
        for (schedule_id, graph_id), exists in zip(checked, found):
            entry = (user_id, schedule_id, graph_id)
            # Every answered row has had its turn, a deleted one included: its
            # activity row comes back on the next load, and forgetting the
            # check would put it first again ahead of the rows still waiting.
            _SCHEDULE_CHECKS[entry] = next(_SCHEDULE_CHECK_SEQUENCE)
            if _SCHEDULE_OBSERVATIONS.get(entry, -1) > observed:
                # A load that started later already saw this row.
                continue
            _SCHEDULE_OBSERVATIONS[entry] = observed
            if exists is False:
                _SCHEDULE_DELETIONS[entry] = asked_at
            else:
                _SCHEDULE_DELETIONS.pop(entry, None)
    return without_confirmed_deletions()


def _confirmed_deleted(
    user_id: str, key: tuple[str, str], event: activity_db.ActivityEvent
) -> bool:
    """Whether a check answered *key* deleted after *event* was written. A
    lookup asked before the row existed can't speak for it: that row is a
    replacement created under the same id since."""
    confirmed_at = _SCHEDULE_DELETIONS.get((user_id, *key))
    return confirmed_at is not None and event.created_at <= confirmed_at


def _schedules_to_check(
    user_id: str, missing: list[tuple[str, str]]
) -> list[tuple[str, str]]:
    """*missing*, newest first, reordered so the rows never checked lead,
    in feed order, and the rows checked before follow, longest-unchecked
    first. Rows already answered deleted take their turn like the rest: they
    stay hidden whether or not they are checked, and a check lets one whose
    id was reused for a paused schedule show again."""
    unchecked = [key for key in missing if (user_id, *key) not in _SCHEDULE_CHECKS]
    checked_before = sorted(
        (key for key in missing if (user_id, *key) in _SCHEDULE_CHECKS),
        key=lambda key: _SCHEDULE_CHECKS.get((user_id, *key), -1),
    )
    return unchecked + checked_before


async def _schedules_exist(
    *, schedules: list[tuple[str, str]], user_id: str
) -> list[bool | None] | None:
    """Whether each ``(schedule_id, graph_id)`` is still stored, paused or
    not, in the order given; an answer is None when the scheduler can't say
    for that schedule, and the whole result None when the call fails, times
    out, or doesn't answer for every schedule asked about."""
    try:
        found = await asyncio.wait_for(
            get_scheduler_client().execution_schedules_exist(
                schedules=schedules, user_id=user_id
            ),
            timeout=settings.config.schedule_read_timeout_seconds,
        )
    except Exception:
        return None
    return found if len(found) == len(schedules) else None


def _graph_schedule_ids(
    schedules: list[GraphExecutionJobInfo | CopilotTurnJobInfo],
) -> set[tuple[str, str]]:
    # A job is stored under its schedule id; legacy jobs carry none in their
    # kwargs but also never recorded a ``schedule.created`` row.
    return {
        (schedule_id, schedule.graph_id)
        for schedule in schedules
        if isinstance(schedule, GraphExecutionJobInfo)
        for schedule_id in (schedule.id, schedule.schedule_id)
        if schedule_id
    }


async def _get_paused_chats(
    *,
    user_id: str,
    organization_id: str | None,
    team_ids: list[str],
) -> list[PausedScheduledChat]:
    # Fail-soft like schedules: a broken read costs these items, not the page.
    try:
        paused = await scheduled_chats.list_paused_scheduled_chats(user_id)
        if organization_id is None or not paused:
            return paused
        # Only the chats that run in this workspace, read like the schedules
        # above but with paused jobs, since a streak's pause stopped them.
        jobs = await asyncio.wait_for(
            get_scheduler_client().get_execution_schedules(
                user_id=user_id,
                kind="copilot_turn",
                organization_id=organization_id,
                team_ids=team_ids,
                include_paused=True,
            ),
            timeout=settings.config.schedule_read_timeout_seconds,
        )
    except Exception:
        logger.warning(
            "Home could not load paused scheduled chats for user %s",
            user_id[:_LOG_ID_CHARS],
        )
        return []
    in_scope = {
        job.routine_id or job.id for job in jobs if isinstance(job, CopilotTurnJobInfo)
    }
    return [chat for chat in paused if chat.schedule_key in in_scope]


async def _get_team_expert_needs(
    *, user_id: str, organization_id: str | None
) -> list[TeamExpertNeed]:
    # Fail-soft like schedules: a broken read costs these items, not the page.
    if organization_id is None:
        return []
    try:
        return await list_team_expert_needs(user_id, organization_id)
    except Exception:
        logger.warning(
            "Home could not load what the teams' experts need for user %s",
            user_id[:_LOG_ID_CHARS],
            exc_info=True,
        )
        return []


async def _get_pending_questions(
    *,
    user_id: str,
    organization_id: str | None,
    team_ids: list[str],
) -> list[ChatSessionInfo]:
    # Fail-soft like schedules and credits: a chat that was deleted or whose
    # metadata no longer parses must cost the user one row, not the page.
    try:
        return await chat_db.get_sessions_with_pending_question(
            user_id,
            organization_id=organization_id,
            team_ids=team_ids,
        )
    except Exception:
        logger.warning(
            "Home could not load pending questions for user %s",
            user_id[:_LOG_ID_CHARS],
        )
        return []


async def _get_team_experts_asking(
    *, user_id: str, organization_id: str | None, questions: list[ChatSessionInfo]
) -> list[Expert]:
    """The teams' experts behind *questions*, which aren't among the person's own.
    One they can't answer any more is left out, and its question with it."""
    if organization_id is None:
        return []
    expert_ids = {
        session.expert_id
        for session in questions
        if session.expert_id and session.metadata.team_expert
    }
    # Fail-soft like the questions: a broken read costs these, not the page.
    try:
        return await team_experts_to_answer(user_id, organization_id, expert_ids)
    except Exception:
        logger.warning(
            "Home could not load the teams' experts that ask user %s",
            user_id[:_LOG_ID_CHARS],
            exc_info=True,
        )
        return []


async def _get_work_events(
    *,
    user_id: str,
    since: datetime,
    organization_id: str | None,
    personal_workspace: bool,
) -> list[activity_db.ActivityEvent]:
    """What the user made in their own place; what they made in a team
    organization isn't shown here."""
    if not personal_workspace:
        return []
    # Fail-soft like schedules and credits: a broken audit read costs the
    # Recent work card, not the page.
    try:
        events = await activity_db.list_activity_events(
            user_id,
            since=since,
            categories=["FILE", "INTEGRATION", "SCHEDULE"],
            limit=_WORK_EVENT_LIMIT,
            organization_ids=(
                [organization_id]
                if organization_id is not None
                else await personal_org_ids(user_id)
            ),
        )
    except Exception:
        logger.warning(
            "Home could not load work events for user %s", user_id[:_LOG_ID_CHARS]
        )
        return []
    try:
        return await _without_hidden_files(user_id, events)
    except Exception:
        logger.warning(
            "Home could not check work files for user %s", user_id[:_LOG_ID_CHARS]
        )
        # An unchecked file row may be deleted or Otto's own; the rest still show.
        return [event for event in events if event.category != "FILE"]


async def _without_hidden_files(
    user_id: str, events: list[activity_db.ActivityEvent]
) -> list[activity_db.ActivityEvent]:
    """Drop the FILE rows whose file is deleted or is one of Otto's working
    files. The mark is on the file, not on these append-only log rows, so it is
    read through each row's file id."""
    file_ids = [e.object_id for e in events if e.category == "FILE" and e.object_id]
    hidden = await workspace_db.list_hidden_file_ids(user_id, file_ids)
    return [
        event
        for event in events
        if not (event.category == "FILE" and event.object_id in hidden)
    ]


async def _get_session_titles(
    *, user_id: str, session_ids: list[str]
) -> dict[str, str | None]:
    # Recent work links only the chats named here, so a failed read costs the
    # links, never the page.
    try:
        return await chat_db.get_session_titles(user_id, session_ids)
    except Exception:
        logger.warning(
            "Home could not load session titles for user %s", user_id[:_LOG_ID_CHARS]
        )
        return {}


async def _get_credits(*, user_id: str, ctx: RequestContext | None) -> int | None:
    # An org wallet is pooled and MANAGE_BILLING gates it on /credits, so a
    # member without that permission must not read the same figure here.
    # Personal orgs are unaffected: their membership row is always isOwner.
    if ctx and ctx.org_id and not check_org_permission(ctx, OrgAction.MANAGE_BILLING):
        return None
    organization_id = ctx.org_id if ctx else None
    try:
        model = await get_credit_model(user_id, organization_id)
        return await model.get_credits(user_id, organization_id)
    except Exception:
        logger.warning(
            "Home could not load credits for user %s", user_id[:_LOG_ID_CHARS]
        )
        return None
