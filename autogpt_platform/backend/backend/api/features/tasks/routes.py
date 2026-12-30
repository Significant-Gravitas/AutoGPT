"""The tasks API: a chat's tasks, one task with its log, the Home feed, and
what a person does to a task. Every route answers 404 while tasks are off for
the user, before any task is read, and reads and writes only the user's own
tasks: another user's task or chat reads as missing. Each acts in the
workspace the request names, as the chat API does: a task whose chat is in
another organization or team reads as missing too."""

from datetime import UTC, datetime

from autogpt_libs.auth import (
    OrgAction,
    TeamAction,
    get_user_id,
    requires_resource_permission,
    requires_user,
)
from autogpt_libs.auth.models import RequestContext
from fastapi import APIRouter, HTTPException, Security

from backend.api.live_auth import requires_live_resource_permission
from backend.copilot.chats.models import ChatScope
from backend.copilot.chats.sessions import get_owned_chat
from backend.copilot.tasks import starter
from backend.copilot.tasks.gating import tasks_enabled, tasks_group
from backend.data import expert_task_reads, expert_tasks
from backend.data.expert_task_models import ExpertTask
from backend.data.task_email_reach import task_email_reachable
from backend.data.tenancy import ResourceAccess, has_live_resource_access
from backend.util.exceptions import NotFoundError

from . import actions
from .answer import answer_question
from .email_opened import record_email_opened
from .models import (
    ChatTasksResponse,
    HomeFeed,
    NextStepAnswerResponse,
    TaskDetail,
    TaskView,
)
from .next_step import answer_next_step
from .reassign import reassign_task
from .request_models import (
    NextStepAnswer,
    ReassignTaskRequest,
    TaskAnswerRequest,
    TaskEmailOpened,
    TrackChatRequest,
)
from .sources import load_detail, load_home_feed, load_views
from .tracking import tracking_source
from .views import closed_placeholder, closed_quietly

router = APIRouter(
    prefix="/tasks",
    tags=["tasks", "private"],
    dependencies=[Security(requires_user)],
)
_EVENTS_SHOWN = 50
# As the chat API takes them: what a person sees and marks takes view, what
# sends to a chat takes execute, a move to a new chat takes create.
_viewing = requires_resource_permission(
    OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS
)
_sending = requires_resource_permission(
    OrgAction.EXECUTE_RESOURCES, TeamAction.EXECUTE_AGENTS
)
_moving = requires_resource_permission(
    OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS
)


async def tasks_user(user_id: str = Security(get_user_id)) -> str:
    """The caller, once tasks are on for them; 404 otherwise."""
    if not await tasks_enabled(user_id):
        raise HTTPException(status_code=404, detail="Not found")
    return user_id


@router.get("/home", operation_id="get_home_feed")
async def get_home_feed(
    user_id: str = Security(tasks_user),
    # As dev's Home: its "Needs you" rows read the roster, which seeds each
    # expert's credential allow-list the first time (a write), so it holds
    # the scope's locks until it returns.
    ctx: RequestContext = requires_live_resource_permission(
        OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS, hold_until_return=True
    ),
) -> HomeFeed:
    feed = await load_home_feed(user_id, datetime.now(UTC), ctx)
    feed.tasks_group = await tasks_group(user_id)
    return feed


@router.get("/chat/{session_id}", operation_id="list_chat_tasks")
async def list_chat_tasks(
    session_id: str,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(_viewing),
) -> ChatTasksResponse:
    chats = await expert_task_reads.get_task_chats(user_id, [session_id])
    if session_id not in chats:
        raise HTTPException(status_code=404, detail="Chat not found")
    await _chat_here(user_id, session_id, ctx, "view", "Chat not found")
    listed = await expert_tasks.list_chat_tasks(session_id, user_id)
    placeholders = [task.id for task in listed if closed_placeholder(task)]
    reasons = await expert_task_reads.list_status_reasons(user_id, placeholders)
    tasks = [task for task in listed if not closed_quietly(task, reasons)]
    pointers = await _openable(
        user_id, await expert_tasks.list_pointer_tasks(session_id, user_id)
    )
    views = await load_views(user_id, [*tasks, *pointers], ctx.org_id)
    return ChatTasksResponse(
        tasks=views[: len(tasks)],
        pointers=views[len(tasks) :],
        email_reachable=await task_email_reachable(user_id, datetime.now(UTC)),
    )


@router.post("/track", operation_id="track_chat")
async def track_chat(
    request: TrackChatRequest,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(_viewing),
) -> TaskView:
    source = await tracking_source(user_id, request.session_id, request.from_session_id)
    for chat in (request.session_id, source):
        if chat is not None:
            await _chat_here(user_id, chat, ctx, "view", "Chat not found")
    task = await starter.track_chat(
        user_id=user_id, session_id=request.session_id, from_session_id=source
    )
    if task is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return await _view(user_id, task, ctx)


@router.post("/email-opened", operation_id="record_task_email_opened", status_code=204)
async def record_task_email_opened(
    request: TaskEmailOpened, user_id: str = Security(tasks_user)
) -> None:
    """The app was opened from a link in Otto's task email: for analytics
    only, so it answers 204 whatever happens."""
    await record_email_opened(user_id, request)


@router.get("/{task_id}", operation_id="get_task")
async def get_task(
    task_id: str,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(_viewing),
) -> TaskDetail:
    task = await _task_here(user_id, task_id, ctx, "view")
    events = await expert_tasks.list_task_events(task_id, user_id, _EVENTS_SHOWN)
    return await load_detail(user_id, task, events, ctx.org_id)


@router.post("/{task_id}/skip", operation_id="skip_task")
async def skip_task(
    task_id: str,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(_viewing),
) -> TaskView:
    await _task_here(user_id, task_id, ctx, "view")
    return await _view(user_id, await actions.skip_task(user_id, task_id), ctx)


@router.post("/{task_id}/seen", operation_id="mark_task_seen")
async def mark_task_seen(
    task_id: str,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(_viewing),
) -> TaskView:
    await _task_here(user_id, task_id, ctx, "view")
    return await _view(user_id, await actions.mark_task_seen(user_id, task_id), ctx)


@router.post("/{task_id}/stop-tracking", operation_id="stop_tracking_task")
async def stop_tracking_task(
    task_id: str,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(_viewing),
) -> TaskView:
    await _task_here(user_id, task_id, ctx, "view")
    return await _view(user_id, await actions.stop_tracking(user_id, task_id), ctx)


@router.post("/{task_id}/reassign", operation_id="reassign_task")
async def reassign(
    task_id: str,
    request: ReassignTaskRequest,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(_moving),
) -> TaskView:
    await _task_here(user_id, task_id, ctx, "create")
    moved = await reassign_task(user_id, task_id, request.expert_id, ctx)
    return await _view(user_id, moved, ctx)


@router.post("/{task_id}/answer", operation_id="answer_task_question")
async def answer_task_question(
    task_id: str,
    request: TaskAnswerRequest,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(_sending),
) -> TaskView:
    """Answer the task's question with one of the choices it offered: the
    pick goes to the chat as the person's answer."""
    await _task_here(user_id, task_id, ctx, "execute")
    task = await answer_question(
        user_id, task_id, option=request.option, asked_at=request.asked_at, ctx=ctx
    )
    return await _view(user_id, task, ctx)


@router.post("/{task_id}/next-step", operation_id="answer_next_step")
async def next_step(
    task_id: str,
    request: NextStepAnswer,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(_sending),
) -> NextStepAnswerResponse:
    await _task_here(user_id, task_id, ctx, "execute")
    result = await answer_next_step(
        user_id, task_id, accept=request.accept, ctx=ctx, surface=request.surface
    )
    started = [result.task, *([result.next_task] if result.next_task else [])]
    views = await load_views(user_id, started, ctx.org_id)
    return NextStepAnswerResponse(
        task=views[0],
        next_task=views[1] if len(views) > 1 else None,
        routine_id=result.routine_id,
        turn_started=result.turn_started,
    )


async def _view(user_id: str, task: ExpertTask, ctx: RequestContext) -> TaskView:
    return (await load_views(user_id, [task], ctx.org_id))[0]


async def _task_here(
    user_id: str, task_id: str, ctx: RequestContext, access: ResourceAccess
) -> ExpertTask:
    """The user's task, when its chat is in the workspace *ctx* names and
    they may still take *access* there; 404 otherwise."""
    task = await actions.own_task(user_id, task_id)
    await _chat_here(user_id, task.session_id, ctx, access, "Task not found")
    return task


async def _openable(user_id: str, tasks: list[ExpertTask]) -> list[ExpertTask]:
    """The tasks whose chat the user can still open, in its own organization
    and team (``has_live_resource_access``): work handed to an Expert of
    another team stays out of sight once they leave that team."""
    chats = await expert_task_reads.get_task_chats(
        user_id, [task.session_id for task in tasks]
    )
    places = {(chat.organization_id, chat.team_id) for chat in chats.values()}
    open_places = {
        place
        for place in places
        if await has_live_resource_access(user_id, *place, "view")
    }
    return [
        task
        for task in tasks
        if (chat := chats.get(task.session_id)) is not None
        and (chat.organization_id, chat.team_id) in open_places
    ]


async def _chat_here(
    user_id: str,
    session_id: str,
    ctx: RequestContext,
    access: ResourceAccess,
    missing: str,
) -> None:
    """404 with *missing* unless the user's chat is in the workspace *ctx*
    names, the check the chat API makes (``get_owned_chat``)."""
    scope = ChatScope(organization_id=ctx.org_id, team_id=ctx.team_id)
    try:
        await get_owned_chat(session_id, user_id, scope, access)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=missing) from exc
