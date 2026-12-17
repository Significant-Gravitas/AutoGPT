"""The tasks API: a chat's tasks, one task with its log, the Home feed, and
what a person does to a task. Every route answers 404 while tasks are off for
the user, before any task is read, and reads and writes only the user's own
tasks: another user's task or chat reads as missing."""

from datetime import UTC, datetime

from autogpt_libs.auth import get_request_context, get_user_id, requires_user
from autogpt_libs.auth.models import RequestContext
from fastapi import APIRouter, HTTPException, Security

from backend.copilot.tasks import starter
from backend.copilot.tasks.gating import tasks_enabled, tasks_group
from backend.data import expert_task_reads, expert_tasks
from backend.data.expert_task_models import ExpertTask
from backend.data.task_email_reach import task_email_reachable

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


async def tasks_user(user_id: str = Security(get_user_id)) -> str:
    """The caller, once tasks are on for them; 404 otherwise."""
    if not await tasks_enabled(user_id):
        raise HTTPException(status_code=404, detail="Not found")
    return user_id


@router.get("/home", operation_id="get_home_feed")
async def get_home_feed(
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(get_request_context),
) -> HomeFeed:
    feed = await load_home_feed(user_id, datetime.now(UTC), ctx)
    feed.tasks_group = await tasks_group(user_id)
    return feed


@router.get("/chat/{session_id}", operation_id="list_chat_tasks")
async def list_chat_tasks(
    session_id: str, user_id: str = Security(tasks_user)
) -> ChatTasksResponse:
    chats = await expert_task_reads.get_task_chats(user_id, [session_id])
    if session_id not in chats:
        raise HTTPException(status_code=404, detail="Chat not found")
    listed = await expert_tasks.list_chat_tasks(session_id, user_id)
    placeholders = [task.id for task in listed if closed_placeholder(task)]
    reasons = await expert_task_reads.list_status_reasons(user_id, placeholders)
    tasks = [task for task in listed if not closed_quietly(task, reasons)]
    pointers = await expert_tasks.list_pointer_tasks(session_id, user_id)
    views = await load_views(user_id, [*tasks, *pointers])
    return ChatTasksResponse(
        tasks=views[: len(tasks)],
        pointers=views[len(tasks) :],
        email_reachable=await task_email_reachable(user_id, datetime.now(UTC)),
    )


@router.post("/track", operation_id="track_chat")
async def track_chat(
    request: TrackChatRequest, user_id: str = Security(tasks_user)
) -> TaskView:
    source = await tracking_source(user_id, request.session_id, request.from_session_id)
    task = await starter.track_chat(
        user_id=user_id, session_id=request.session_id, from_session_id=source
    )
    if task is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return await _view(user_id, task)


@router.post("/email-opened", operation_id="record_task_email_opened", status_code=204)
async def record_task_email_opened(
    request: TaskEmailOpened, user_id: str = Security(tasks_user)
) -> None:
    """The app was opened from a link in Otto's task email: for analytics
    only, so it answers 204 whatever happens."""
    await record_email_opened(user_id, request)


@router.get("/{task_id}", operation_id="get_task")
async def get_task(task_id: str, user_id: str = Security(tasks_user)) -> TaskDetail:
    task = await actions.own_task(user_id, task_id)
    events = await expert_tasks.list_task_events(task_id, user_id, _EVENTS_SHOWN)
    return await load_detail(user_id, task, events)


@router.post("/{task_id}/skip", operation_id="skip_task")
async def skip_task(task_id: str, user_id: str = Security(tasks_user)) -> TaskView:
    return await _view(user_id, await actions.skip_task(user_id, task_id))


@router.post("/{task_id}/seen", operation_id="mark_task_seen")
async def mark_task_seen(task_id: str, user_id: str = Security(tasks_user)) -> TaskView:
    return await _view(user_id, await actions.mark_task_seen(user_id, task_id))


@router.post("/{task_id}/stop-tracking", operation_id="stop_tracking_task")
async def stop_tracking_task(
    task_id: str, user_id: str = Security(tasks_user)
) -> TaskView:
    return await _view(user_id, await actions.stop_tracking(user_id, task_id))


@router.post("/{task_id}/reassign", operation_id="reassign_task")
async def reassign(
    task_id: str,
    request: ReassignTaskRequest,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(get_request_context),
) -> TaskView:
    moved = await reassign_task(user_id, task_id, request.expert_id, ctx)
    return await _view(user_id, moved)


@router.post("/{task_id}/answer", operation_id="answer_task_question")
async def answer_task_question(
    task_id: str,
    request: TaskAnswerRequest,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(get_request_context),
) -> TaskView:
    """Answer the task's question with one of the choices it offered: the
    pick goes to the chat as the person's answer."""
    task = await answer_question(
        user_id, task_id, option=request.option, asked_at=request.asked_at, ctx=ctx
    )
    return await _view(user_id, task)


@router.post("/{task_id}/next-step", operation_id="answer_next_step")
async def next_step(
    task_id: str,
    request: NextStepAnswer,
    user_id: str = Security(tasks_user),
    ctx: RequestContext = Security(get_request_context),
) -> NextStepAnswerResponse:
    result = await answer_next_step(
        user_id, task_id, accept=request.accept, ctx=ctx, surface=request.surface
    )
    started = [result.task, *([result.next_task] if result.next_task else [])]
    views = await load_views(user_id, started)
    return NextStepAnswerResponse(
        task=views[0],
        next_task=views[1] if len(views) > 1 else None,
        routine_id=result.routine_id,
        turn_started=result.turn_started,
    )


async def _view(user_id: str, task: ExpertTask) -> TaskView:
    return (await load_views(user_id, [task]))[0]
