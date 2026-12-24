"""Poll / wait on / cancel a sub-Otto started by ``run_sub_session``.

Companion to :mod:`run_sub_session`. Operates on the sub's
``ChatSession`` directly — there is no separate registry. Ownership is
re-verified on every call by loading the ChatSession and comparing its
``user_id`` against the authenticated caller.

* **Wait** — subscribe to ``stream_registry`` for the session and drain
  until ``StreamFinish`` / ``StreamError`` (terminal) or the per-call
  cap fires. On terminal, the aggregated :class:`SessionResult` comes
  back in memory — no DB round-trip for the response content.
* **Just check** — ``wait_if_running=0`` skips the subscription. If the
  sub's last assistant message already looks terminal, returns
  ``completed`` with that content.
* **Cancel** — fan out a ``CancelCoPilotEvent`` on the shared cancel
  exchange. Whichever worker is running the sub breaks out of its
  stream and finalises the session as ``failed``.
"""

import json
import logging
import time
from datetime import datetime
from typing import Any

from backend.copilot import stream_registry
from backend.copilot.background_delivery import cancel_background_subtasks
from backend.copilot.background_task import BackgroundChildResult
from backend.copilot.executor.utils import enqueue_cancel_task
from backend.copilot.hidden_rows import visible_to_model
from backend.copilot.legacy_first_turn_memory import without_stored_first_turn_memory
from backend.copilot.markers import is_failure_marker
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_QUEUED,
    ChatMessage,
    ChatSession,
    get_chat_session,
)
from backend.copilot.sdk.session_waiter import (
    SessionOutcome,
    SessionResult,
    wait_for_queued_session,
    wait_for_session_result,
)
from backend.copilot.sdk.stream_accumulator import ToolCallEntry
from backend.copilot.tools.models import WorkspaceFileInfoData
from backend.copilot.turn_queue import cancel_queued_turn, queued_turn_refusal
from backend.data.db_accessors import background_task_db, chat_db, experts_db
from backend.data.tenancy import ResourceAccess

from .base import BaseTool
from .delegated_turn import DelegatedTurn, delegated_turn
from .expert_delegation import delegation_call_id, expert_matches_session_workspace
from .models import (
    DelegatedExpertInfo,
    ErrorResponse,
    SubSessionProgressSnapshot,
    SubSessionStatusResponse,
    ToolResponseBase,
)
from .run_sub_session import (
    MAX_SUB_SESSION_WAIT_SECONDS,
    _sub_session_link,
    apply_delegated_expert,
    list_sub_workspace_files,
    response_from_outcome,
)
from .stopped_sub_session import stopped_response, stopped_while_waiting, was_stopped

logger = logging.getLogger(__name__)

# Cap on how many recent messages we echo back in a progress snapshot.
_PROGRESS_MESSAGE_LIMIT = 5
_PROGRESS_CONTENT_PREVIEW_CHARS = 400


class GetSubSessionResultTool(BaseTool):
    """Wait for, inspect, or cancel a sub-Otto."""

    @property
    def name(self) -> str:
        return "get_sub_session_result"

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "view"

    def additional_resource_accesses(self, **kwargs) -> tuple[ResourceAccess, ...]:
        return ("execute",) if kwargs.get("cancel") else ()

    @property
    def description(self) -> str:
        return (
            "Poll / wait / cancel a child session from run_sub_session. "
            f"Waits up to wait_if_running sec (max {MAX_SUB_SESSION_WAIT_SECONDS}); "
            "cancel=true aborts; include_progress=true returns recent messages "
            "from the still-running sub. Works across turns."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "sub_session_id": {
                    "type": "string",
                    "description": (
                        "The sub's session_id returned by run_sub_session "
                        "(also accepted: sub_autopilot_session_id — same value)."
                    ),
                },
                "wait_if_running": {
                    "type": "integer",
                    "description": (
                        f"Seconds to wait. 0 = just check. Clamped to "
                        f"{MAX_SUB_SESSION_WAIT_SECONDS}."
                    ),
                    "default": 60,
                },
                "cancel": {
                    "type": "boolean",
                    "description": (
                        "Cancel the sub; takes precedence over wait_if_running."
                    ),
                    "default": False,
                },
                "include_progress": {
                    "type": "boolean",
                    "description": (
                        "Populate progress.last_messages when status=running. "
                        "Ignored for a teammate's delegated thread."
                    ),
                    "default": False,
                },
            },
            "required": ["sub_session_id"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        *,
        sub_session_id: str = "",
        wait_if_running: int = 60,
        cancel: bool = False,
        include_progress: bool = False,
        **kwargs,
    ) -> ToolResponseBase:
        inner_session_id = sub_session_id.strip()
        if not inner_session_id:
            return ErrorResponse(
                message="sub_session_id is required",
                session_id=session.session_id,
            ).from_outside()
        if user_id is None:
            return ErrorResponse(
                message="Authentication required",
                session_id=session.session_id,
            ).from_outside()

        # Ownership check on every call — loads the ChatSession and
        # confirms the caller owns it. Returning the same "not found"
        # shape for "doesn't exist" and "belongs to someone else" avoids
        # leaking session existence.
        sub = await get_chat_session(inner_session_id)
        if sub is None or sub.user_id != user_id or not _in_caller_scope(sub, session):
            return ErrorResponse(
                message=(
                    f"No sub-session with id {inner_session_id}. It may have "
                    "never existed or belongs to another user."
                ),
                session_id=session.session_id,
            ).from_outside()

        started_at = time.monotonic()
        delegate = await _delegated_expert_info(user_id, sub, session)
        actor = delegate.name if delegate is not None else "Subtask"
        borrowed = _is_borrowed_thread(sub, session)
        queued = sub.chat_status == CHAT_STATUS_QUEUED

        if cancel:
            if borrowed:
                return ErrorResponse(
                    message=(
                        "That thread belongs to the teammate you delegated "
                        "to, and the user chats in it too — only they can "
                        "stop a turn there. Wait for the result, or say what "
                        "you need instead."
                    ),
                    session_id=session.session_id,
                ).from_outside()
            # Fan out the cancel event. Whichever worker is running the
            # sub will break out of its stream and finalise the session
            # as failed. Return "cancelled" immediately; the sub may
            # still emit a little more output before the worker notices,
            # but the agent doesn't need to wait for that. A queued one has
            # nothing running yet, so it simply leaves the queue.
            await cancel_background_subtasks(user_id, inner_session_id)
            if not (
                queued
                and await cancel_queued_turn(
                    user_id=user_id, session_id=inner_session_id
                )
            ):
                await enqueue_cancel_task(inner_session_id)
            return apply_delegated_expert(
                SubSessionStatusResponse(
                    message=f"{actor} cancellation requested.",
                    session_id=session.session_id,
                    status="cancelled",
                    sub_session_id=inner_session_id,
                    sub_autopilot_session_id=inner_session_id,
                    sub_autopilot_session_link=_sub_session_link(
                        inner_session_id,
                        sub.organization_id,
                        sub.team_id,
                    ),
                    elapsed_seconds=0.0,
                ).from_outside(),
                delegate,
            )

        # If a turn is currently running for this session (stream registry
        # meta shows status=running), we can NOT short-circuit on the
        # persisted last assistant message — that message belongs to a
        # PRIOR turn, and surfacing it here would hand the caller stale
        # data while the new turn is mid-flight (sentry r3105409601).
        # Only short-circuit when there's no active turn AND the last
        # persisted message already looks terminal.
        effective_wait = max(0, min(wait_if_running, MAX_SUB_SESSION_WAIT_SECONDS))
        registry_session = await stream_registry.get_session(inner_session_id)
        turn_in_flight = registry_session is not None and (
            getattr(registry_session, "status", "") == "running"
        )
        terminal_result = None if turn_in_flight else _already_terminal_result(sub)
        refusal = None if turn_in_flight else queued_turn_refusal(sub)
        # A background child is read from its record, not its transcript: its
        # answer comes from the turn recorded when it ended, so a later turn
        # in its chat is never handed back as its result, and until that
        # record exists a partial transcript is not a result either.
        recorded = await background_task_db().background_child_result(
            inner_session_id, user_id
        )
        outcome: SessionOutcome
        result: SessionResult
        stopped: ChatSession | None = None
        waited = False
        # In a teammate's own chat, only the turn this chat asked for.
        asked = (
            delegated_turn(
                sub,
                session.session_id,
                runs_last=_runs_last(registry_session, sub, session),
            )
            if borrowed
            else None
        )
        # The queue holds a turn whose message isn't in the chat yet. It may be
        # this chat's next task, so an earlier answer is not the one to give.
        unseen = asked is not None and queued and sub.messages[-1].role != "user"
        if asked is not None:
            sub = asked.thread_then(sub)
            refusal = _no_answer(asked, sub, actor)
            unseen = unseen and refusal is None
            if refusal is not None or not asked.is_last:
                queued = False
                terminal_result = _already_terminal_result(sub)
            elif not turn_in_flight:
                terminal_result = _already_terminal_result(sub)
        if registry_session is None and _nothing_reached(sub) and asked is None:
            return apply_delegated_expert(
                _nothing_reached_response(
                    sub, inner_session_id, session.session_id, actor
                ),
                delegate,
            )
        if unseen:
            outcome, result = "queued_for_slot", SessionResult(queued=True)
        elif (
            refusal is not None
            and not queued
            and (recorded is None or recorded.outcome != "completed")
        ):
            # A turn refused as it was promoted says why in its chat, a
            # background child's included; its record, which the sweep closes
            # as failed, does not.
            outcome, result = "refused", SessionResult(refusal=refusal)
        elif recorded is not None and recorded.outcome is not None:
            outcome, result = _recorded_result(recorded, actor)
        elif recorded is not None and not queued and not turn_in_flight:
            # Ended without a recorded outcome: recovery records it within
            # seconds, and only that record says whether the work completed.
            outcome, result = "running", SessionResult()
        elif queued:
            waited = True
            outcome, result = await wait_for_queued_session(
                session_id=inner_session_id, user_id=user_id, timeout=effective_wait
            )
        elif terminal_result is not None:
            # A turn that was stopped or failed has no answer to give back.
            stopped = sub if was_stopped(sub) else None
            outcome, result = (
                ("failed", SessionResult())
                if is_failure_marker(sub.messages[-1])
                else ("completed", terminal_result)
            )
        elif effective_wait > 0:
            waited = True
            outcome, result = await wait_for_session_result(
                session_id=inner_session_id,
                user_id=user_id,
                timeout=effective_wait,
            )
        else:
            outcome, result = "running", SessionResult()

        if waited and borrowed and outcome == "completed":
            # The user can go on there meanwhile, so what was streamed can be the
            # answer to them.
            latest = await get_chat_session(inner_session_id)
            asked = latest and delegated_turn(
                latest,
                session.session_id,
                runs_last=_runs_last(
                    await stream_registry.get_session(inner_session_id), latest, session
                ),
            )
            if latest is None:
                outcome, result = "running", SessionResult()
            elif asked is not None:
                sub = asked.thread_then(latest)
                stopped = sub if asked.ended and was_stopped(sub) else None
                outcome, result = _outcome_of(asked, sub, actor)

        elapsed = time.monotonic() - started_at

        # Not for a background child, whose record says how it ended: one that ran
        # out of time can leave the same marker as a stopped one.
        if stopped is None and waited and recorded is None:
            stopped = await stopped_while_waiting(outcome, inner_session_id)
        if stopped is not None:
            return apply_delegated_expert(
                stopped_response(
                    stopped,
                    parent_session_id=session.session_id,
                    actor=actor,
                    borrowed=borrowed,
                    elapsed=elapsed,
                ),
                delegate,
            )

        if outcome == "running" and include_progress and not borrowed:
            # Running + caller wants progress — hand-assemble the response
            # with the progress snapshot attached. response_from_outcome
            # doesn't carry progress, so we build the response here.
            progress = await _build_progress_snapshot(inner_session_id)
            link = _sub_session_link(
                inner_session_id,
                sub.organization_id,
                sub.team_id,
            )
            return apply_delegated_expert(
                SubSessionStatusResponse(
                    message=(
                        f"{actor} still running after {elapsed:.0f}s."
                        f"{f' Watch live at {link}.' if link else ''} "
                        "Call again to keep waiting, or cancel=true to abort."
                    ),
                    session_id=session.session_id,
                    status="running",
                    sub_session_id=inner_session_id,
                    sub_autopilot_session_id=inner_session_id,
                    sub_autopilot_session_link=link,
                    elapsed_seconds=round(elapsed, 2),
                    progress=progress,
                ).from_outside(progress),
                delegate,
            )

        # On completion, read the authoritative workspace-file manifest from the
        # sub's session. This covers the cold-poll / already-terminal path where
        # ``result.tool_calls`` reflects only the last persisted message and so
        # would miss files the sub wrote in earlier turns (SECRT-2377), and a
        # recorded background result as well, within its turn's window: the
        # turn's tool calls name only what ``write_workspace_file`` wrote, not
        # a file another tool saved for the sub, such as a browser screenshot,
        # while a later turn's files stay out of its result.
        workspace_files = (
            await _sub_workspace_files(user_id, inner_session_id, recorded, asked)
            if outcome == "completed"
            else None
        )
        return apply_delegated_expert(
            response_from_outcome(
                outcome=outcome,
                result=result,
                inner_session_id=inner_session_id,
                parent_session_id=session.session_id,
                elapsed=elapsed,
                workspace_files=workspace_files,
                organization_id=sub.organization_id,
                team_id=sub.team_id,
                actor=actor,
            ),
            delegate,
        )


async def _sub_workspace_files(
    user_id: str,
    inner_session_id: str,
    recorded: BackgroundChildResult | None,
    asked: DelegatedTurn | None,
) -> list[WorkspaceFileInfoData] | None:
    """The manifest a completed sub reports: the whole workspace listing for
    a foreground sub, and for a recorded background result the files written
    in its turn's window. A record without a window (its launch row gone)
    lists nothing rather than everything. In a thread the user went on in, the
    files written from the task until then."""
    if asked is not None:
        files: list[WorkspaceFileInfoData] = []
        for first, went_on in asked.stretches:
            since = await _sent_at(inner_session_id, first)
            until = await _sent_at(inner_session_id, went_on)
            if since is None or (until is None and went_on is not None):
                return None
            written = await list_sub_workspace_files(
                user_id, inner_session_id, written_from=since, written_until=until
            )
            if written is None:
                return None
            files += written
        return files
    if recorded is None:
        return await list_sub_workspace_files(user_id, inner_session_id)
    if recorded.written_from is None:
        return []
    return await list_sub_workspace_files(
        user_id,
        inner_session_id,
        written_from=recorded.written_from,
        written_until=recorded.written_until,
    )


async def _sent_at(session_id: str, message: ChatMessage | None) -> datetime | None:
    """When *message* was saved. A cached chat has no time on the messages saved
    since it was cached, so theirs is read from the database."""
    if message is None or message.created_at is not None or message.sequence is None:
        return message.created_at if message is not None else None
    try:
        page = await chat_db().get_chat_messages_paginated(
            session_id,
            limit=1,
            after_sequence=message.sequence,
            before_sequence=message.sequence + 1,
        )
    except Exception:
        logger.warning("Could not read when a message was sent", exc_info=True)
        return None
    return page.messages[0].created_at if page and page.messages else None


def _recorded_result(
    recorded: BackgroundChildResult, actor: str
) -> tuple[SessionOutcome, SessionResult]:
    if recorded.outcome == "completed":
        result = SessionResult()
        result.response_text = recorded.response_text
        result.tool_calls = _tool_call_entries(recorded.tool_calls)
        return "completed", result
    label = "timed out" if recorded.outcome == "timed_out" else recorded.outcome
    return "refused", SessionResult(
        refusal=f"{actor} {label} before it could report a result; its chat holds what it did."
    )


def _runs_last(
    registered: stream_registry.ActiveSession | None,
    thread: ChatSession,
    session: ChatSession,
) -> bool:
    """Whether the last turn in *thread* is the one *session* delegated. A queued
    turn runs after the registered one."""
    return (
        registered is not None
        and thread.chat_status != CHAT_STATUS_QUEUED
        and registered.tool_call_id == delegation_call_id(session.session_id)
    )


def _outcome_of(
    asked: DelegatedTurn, thread_then: ChatSession, actor: str
) -> tuple[SessionOutcome, SessionResult]:
    if refusal := _no_answer(asked, thread_then, actor):
        return "refused", SessionResult(refusal=refusal)
    if not asked.ended:
        return "running", SessionResult()
    last = asked.messages[-1]
    if is_failure_marker(last):
        return "failed", SessionResult()
    return "completed", SessionResult(response_text=last.content or "")


def _no_answer(
    asked: DelegatedTurn, thread_then: ChatSession, actor: str
) -> str | None:
    """Why there is no answer to the task to give, if there is none."""
    if asked.ended:
        # A task cancelled or refused in the queue ends on the note saying so.
        return queued_turn_refusal(thread_then)
    if asked.is_last:
        # Its latest turn has not said anything final yet.
        return None
    if not asked.messages:
        return (
            f"This task is too far back in {actor}'s thread to be read from here, "
            "and what came after it can be the user's own chat. Point them to the "
            "thread, or ask for what you still need."
        )
    return (
        f"The user went on in {actor}'s thread before this task had an answer "
        "there, and what follows can't be told apart from their own chat. Point "
        "them to the thread, or ask for what you still need."
    )


def _nothing_reached(sub: ChatSession) -> bool:
    """An idle thread with no messages and no stream meta: no turn was ever
    dispatched to it, or the dispatch failed at the publish (the meta is
    removed then). A dispatched turn always has meta until it ends, and an
    ended one has messages."""
    return sub.chat_status == CHAT_STATUS_IDLE and not sub.messages


def _nothing_reached_response(
    sub: ChatSession, inner_session_id: str, parent_session_id: str | None, actor: str
) -> SubSessionStatusResponse:
    """Polling a thread nothing reached would otherwise read "running"
    forever. From here a task the broker never got cannot be told from one it
    still holds (a lost confirm, a stopped executor), so it is "unconfirmed"
    at any age and never advice to send again, which could run it twice."""
    return SubSessionStatusResponse(
        message=(
            f"Nothing has reached {actor}'s thread, and from here it can't be "
            "confirmed whether the task was delivered: it may still arrive. "
            "Don't send it again on this basis. Tell the user it may not have "
            "started and point them to the thread."
        ),
        session_id=parent_session_id,
        status="unconfirmed",
        sub_session_id=inner_session_id,
        sub_autopilot_session_id=inner_session_id,
        sub_autopilot_session_link=_sub_session_link(
            inner_session_id, sub.organization_id, sub.team_id
        ),
        elapsed_seconds=0.0,
    ).from_outside()


def _in_caller_scope(sub: ChatSession, session: ChatSession) -> bool:
    """Whether *session* is allowed to poll *sub*.

    Same-scope subs (``run_sub_session``) are readable by their own expert.
    A ``delegate_to_expert`` sub lives in the *target's* scope, so scope
    equality would lock the delegator out of its own delegation; the recorded
    delegating session id is the capability that lets exactly that caller —
    and nobody else — poll across the boundary. A hand-off transfers
    ownership for good (the caller gets no result back), so it grants no
    such capability: only the receiving expert's own scope can read it.

    Subs carry the same provenance, but scope equality stays the first
    test: a same-scope sub is the caller's own assistant, and the
    receiving expert must be able to read a task handed to it. The creator
    restriction that stops a session steering a sub it did not open lives on
    the resume path in ``run_sub_session``, where the prompt is written.
    """
    if (sub.organization_id, sub.team_id) != (
        session.organization_id,
        session.team_id,
    ):
        return False
    if sub.expert_id == session.expert_id:
        return True
    return (
        sub.metadata.handed_off_from_expert_id is None
        and session.session_id is not None
        and sub.metadata.delegated_by_session_id == session.session_id
    )


def _is_borrowed_thread(sub: ChatSession, session: ChatSession) -> bool:
    """Whether *sub* is a teammate's own thread rather than the caller's sub.

    A ``run_sub_session`` sub is private scratch space the caller owns end to
    end. A ``delegate_to_expert`` sub is the *target's* user-visible chat: the
    user can open the returned link and type into it. The delegator is owed
    the answer it asked for, not a live window into that thread or a stop
    button over turns the user started there, so both are refused here.
    """
    return sub.expert_id != session.expert_id


async def _delegated_expert_info(
    user_id: str, sub: ChatSession, session: ChatSession
) -> DelegatedExpertInfo | None:
    """Identity of the teammate running a delegated sub, for the ToolChain card.

    Only cross-scope subs carry one; a same-scope sub is the caller itself and
    renders as a plain Sub-Otto.
    """
    if sub.expert_id is None or sub.expert_id == session.expert_id:
        return None
    try:
        expert = await experts_db().get_expert(
            user_id, sub.expert_id, include_workflows=False
        )
    except Exception as e:
        logger.warning(f"Delegated expert lookup failed for {sub.expert_id}: {e}")
        return None
    if expert is None or not await expert_matches_session_workspace(
        user_id, expert, session
    ):
        return None
    return DelegatedExpertInfo(
        id=expert.id,
        name=expert.name,
        role=expert.role,
        avatar_url=expert.avatar_url,
        color=expert.color,
    )


def _already_terminal_result(sub: ChatSession) -> SessionResult | None:
    """Rebuild the aggregated result from the sub's persisted last turn,
    when the last message is a terminal assistant message.

    Lets ``get_sub_session_result`` short-circuit the subscribe+wait
    when the agent polls well after the sub actually finished (a common
    case when the user pauses and later asks "what's the result?").
    Returns ``None`` if the last message isn't terminal.
    """
    if not sub.messages:
        return None
    last = sub.messages[-1]
    if last.role != "assistant":
        return None
    if not last.content and not last.tool_calls:
        return None
    result = SessionResult()
    result.response_text = last.content or ""
    result.tool_calls = _tool_call_entries(last.tool_calls or [])
    return result


def _tool_call_entries(raw_calls: list[dict[str, Any]]) -> list[ToolCallEntry]:
    """Persisted tool calls are OpenAI-shape dicts; translate to
    ``ToolCallEntry`` so the downstream ``response_from_outcome`` can
    ``.model_dump()`` them uniformly with the live-drain path."""
    entries: list[ToolCallEntry] = []
    for tc in raw_calls:
        fn = tc.get("function") or {}
        entries.append(
            ToolCallEntry(
                tool_call_id=tc.get("id", ""),
                tool_name=fn.get("name") or tc.get("name") or "",
                input=fn.get("arguments") or tc.get("arguments") or tc.get("input"),
                output=tc.get("output"),
                success=tc.get("success"),
            )
        )
    return entries


async def _build_progress_snapshot(
    inner_session_id: str | None,
) -> SubSessionProgressSnapshot | None:
    """Read the sub's ChatSession and return a preview of recent messages.

    The preview goes back to the model, so the sub's first message is read
    without the memory block an older session stored in it.

    Returns ``None`` silently on lookup failure — progress is best-effort;
    missing progress shouldn't abort the normal ``still running`` response.
    """
    if not inner_session_id:
        return None
    try:
        sub = await get_chat_session(inner_session_id)
        if sub is None:
            return None
        messages = without_stored_first_turn_memory(list(sub.messages))
    except Exception as exc:  # best-effort peek
        logger.debug(
            "Progress snapshot unavailable for sub %s: %s",
            inner_session_id,
            exc,
        )
        return None

    tail = visible_to_model(messages)[-_PROGRESS_MESSAGE_LIMIT:]
    previews: list[dict[str, Any]] = []
    for msg in tail:
        content = getattr(msg, "content", "") or ""
        if not isinstance(content, str):
            try:
                content = json.dumps(content, default=str)
            except (TypeError, ValueError):
                content = str(content)
        if len(content) > _PROGRESS_CONTENT_PREVIEW_CHARS:
            content = content[:_PROGRESS_CONTENT_PREVIEW_CHARS] + "…"
        previews.append(
            {
                "role": getattr(msg, "role", "unknown"),
                "content": content,
            }
        )
    return SubSessionProgressSnapshot(
        message_count=len(messages),
        last_messages=previews,
    )
