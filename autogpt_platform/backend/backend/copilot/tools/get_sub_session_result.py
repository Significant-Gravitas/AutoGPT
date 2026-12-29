"""Poll / wait on / cancel a sub-Otto started by ``run_sub_session``.

Companion to :mod:`run_sub_session`. Operates on the sub's
``ChatSession`` directly — there is no separate registry. Ownership is
re-verified on every call by loading the ChatSession and comparing its
``user_id`` against the authenticated caller.

* **Wait** — subscribe to ``stream_registry`` for the session and drain
  until ``StreamFinish`` / ``StreamError`` (terminal) or the per-call
  cap fires. On terminal, the aggregated :class:`SessionResult` comes
  back in memory — no DB round-trip for the response content. In a teammate's
  own chat the saved rows decide instead (``delegated_answer``).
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
from typing import Any

from backend.copilot import stream_registry
from backend.copilot.background_delivery import cancel_background_subtasks
from backend.copilot.background_task import BackgroundChildResult
from backend.copilot.executor.utils import enqueue_cancel_task
from backend.copilot.expert_reach import (
    reaches_chat,
    reaches_expert,
    still_reaches,
)
from backend.copilot.hidden_rows import visible_to_model
from backend.copilot.legacy_first_turn_memory import without_stored_first_turn_memory
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_QUEUED,
    ChatSession,
    get_chat_session,
)
from backend.copilot.sdk.session_waiter import (
    SessionOutcome,
    SessionResult,
    wait_for_queued_session,
    wait_for_session_result,
)
from backend.copilot.stream_registry import ActiveSession
from backend.copilot.tools.models import WorkspaceFileInfoData
from backend.copilot.turn_ending import (
    TurnEnding,
    has_no_answer,
    how_it_ended,
    last_said,
)
from backend.copilot.turn_queue import (
    cancel_queued_turn,
    queued_turn_refusal,
)
from backend.data.db_accessors import background_task_db, experts_db
from backend.data.tenancy import ResourceAccess

from .base import BaseTool
from .delegated_answer import (
    answer_in,
    answer_of_a_poll,
    awaited_task,
    copy_that_tells,
    files_of_the_task,
    has_last_words,
    has_spoken,
    is_approval_card,
    refusal_in,
    tool_call_entries,
)
from .delegated_turn import delegated_turn, task_message, task_name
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
    running_wake_guidance,
)
from .stopped_sub_session import stopped_response, stopped_while_waiting, was_stopped

logger = logging.getLogger(__name__)

# Cap on how many recent messages we echo back in a progress snapshot.
_PROGRESS_MESSAGE_LIMIT = 5
_PROGRESS_CONTENT_PREVIEW_CHARS = 400


def _seconds_to_wait(*waits: Any) -> int:
    """The first of *waits* that reads as a number, kept within the limits, or
    60. A model may send one as text ("25"), or something that is no number."""
    for wait in waits:
        if isinstance(wait, str):
            try:
                wait = float(wait)
            except ValueError:
                continue
        is_number = isinstance(wait, (int, float)) and wait == wait  # not NaN
        if is_number:
            return int(max(0, min(wait, MAX_SUB_SESSION_WAIT_SECONDS)))
    return 60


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
            "cancel=true aborts; include_progress=true adds recent messages."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "sub_session_id": {
                    "type": "string",
                    "description": (
                        "The session_id run_sub_session returned (also accepted: "
                        "sub_autopilot_session_id)."
                    ),
                },
                "task_id": {
                    "type": "string",
                    "description": "From delegate_to_expert: that task only.",
                },
                "wait_if_running": {
                    "type": "integer",
                    "description": (
                        f"Seconds to wait; 0 = just check. Max "
                        f"{MAX_SUB_SESSION_WAIT_SECONDS}."
                    ),
                    "default": 60,
                },
                "cancel": {
                    "type": "boolean",
                    "description": "Cancel it instead.",
                    "default": False,
                },
                "include_progress": {
                    "type": "boolean",
                    "description": (
                        "Fill progress.last_messages while running. Not for a "
                        "teammate's thread."
                    ),
                    "default": False,
                },
                "background_task_id": {
                    "type": "string",
                    "description": "Id from the wake message.",
                },
            },
            "required": ["sub_session_id"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        *,
        sub_session_id: str | None = "",
        sub_autopilot_session_id: str | None = "",
        task_id: str | None = "",
        wait_if_running: int | str | None = None,
        wait_for_result: int | str | None = None,
        cancel: bool = False,
        include_progress: bool = False,
        background_task_id: str | None = "",
        **kwargs,
    ) -> ToolResponseBase:
        # The description accepts the name run_sub_session returns the id under.
        inner_session_id = (sub_session_id or "").strip() or (
            sub_autopilot_session_id or ""
        ).strip()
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
        if (
            sub is None
            or sub.user_id != user_id
            or not await _in_caller_scope(user_id, sub, session)
        ):
            return _no_sub_session(inner_session_id, session)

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

        chat, delegator_id = sub, session.session_id
        background_named = (background_task_id or "").strip() or None
        # A named background task is read from its record, not the thread's tasks.
        named = (
            (task_id or "").strip() or None
            if borrowed and not background_named
            else None
        )

        # If a turn is currently running for this session (stream registry
        # meta shows status=running), we can NOT short-circuit on the
        # persisted last assistant message — that message belongs to a
        # PRIOR turn, and surfacing it here would hand the caller stale
        # data while the new turn is mid-flight (sentry r3105409601).
        # Only short-circuit when there's no active turn AND the last
        # persisted message already looks terminal.
        # The tools that start a sub-session call this argument
        # ``wait_for_result``. A caller reusing that name used to have it
        # swallowed by ``**kwargs``, silently waiting the 60s default instead
        # of the time it asked for.
        effective_wait = _seconds_to_wait(wait_if_running, wait_for_result)
        registry_session = await stream_registry.get_session(inner_session_id)
        turn_in_flight = registry_session is not None and (
            getattr(registry_session, "status", "") == "running"
        )
        if named is not None:
            busy = queued or turn_in_flight
            sub = chat = await copy_that_tells(
                chat,
                inner_session_id,
                delegator_id,
                named,
                busy=busy,
                waits=effective_wait > 0,
            )
            running_since = (
                registry_session.created_at
                if registry_session is not None and turn_in_flight
                else None
            )
            if has_spoken(chat, delegator_id, named, running_since=running_since):
                # What runs or waits there is another task's or the user's.
                queued = turn_in_flight = False
        terminal_result = None if turn_in_flight else _already_terminal_result(sub)
        # For the caller's own subtask.
        ending = _own_ending(sub, registry_session) if not turn_in_flight else None
        refusal = None if turn_in_flight else queued_turn_refusal(sub)
        # A background child is read from its record, not its transcript: its
        # answer comes from the turn recorded when it ended, so a later turn
        # in its chat is never handed back as its result, and until that
        # record exists a partial transcript is not a result either.
        # A task asked for by its delegation name is read from the thread itself.
        recorded = (
            await _background_record(
                inner_session_id, user_id, background_named, session.session_id
            )
            if named is None
            else None
        )
        if isinstance(recorded, ErrorResponse):
            return recorded
        # A settled record is the answer, wherever the thread has gone since.
        reads_thread = borrowed and (recorded is None or recorded.outcome is None)
        outcome: SessionOutcome
        result: SessionResult
        stopped: ChatSession | None = None
        waited = False
        # In a teammate's own chat, only the task this chat gave it.
        asked = delegated_turn(chat, delegator_id, named) if reads_thread else None
        task = task_message(chat, delegator_id, named) if reads_thread else None
        went_on = asked.went_on if asked is not None else None
        if named and task is None and (queued or turn_in_flight):
            # Just given: its message can still be on its way.
            asked = None
        # The queue holds a turn whose message isn't in the chat yet. It may be
        # this chat's next task, so an earlier answer is not the one to give.
        unseen = (
            named is None
            and asked is not None
            and queued
            and sub.messages[-1].role != "user"
        )
        if asked is not None:
            sub, queued = asked.thread_then(sub), False
            terminal_result = _already_terminal_result(sub)
            refusal = refusal_in(chat, delegator_id, actor, named)
        is_over = (
            borrowed
            and not queued
            and (asked is not None or not turn_in_flight)
            and has_last_words(chat, delegator_id, actor, named)
        )
        if registry_session is None and _nothing_reached(sub) and asked is None:
            return apply_delegated_expert(
                _nothing_reached_response(
                    sub, inner_session_id, session.session_id, actor
                ),
                delegate,
            )
        # The task a wait is for: another can be given there before its answer is read.
        awaited = named or task_name(task)
        if unseen:
            outcome, result = "queued_for_slot", SessionResult(queued=True)
        elif (
            refusal is not None
            and not queued
            # A named task's own record says how it ended: a refusal left by
            # a later task in the reused child is not its outcome.
            and (
                recorded is None
                or (background_named is None and recorded.outcome != "completed")
            )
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
            if borrowed and named is None:
                # Without a wait nothing says which task is the one in the queue.
                awaited = (
                    await awaited_task(chat, inner_session_id, delegator_id)
                    if effective_wait > 0
                    else None
                )
            outcome, result = await wait_for_queued_session(
                session_id=inner_session_id, user_id=user_id, timeout=effective_wait
            )
        elif terminal_result is not None and borrowed:
            # The same rule as after a wait. This copy can hold an answer whose
            # save failed; its rows are cut as saved ones are.
            answer = answer_in(chat, delegator_id, actor, named)
            outcome, result, stopped = answer.outcome, answer.result, answer.stopped
        elif not borrowed and ending is not None and has_no_answer(ending):
            # A turn that was stopped or failed has no answer to give back.
            stopped = sub if was_stopped(sub) else None
            outcome, result = "failed", SessionResult()
            # When only the registry says so, the marker of a Stop can be missing in
            # this copy: it is read again, as after a wait.
            waited = not has_no_answer(how_it_ended(sub.messages))
        elif not borrowed and ending == "well" and terminal_result is not None:
            outcome, result = "completed", terminal_result
        elif is_over:
            # It ended on a card or a question, maybe since this copy was loaded: read
            # as after a wait.
            waited = True
            outcome, result = "completed", SessionResult()
        elif effective_wait > 0:
            waited = True
            if borrowed and named is None and turn_in_flight:
                awaited = await awaited_task(chat, inner_session_id, delegator_id)
            outcome, result = await wait_for_session_result(
                session_id=inner_session_id,
                user_id=user_id,
                timeout=effective_wait,
            )
        else:
            outcome, result = "running", SessionResult()

        if waited and borrowed:
            answer = await answer_of_a_poll(
                outcome,
                result,
                inner_session_id,
                delegator_id,
                actor,
                task_id=awaited,
                wait_for_save=effective_wait > 0,
            )
            outcome, result, stopped = answer.outcome, answer.result, answer.stopped
            task, went_on = answer.task, answer.went_on

        # Reading by name can wait too, for a save that runs.
        if (waited or named is not None) and not await still_reaches(
            user_id, inner_session_id, session
        ):
            return _no_sub_session(inner_session_id, session)

        elapsed = time.monotonic() - started_at

        # Not for a background child, whose record says how it ended: one that ran
        # out of time can leave the same marker as a stopped one. Nor for a task in a
        # teammate's chat: a later Stop there is of a turn of the user's.
        if not borrowed and stopped is None and waited and recorded is None:
            stopped = await stopped_while_waiting(outcome, inner_session_id)
        if stopped is not None:
            told = apply_delegated_expert(
                stopped_response(
                    stopped,
                    parent_session_id=session.session_id,
                    actor=actor,
                    borrowed=borrowed,
                    elapsed=elapsed,
                ),
                delegate,
            )
            told.task_id = named or task_name(task)
            told.background_task_id = background_named
            return told

        # The sweep wakes the launching chat, not every chat that polls.
        wakes_chat = (
            recorded is not None and recorded.parent_session_id == session.session_id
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
                        "Pass cancel=true to abort it. "
                        + running_wake_guidance(wakes_chat)
                    ),
                    session_id=session.session_id,
                    status="running",
                    sub_session_id=inner_session_id,
                    sub_autopilot_session_id=inner_session_id,
                    sub_autopilot_session_link=link,
                    elapsed_seconds=round(elapsed, 2),
                    progress=progress,
                    background_task_id=background_named,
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
        workspace_files = None
        if outcome == "completed" and reads_thread:
            workspace_files = await files_of_the_task(
                user_id, inner_session_id, task, went_on, result.tool_calls
            )
        elif outcome == "completed":
            workspace_files = await _sub_workspace_files(
                user_id, inner_session_id, recorded
            )
        told = apply_delegated_expert(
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
                wakes_chat=wakes_chat,
            ),
            delegate,
        )
        # Without a name asked for, only what is known to be this task's.
        told.task_id = named or (task_name(task) if outcome == "completed" else None)
        # The card keeps asking for its own task's status only if the poll
        # names it.
        told.background_task_id = background_named
        return told


async def _background_record(
    inner_session_id: str,
    user_id: str,
    named_task: str | None,
    parent_session_id: str,
) -> BackgroundChildResult | ErrorResponse | None:
    """The background record a poll should read. A named task that is not on
    this child is an error, so a later turn is not returned in its place."""
    recorded = await background_task_db().background_child_result(
        inner_session_id, user_id, named_task
    )
    if named_task and recorded is None:
        return ErrorResponse(
            message="That background task was not found on this sub-session.",
            session_id=parent_session_id,
        ).from_outside()
    return recorded


async def _sub_workspace_files(
    user_id: str,
    inner_session_id: str,
    recorded: BackgroundChildResult | None,
) -> list[WorkspaceFileInfoData] | None:
    """The manifest a completed sub reports: the whole workspace listing for
    a foreground sub, and for a recorded background result the files written
    in its turn's window. A record without a window (its launch row gone)
    lists nothing rather than everything."""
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


def _recorded_result(
    recorded: BackgroundChildResult, actor: str
) -> tuple[SessionOutcome, SessionResult]:
    if recorded.outcome == "completed":
        result = SessionResult()
        result.response_text = recorded.response_text
        result.tool_calls = tool_call_entries(recorded.tool_calls)
        if any(is_approval_card(output) for output in recorded.tool_outputs):
            # Approving runs a later turn, which this record does not cover.
            note = (
                f"{actor} held an action for the user's approval in that chat. "
                "What follows an approval stays there and does not wake this chat."
            )
            result.response_text = "\n\n".join(
                filter(None, [recorded.response_text, note])
            )
        return "completed", result
    label = "timed out" if recorded.outcome == "timed_out" else recorded.outcome
    return "refused", SessionResult(
        refusal=f"{actor} {label} before it could report a result; its chat holds what it did."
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


def _no_sub_session(inner_session_id: str, session: ChatSession) -> ErrorResponse:
    return ErrorResponse(
        message=(
            f"No sub-session with id {inner_session_id}. It may have "
            "never existed or belongs to another user."
        ),
        session_id=session.session_id,
    ).from_outside()


async def _in_caller_scope(
    user_id: str, sub: ChatSession, session: ChatSession
) -> bool:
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
    if sub.organization_id != session.organization_id:
        return False
    # The mark too: it stays on a chat whose team's expert is gone.
    if sub.metadata.team_expert:
        return False
    if (sub.team_id, sub.expert_id) == (session.team_id, session.expert_id):
        return True
    return (
        sub.metadata.handed_off_from_expert_id is None
        and session.session_id is not None
        and sub.metadata.delegated_by_session_id == session.session_id
        # In another team, only while the expert there is still in reach.
        and await reaches_chat(user_id, sub, session)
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
    if expert is None or not await reaches_expert(user_id, expert, session):
        return None
    return DelegatedExpertInfo(
        id=expert.id,
        name=expert.name,
        role=expert.role,
        avatar_url=expert.avatar_url,
        color=expert.color,
    )


def _own_ending(sub: ChatSession, registered: ActiveSession | None) -> TurnEnding:
    """How the last turn of the caller's own subtask *sub* ended, which isn't running.
    Its rows may not say. Then the registry does, for as long as it knows the turn."""
    if not sub.messages:
        return "unknown"
    ending = how_it_ended(sub.messages)
    if ending != "unknown":
        return ending
    if registered is not None:
        return "broke off" if registered.status == "failed" else "well"
    # Nothing is left to wait for. Rows of before the note end on the answer.
    return "well" if last_said(sub.messages) is sub.messages[-1] else "unknown"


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
    last = last_said(sub.messages)
    if last.role != "assistant":
        return None
    if not last.content and not last.tool_calls:
        return None
    result = SessionResult()
    result.response_text = last.content or ""
    result.tool_calls = tool_call_entries(last.tool_calls or [])
    return result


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
