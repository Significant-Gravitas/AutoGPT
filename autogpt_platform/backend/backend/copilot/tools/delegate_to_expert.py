"""Hand a task to a *different* hired expert on the user's team.

``run_sub_session`` spawns a sub that is always the caller's own scope — same
expert identity, same memory namespace, same budget. That makes it a context
isolator, not a hand-off: an expert cannot ask a teammate with different
skills, workflows, or integrations to do a piece of work.

This tool closes that gap. It creates a sub ``ChatSession`` bound to the
*target* expert and runs one turn on the same ``copilot_executor`` queue that
backs every other copilot turn, so the delegated work:

- speaks and acts as the target expert (``<expert_identity>`` is rebuilt from
  the target's Soul by the normal per-turn path),
- reads and writes the *target's* memory namespace
  (the session's ``expert_id`` selects its ``MemoryScope``),
- attributes the agent runs it starts to the *target's* weekly budget (only
  graph executions accrue weekly spend; the delegated conversation's own LLM
  cost does not), which is why a paused/archived teammate is refused here,
- inherits the caller's ``dry_run`` and LLM routing, and can only ever narrow
  the caller's tool permissions (``merged_with_parent``).

Provenance lives in the sub's session metadata rather than a new column:
``delegated_by_expert_id`` records who asked, and ``delegated_by_session_id``
doubles as the poll capability — ``get_sub_session_result`` accepts an
out-of-scope sub only when it names the caller's session there. Walking that
same chain upwards bounds how far a task may be passed on and catches an
expert handing work back to one already waiting on it
(:func:`expert_delegation.chain_refusal`, shared with ``handoff_to_expert``).
"""

import logging
import time
import uuid
from typing import Any

from backend.api.features.experts.models import Expert
from backend.copilot.active_turns import spawn_limit_message
from backend.copilot.background_subtasks import start_background_subtask
from backend.copilot.budget_signal import build_spawn_state_note
from backend.copilot.context import get_current_envelope, get_current_permissions
from backend.copilot.expert_reach import reaches_expert, still_reaches
from backend.copilot.gate import child_autopilot_mode
from backend.copilot.model import (
    ChatSession,
    child_session_origin,
    create_chat_session,
    delete_chat_session,
    get_chat_session,
)
from backend.copilot.sdk.session_waiter import (
    SessionResult,
    TurnNotDispatched,
    run_copilot_turn_via_queue,
)
from backend.copilot.tree import TREE_KEY, SpawnRequest, TreeRefusal
from backend.data.db_accessors import experts_db
from backend.data.tenancy import ResourceAccess

from .base import BaseTool
from .delegated_answer import SavedAnswer, answer_after_waiting, files_of_the_task
from .expert_delegation import (
    DELEGATED_TASK_KEY,
    chain_refusal,
    delegation_call_id,
    handles,
    is_card_retry,
    is_first_task,
    resolve_target_expert,
    safe_caller_name,
    sent_from_metadata,
    unconfirmed_send,
    unknown_target_message,
)
from .models import (
    DelegatedExpertInfo,
    ErrorResponse,
    SubSessionStatusResponse,
    ToolResponseBase,
)
from .run_sub_session import (
    MAX_SUB_SESSION_WAIT_SECONDS,
    _sub_session_link,
    apply_delegated_expert,
    discard_unused_sub_session,
    response_from_outcome,
)
from .stopped_sub_session import stopped_response

logger = logging.getLogger(__name__)


class DelegateToExpertTool(BaseTool):
    """Delegate a task to another hired expert and wait for their answer."""

    @property
    def name(self) -> str:
        return "delegate_to_expert"

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "create"

    def additional_resource_accesses(self, **kwargs) -> tuple[ResourceAccess, ...]:
        return ("execute",)

    @property
    def description(self) -> str:
        return (
            "Hand a task to a DIFFERENT expert on the user's team. "
            "They answer in their own voice, memory, and budget. "
            "run_sub_session isolates your own work. "
            f"Waits up to wait_for_result sec (max {MAX_SUB_SESSION_WAIT_SECONDS}); "
            "if not done, returns status=running + sub_session_id + task_id; "
            "poll tool:get_sub_session_result. "
            "background=true only if the user asked; this chat is woken."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "expert_id": {
                    "type": "string",
                    "description": (
                        "Teammate to delegate to: their expert id from "
                        "<team_context>, or their exact name if you don't "
                        "have the id. Must not be you."
                    ),
                    "entity": "expert_or_name",
                },
                "prompt": {
                    "type": "string",
                    "description": (
                        "The task, written for the teammate. Include the "
                        "context they need — they cannot see this "
                        "conversation."
                    ),
                    "title": "Task",
                },
                "system_context": {
                    "type": "string",
                    "description": "Optional context prepended to the prompt.",
                    "default": "",
                    "title": "Background",
                },
                "delegated_session_id": {
                    "type": "string",
                    "description": (
                        "Continue a prior delegation to this teammate; empty = new."
                    ),
                    "default": "",
                    "title": "Continues",
                    "entity": "chat_session",
                },
                "wait_for_result": {
                    "type": "integer",
                    "description": (
                        "Seconds to wait inline. 0 = return immediately. "
                        f"Clamped to {MAX_SUB_SESSION_WAIT_SECONDS}."
                    ),
                    "default": 60,
                    "title": "Waits up to",
                    "format": "seconds",
                },
                "background": {
                    "type": "boolean",
                    "description": ("Only if the user asks."),
                    "default": False,
                    "title": "Run in background",
                },
            },
            "required": ["expert_id", "prompt"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        *,
        expert_id: str = "",
        prompt: str = "",
        system_context: str = "",
        delegated_session_id: str = "",
        wait_for_result: int = 60,
        background: bool = False,
        **kwargs,
    ) -> ToolResponseBase:
        target_id = expert_id.strip()
        if not target_id:
            return self._error("expert_id is required", session)
        if not prompt.strip():
            return self._error("prompt is required", session)
        if user_id is None:
            return self._error("Authentication required", session)
        if target_id == session.expert_id:
            return self._error(
                "You are that expert — do the work yourself, or use "
                "run_sub_session to isolate it in a fresh context.",
                session,
            )

        target = await self._load_delegate_target(user_id, target_id, session)
        if isinstance(target, ErrorResponse):
            return target
        if target.id == session.expert_id:
            # A name reference can resolve back to the caller even though the
            # raw-id self check above passed.
            return self._error(
                "You are that expert — do the work yourself, or use "
                "run_sub_session to isolate it in a fresh context.",
                session,
            )

        refusal = await chain_refusal(user_id, session, target)
        if refusal is not None:
            return self._error(refusal, session)

        if background:
            return await start_background_delegation(
                user_id=user_id,
                session=session,
                target=target,
                prompt=prompt,
                system_context=system_context,
                delegated_session_id=delegated_session_id.strip(),
            )
        return await start_delegation(
            user_id=user_id,
            session=session,
            target=target,
            prompt=prompt,
            system_context=system_context,
            delegated_session_id=delegated_session_id.strip(),
            wait_for_result=wait_for_result,
        )

    def _error(self, message: str, session: ChatSession) -> ErrorResponse:
        return _error(message, session)

    async def _load_delegate_target(
        self, user_id: str, target_id: str, session: ChatSession
    ) -> Expert | ErrorResponse:
        """Resolve the teammate, refusing anyone who can't safely take work."""
        try:
            target = await resolve_target_expert(user_id, target_id, session)
        except Exception as e:
            logger.warning(f"Delegate target lookup failed for {target_id}: {e}")
            return self._error(
                "Could not reach that expert right now. Try again.", session
            )
        if target is None or target.is_archived:
            return self._error(
                await unknown_target_message(
                    user_id, target_id, session.expert_id, session
                ),
                session,
            )
        if not await reaches_expert(user_id, target, session):
            return self._error(
                f"No active expert with id {target_id} you can work with here. Pick one "
                "of the teammates listed in your team context.",
                session,
            )
        if (paused := paused_refusal(target)) is not None:
            return self._error(paused, session)
        return target


def paused_refusal(target: Expert) -> str | None:
    """Why a paused teammate can't take delegated work, or ``None``.

    Shared with ``hire_handoff``: re-hiring a template returns the existing
    hire unchanged, so a "new" hire can be one the budget guardrail paused.
    """
    if target.schedules_paused_at is None:
        return None
    return (
        f"{target.name} is paused (budget guardrail or archive) and "
        "cannot take delegated work until the user resumes them."
    )


async def start_delegation(
    *,
    user_id: str,
    session: ChatSession,
    target: Expert,
    prompt: str,
    system_context: str = "",
    delegated_session_id: str = "",
    wait_for_result: int = 60,
) -> ToolResponseBase:
    """Run *prompt* as *target* in a thread delegated from *session*.

    The part of ``delegate_to_expert`` after its checks. The caller has
    already resolved *target* and cleared ``chain_refusal``.
    """
    # Only the hire card's own hand-off introduces a new expert. Its Try again
    # arrives here through Otto; any other delegation just starts the work.
    # Read before the thread opens: once it exists, every expert has a chat.
    first_task = (
        not delegated_session_id
        and is_card_retry(session, target.name)
        and await is_first_task(user_id, target.id)
    )
    inner_session_id = await _resolve_session(
        user_id=user_id,
        session=session,
        target=target,
        delegated_session_id=delegated_session_id,
    )
    if isinstance(inner_session_id, ErrorResponse):
        return inner_session_id
    return await run_delegated_turn(
        user_id=user_id,
        session=session,
        target=target,
        inner_session_id=inner_session_id,
        prompt=prompt,
        system_context=system_context,
        opened_here=not delegated_session_id,
        wait_for_result=wait_for_result,
        first_task=first_task,
    )


async def start_background_delegation(
    *,
    user_id: str,
    session: ChatSession,
    target: Expert,
    prompt: str,
    system_context: str = "",
    delegated_session_id: str = "",
) -> ToolResponseBase:
    """Queue *prompt* for *target* and return at once; the finished work wakes
    *session* to carry on with the result.

    Like ``start_delegation`` it runs as the teammate, in their thread and
    memory, with the same provenance and mode; unlike it, nothing here waits
    on the turn. The caller has already resolved *target* and cleared
    ``chain_refusal``.
    """
    first_task = (
        not delegated_session_id
        and is_card_retry(session, target.name)
        and await is_first_task(user_id, target.id)
    )
    resumed: str | None = None
    if delegated_session_id:
        resolved = await _resolve_session(
            user_id=user_id,
            session=session,
            target=target,
            delegated_session_id=delegated_session_id,
        )
        if isinstance(resolved, ErrorResponse):
            return resolved
        resumed = resolved
    caller = await _caller_name(user_id, session.expert_id, session)

    async def open_thread() -> ChatSession:
        thread_id = resumed or await open_delegation_thread(user_id, session, target)
        try:
            thread = await get_chat_session(thread_id)
        except BaseException:
            if resumed is None:
                await _discard_thread(thread_id, user_id)
            raise
        if thread is None:
            if resumed is None:
                await _discard_thread(thread_id, user_id)
            raise TreeRefusal(f"The thread with {target.name} could not be opened.")
        return thread

    try:
        task = await start_background_subtask(
            user_id,
            session,
            _handoff_message(caller, system_context, prompt, first_task=first_task),
            open_delegated_child=open_thread,
            # A thread that already existed holds earlier work to keep.
            discard_child_on_failure=resumed is None,
            message_metadata=sent_from_metadata(session, caller),
        )
    except TreeRefusal as refused:
        return _error(refused.message, session)
    except ValueError as error:
        if "already has work in progress" in str(error):
            return _error(
                f"{target.name}'s thread already has work in progress. "
                "Wait for it to finish, or start a fresh thread.",
                session,
            )
        raise
    return apply_delegated_expert(
        SubSessionStatusResponse(
            session_id=session.session_id,
            status=(
                "queued"
                if task.outcome is None
                else (
                    "completed"
                    if task.outcome == "completed"
                    else "cancelled" if task.outcome == "cancelled" else "error"
                )
            ),
            sub_session_id=task.child_session_id,
            sub_autopilot_session_id=task.child_session_id,
            sub_autopilot_session_link=_sub_session_link(
                task.child_session_id, target.organization_id, target.team_id
            ),
            background_task_id=task.id,
            message=(
                f"{target.name} has the task in the background. You can finish "
                "this reply now; when they finish, you are woken in this chat to "
                "carry on with their result. No polling is needed."
            ),
        ).from_outside(),
        DelegatedExpertInfo(
            id=target.id,
            name=target.name,
            role=target.role,
            avatar_url=target.avatar_url,
            color=target.color,
        ),
    )


async def run_delegated_turn(
    *,
    user_id: str,
    session: ChatSession,
    target: Expert,
    inner_session_id: str,
    prompt: str,
    system_context: str = "",
    opened_here: bool,
    wait_for_result: int,
    first_task: bool = False,
    task_id: str | None = None,
) -> ToolResponseBase:
    """Queue *prompt* on a delegation thread and report what happened. *task_id* names
    the task for whoever asks for it later. A send that may have gone out is reported as
    ``unconfirmed``.

    Shared with ``hire_handoff``, which opens the thread itself first
    (``open_delegation_thread``) so it always knows where a task went, so a
    task handed to a new hire runs exactly like any other delegation: same
    provenance, permissions, mode and result contract. ``opened_here``
    drops a thread this call opened when its turn never reached it
    (``TurnNotDispatched`` is re-raised after). ``first_task`` marks the
    expert's first turn ever, in any chat (see ``_FIRST_TASK_NOTE``).
    """
    task_id = task_id or str(uuid.uuid4())
    started_at = time.monotonic()
    try:
        try:
            caller = await _caller_name(user_id, session.expert_id, session)
            message = _handoff_message(
                caller, system_context, prompt, first_task=first_task
            )
            timeout = max(0, min(wait_for_result, MAX_SUB_SESSION_WAIT_SECONDS))
            permissions = get_current_permissions()
            # The task's turn joins this turn's tree.
            envelope = get_current_envelope()
            message_metadata = {
                **sent_from_metadata(session, caller, spawn="delegate"),
                DELEGATED_TASK_KEY: task_id,
                **({TREE_KEY: envelope.tree_id} if envelope is not None else {}),
            }
        except Exception as e:
            raise TurnNotDispatched(f"The task could not be prepared: {e}") from e
        outcome, result = await run_copilot_turn_via_queue(
            session_id=inner_session_id,
            user_id=user_id,
            message=message,
            timeout=timeout,
            permissions=permissions,
            tool_call_id=(
                delegation_call_id(session.session_id)
                if session.session_id
                else "delegate"
            ),
            tool_name="delegate_to_expert",
            # A teammate keeps their own teammates; depth still bounds the chain.
            spawn=SpawnRequest(may_spawn=True),
            allow_queue=False,
            message_metadata=message_metadata,
        )
    except TurnNotDispatched:
        # Nothing reached the queue, so a thread opened for this task is
        # empty. Any other error, or a cancellation (which can land inside
        # the publish), may have left the task in it, so the thread stays.
        if opened_here:
            await _discard_thread(inner_session_id, user_id)
        raise
    except Exception:
        logger.exception("Whether a delegated task was sent is unconfirmed")
        return _unconfirmed(session, target, inner_session_id, task_id)
    elapsed = time.monotonic() - started_at
    discarded = opened_here and await discard_unused_sub_session(
        inner_session_id, user_id, outcome
    )
    if discarded:
        # The thread is gone; handing back its id would send the model to
        # poll a delegation that no longer exists.
        return _error(
            (
                spawn_limit_message()
                if outcome == "rejected_concurrent_turn_cap"
                else result.refusal or f"{target.name} could not start this task."
            ),
            session,
        )
    workspace_files = None
    try:
        answer = await answer_after_waiting(
            outcome,
            result,
            inner_session_id,
            session.session_id,
            target.name,
            task_id=task_id,
        )
        if outcome == "completed" and not await still_reaches(
            user_id, inner_session_id, session
        ):
            return _error(
                f"{target.name} finished, but this chat can't read the answer any "
                "more. The user finds it in their chat with the expert, if they can "
                "still open that.",
                session,
            )
        if answer.outcome == "completed":
            workspace_files = await files_of_the_task(
                user_id,
                inner_session_id,
                answer.task,
                answer.went_on,
                answer.result.tool_calls,
            )
    except Exception:
        logger.exception("Could not read what a delegated task came to")
        asks = handles(inner_session_id, task_id)
        told = (
            f"The task was sent, but {target.name}'s answer couldn't be read from "
            f"here. Ask for it with tool:get_sub_session_result {asks}. If it still "
            "can't be read, give the user the link to the thread, where they can see it."
        )
        answer = SavedAnswer(outcome="refused", result=SessionResult(refusal=told))
    delegated = (
        stopped_response(
            answer.stopped,
            parent_session_id=session.session_id,
            actor=target.name,
            borrowed=True,
            elapsed=elapsed,
        )
        if answer.stopped is not None
        else response_from_outcome(
            outcome=answer.outcome,
            result=answer.result,
            inner_session_id=inner_session_id,
            parent_session_id=session.session_id,
            elapsed=elapsed,
            workspace_files=workspace_files,
            actor=target.name,
            organization_id=target.organization_id,
            team_id=target.team_id,
        )
    )
    delegated.task_id = task_id
    delegated.message += await _spawn_note()
    return _of_target(delegated, target)


def _unconfirmed(
    session: ChatSession, target: Expert, inner_session_id: str, task_id: str
) -> SubSessionStatusResponse:
    return _of_target(
        SubSessionStatusResponse(
            message=unconfirmed_send(
                "The task", target.name, handles(inner_session_id, task_id)
            ),
            session_id=session.session_id,
            status="unconfirmed",
            sub_session_id=inner_session_id,
            sub_autopilot_session_id=inner_session_id,
            sub_autopilot_session_link=_sub_session_link(
                inner_session_id, target.organization_id, target.team_id
            ),
            task_id=task_id,
        ).from_outside(),
        target,
    )


def _of_target(
    delegated: SubSessionStatusResponse, target: Expert
) -> SubSessionStatusResponse:
    return apply_delegated_expert(
        delegated,
        DelegatedExpertInfo(
            id=target.id,
            name=target.name,
            role=target.role,
            avatar_url=target.avatar_url,
            color=target.color,
        ),
    )


async def _spawn_note() -> str:
    """The tree's state for the result, or nothing: it is read after the task
    is queued, so failing here must not report that task as failed."""
    try:
        return await build_spawn_state_note()
    except Exception:
        logger.warning("Could not read the spawn state note", exc_info=True)
        return ""


async def _discard_thread(inner_session_id: str, user_id: str) -> None:
    """Remove a delegation thread nothing was sent to. Best-effort, like
    ``discard_unused_sub_session``: an empty thread is the lesser harm."""
    try:
        await delete_chat_session(inner_session_id, user_id)
    except Exception:
        logger.warning("Failed to remove an unused delegation thread", exc_info=True)


def _error(message: str, session: ChatSession) -> ErrorResponse:
    return ErrorResponse(message=message, session_id=session.session_id).from_outside()


async def _resolve_session(
    *,
    user_id: str,
    session: ChatSession,
    target: Expert,
    delegated_session_id: str,
) -> str | ErrorResponse:
    """Reuse a prior delegation thread with this teammate, or open one.

    Resuming is restricted to threads this session itself delegated, so a
    session can never read or steer another scope's conversation by
    guessing an id.
    """
    if not delegated_session_id:
        return await open_delegation_thread(user_id, session, target)

    prior = await get_chat_session(delegated_session_id)
    if (
        prior is None
        or prior.user_id != user_id
        # A thread with an expert is in the expert's place, not this chat's.
        or (prior.organization_id, prior.team_id)
        != (target.organization_id, target.team_id)
        or prior.expert_id != target.id
        or prior.metadata.delegated_by_session_id != session.session_id
        or prior.metadata.handed_off_from_expert_id is not None
    ):
        return _error(
            f"delegated_session_id {delegated_session_id} is not a "
            f"delegation you started with {target.name}. Leave it empty "
            "to open a fresh one.",
            session,
        )
    if (
        prior.metadata.llm_auth_provider != session.metadata.llm_auth_provider
        or prior.metadata.llm_credential_id != session.metadata.llm_credential_id
    ):
        return _error(
            f"That delegation thread with {target.name} runs on a "
            "different model connection than this chat does, so it "
            "cannot be resumed from here. Leave delegated_session_id "
            "empty to open a fresh one.",
            session,
        )
    return delegated_session_id


async def open_delegation_thread(
    user_id: str, session: ChatSession, target: Expert
) -> str:
    """Open a fresh thread for *target*, delegated from *session*."""
    new_session = await create_chat_session(
        user_id,
        dry_run=session.dry_run,
        organization_id=session.organization_id,
        team_id=session.team_id,
        llm_auth_provider=session.metadata.llm_auth_provider,
        llm_credential_id=session.metadata.llm_credential_id,
        expert_id=target.id,
        delegated_by_expert_id=session.expert_id,
        delegated_by_session_id=session.session_id,
        origin=child_session_origin(session.metadata),
        for_workflow=session.metadata.for_workflow,
        # Decided here, from the expert row already in hand, so the
        # thread cannot pick up a looser default written in between.
        inherited_autopilot_mode=child_autopilot_mode(session, target.autopilot_mode),
    )
    return new_session.session_id


async def _caller_name(
    user_id: str, caller_expert_id: str | None, session: ChatSession
) -> str:
    """Who to introduce the hand-off as. Plain sessions are Otto."""
    if caller_expert_id is None:
        return "Otto"
    try:
        caller = await experts_db().get_expert(
            user_id, caller_expert_id, include_workflows=False
        )
    except Exception as e:
        logger.warning(f"Delegating expert lookup failed: {e}")
        return "a teammate"
    if caller is None or not await reaches_expert(user_id, caller, session):
        return "a teammate"
    return caller.name


# An expert's first task from the hire card is also the user's first look at
# them, so they open with a one-line hello and then do the work in the same
# reply. Only the card's hand-off (and its Try again) adds this; a task from a
# teammate or a routine just starts.
_FIRST_TASK_NOTE = (
    "[This is your first task since joining the team, and the user reads this "
    "thread: open with one line introducing yourself to them, then do the "
    "task.]"
)


def _handoff_message(
    caller: str, system_context: str, prompt: str, *, first_task: bool = False
) -> str:
    """Frame the task so the teammate knows a colleague — not the user — asked.

    Without this the delegated prompt reads as the user speaking, and the
    teammate would address them directly and ask follow-up questions nobody
    is there to answer.
    """
    name = safe_caller_name(caller)
    preamble = (
        f"[Delegated task from {name}, a teammate on this user's team — not "
        "the user. They cannot see your thread, so report the outcome in your "
        "final message. If the task needs something only the user can "
        "provide, say what is missing instead of guessing.]"
    )
    if first_task:
        preamble += f"\n\n{_FIRST_TASK_NOTE}"
    if system_context.strip():
        preamble += f"\n\n[Context: {system_context.strip()}]"
    return f"{preamble}\n\n{prompt}"
