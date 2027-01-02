"""Start a sub-Otto conversation via the copilot_executor queue.

Mirror-image of ``run_agent`` + ``view_agent_output`` for copilot turns:

1. The tool creates (or validates ownership of) an inner ``ChatSession``
   and calls :func:`run_copilot_turn_via_queue` — the shared primitive
   that creates the stream-registry session meta, enqueues a
   ``CoPilotExecutionEntry``, and waits on the Redis stream until the
   terminal event arrives or the cap fires.
2. Any available ``copilot_executor`` worker claims the job, runs
   the SDK stream to completion, and publishes the final
   ``StreamFinish`` event on the session's Redis stream.
3. If the terminal event arrives in the wait window, the aggregated
   :class:`SessionResult` (response text, tool calls, usage) comes back
   in memory — no DB round-trip. Otherwise the tool returns
   ``status="running"`` + the sub's ``session_id`` and the agent polls
   via :mod:`get_sub_session_result`.

Compared to the prior in-process ``asyncio.Task`` implementation this
gives us deploy/crash resilience, natural load balancing across
workers, and a uniform conversation model — a sub is just another
copilot turn routed through the same queue and event bus as every
other turn.
"""

import json
import logging
import time
from datetime import datetime
from typing import Any

from backend.copilot.active_turns import spawn_limit_message
from backend.copilot.background_subtasks import start_background_subtask
from backend.copilot.budget_signal import build_spawn_state_note
from backend.copilot.constants import MAX_TOOL_WAIT_SECONDS
from backend.copilot.context import get_current_permissions, get_workspace_manager
from backend.copilot.gate import child_autopilot_mode
from backend.copilot.local_child_session import (
    RUNTIME_MISMATCH,
    LocalRuntimeUnavailable,
    child_runtime,
    missing_folders_note,
    same_runtime,
)
from backend.copilot.model import (
    ChatSession,
    create_chat_session,
    delete_chat_session,
    get_chat_session,
)
from backend.copilot.sdk.session_waiter import (
    SessionOutcome,
    SessionResult,
    run_copilot_turn_via_queue,
)
from backend.copilot.sdk.stream_accumulator import ToolCallEntry
from backend.copilot.tree import SpawnRequest, TreeRefusal
from backend.data.tenancy import ResourceAccess
from backend.data.workspace_internal import (
    USER_UPLOAD_METADATA,
    is_internal_workspace_file,
)
from backend.util.tenancy_urls import copilot_path

from .base import BaseTool
from .expert_delegation import sent_from_metadata
from .models import (
    DelegatedExpertInfo,
    ErrorResponse,
    SubSessionStatusResponse,
    ToolResponseBase,
    WorkspaceFileInfoData,
)
from .render_ui import without_render_ui
from .stopped_sub_session import stopped_response, stopped_while_waiting
from .workspace_files import AGENT_CREATED_METADATA

logger = logging.getLogger(__name__)


# Max wait for a single run_sub_session / get_sub_session_result call.
# Shared with every other long-running tool so the stream idle timeout's
# 2x headroom holds uniformly.
MAX_SUB_SESSION_WAIT_SECONDS = MAX_TOOL_WAIT_SECONDS

# Cap on how many sub-written files we enumerate in a completed response's
# manifest. Bounds context size; a sub producing more than this is pathological.
_WORKSPACE_FILE_MANIFEST_LIMIT = 50


class RunSubSessionTool(BaseTool):
    """Delegate a task to a fresh sub-Otto via the copilot_executor queue."""

    @property
    def name(self) -> str:
        return "run_sub_session"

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
            "Run a durable subtask. Foreground waits; "
            "poll tool:get_sub_session_result if still running."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Task to run.",
                    "title": "Task",
                },
                "system_context": {
                    "type": "string",
                    "description": "Context prepended to prompt.",
                    "default": "",
                    "title": "Background",
                },
                "sub_autopilot_session_id": {
                    "type": "string",
                    "description": (
                        "Prior subtask to continue/queue; empty = new. "
                        "Reuse for related work."
                    ),
                    "default": "",
                    "title": "Continues",
                    "entity": "chat_session",
                },
                "wait_for_result": {
                    "type": "integer",
                    "description": (
                        "Inline wait in seconds; 0 returns immediately. "
                        f"Max {MAX_SUB_SESSION_WAIT_SECONDS}."
                    ),
                    "default": 60,
                    "title": "Waits up to",
                    "format": "seconds",
                },
                "background": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "Only if the user asks for background work: a fresh subtask "
                        "runs on its own and this chat is woken to carry on when it "
                        "finishes. Returns immediately; no polling."
                    ),
                    "title": "Run in background",
                },
            },
            "required": ["prompt"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        *,
        prompt: str = "",
        system_context: str = "",
        sub_autopilot_session_id: str = "",
        wait_for_result: int = 60,
        background: bool = False,
        **kwargs,
    ) -> ToolResponseBase:
        if not prompt.strip():
            return ErrorResponse(
                message="prompt is required",
                session_id=session.session_id,
            ).from_outside()
        if user_id is None:
            return ErrorResponse(
                message="Authentication required",
                session_id=session.session_id,
            ).from_outside()

        if background:
            if sub_autopilot_session_id.strip():
                return ErrorResponse(
                    message="Background subtasks must start a fresh conversation."
                )
            background_prompt = (
                f"{system_context.strip()}\n\n{prompt}"
                if system_context.strip()
                else prompt
            )
            try:
                task = await start_background_subtask(
                    user_id, session, background_prompt
                )
            except TreeRefusal as refused:
                return ErrorResponse(message=refused.message).from_outside()
            return SubSessionStatusResponse(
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
                    task.child_session_id, session.organization_id, session.team_id
                ),
                background_task_id=task.id,
                message=(
                    "Subtask accepted in the background. You can finish this reply now; "
                    "when it finishes, you are woken in this chat to carry on with its "
                    "result. Use the subtask's Stop control to cancel it. No polling "
                    "is needed."
                    + await missing_folders_note(
                        user_id, session, task.child_session_id
                    )
                ),
            ).from_outside()

        # Resolve the sub's ChatSession id — either resume an owned one or
        # create a fresh session that inherits the parent's dry_run so a
        # sub spawned inside a dry-run conversation doesn't silently
        # escalate to a live run.
        sub_session_param = sub_autopilot_session_id.strip()
        if sub_session_param:
            owned = await get_chat_session(sub_session_param)
            if owned is None or owned.user_id != user_id:
                return ErrorResponse(
                    message=(
                        f"sub_autopilot_session_id {sub_session_param} is not "
                        "a session you own. Leave empty to start a fresh sub, "
                        "or pass a session_id returned by a previous "
                        "run_sub_session call of yours."
                    ),
                    session_id=session.session_id,
                ).from_outside()
            if (
                owned.organization_id,
                owned.team_id,
                owned.expert_id,
            ) != (
                session.organization_id,
                session.team_id,
                session.expert_id,
            ):
                return ErrorResponse(
                    message=(
                        f"sub_autopilot_session_id {sub_session_param} is not "
                        "in the current memory scope. Leave empty to start a "
                        "fresh sub for this assistant."
                    ),
                    session_id=session.session_id,
                ).from_outside()
            # Only the session that opened a sub may steer it: same scope is
            # not enough, or any sibling — or the sub itself — could queue a
            # prompt into it under its envelope rather than their own.
            #
            # Subs created before this tool started recording provenance have
            # ``None`` here and cannot satisfy the check. Refusing them would
            # strand every in-flight sub at deploy, so they fall back to the
            # scope + origin rules that governed them when they were made —
            # the group is closed (nothing new joins it) and ages out with the
            # 6h turn lifetime.
            if (
                owned.metadata.delegated_by_session_id is not None
                and owned.metadata.delegated_by_session_id != session.session_id
            ):
                return ErrorResponse(
                    message=(
                        f"sub_autopilot_session_id {sub_session_param} was not "
                        "started by this session. Leave empty to start a fresh "
                        "sub."
                    ),
                    session_id=session.session_id,
                ).from_outside()
            # Subs are created as automations below, so only a sub may be
            # resumed as one. Otherwise this tool would run a model-authored
            # prompt inside an interactive session the caller happens to own,
            # under an origin the staffing guard lets through.
            #
            # Positively `interactive` only, never "not automation": a session
            # persisted before `origin` existed reads back as None, and any
            # sub started before this deploy holds one of those. Refusing them
            # would break live sub-sessions to close a hole they never opened
            # — the staffing guard is where an unknown origin fails closed
            # instead. Same call as `blocks/autopilot.py` on resume.
            if owned.metadata.origin == "interactive":
                return ErrorResponse(
                    message=(
                        f"sub_autopilot_session_id {sub_session_param} was "
                        "started by a person, not by a previous run_sub_session "
                        "call. Leave empty to start a fresh sub for this "
                        "session."
                    ),
                    session_id=session.session_id,
                ).from_outside()
            if (
                owned.metadata.llm_auth_provider != session.metadata.llm_auth_provider
                or owned.metadata.llm_credential_id
                != session.metadata.llm_credential_id
            ):
                return ErrorResponse(
                    message="codex_session_route_mismatch",
                    session_id=session.session_id,
                ).from_outside()
            if not await same_runtime(user_id, session, owned):
                return ErrorResponse(
                    message=RUNTIME_MISMATCH,
                    session_id=session.session_id,
                ).from_outside()
            inner_session_id = sub_session_param
            opened_here = False
        else:
            try:
                new_session = await _create_sub_session(user_id, session)
            except LocalRuntimeUnavailable as unavailable:
                return ErrorResponse(
                    message=str(unavailable), session_id=session.session_id
                ).from_outside()
            inner_session_id = new_session.session_id
            opened_here = True

        effective_prompt = prompt
        if system_context.strip():
            effective_prompt = f"[System Context: {system_context.strip()}]\n\n{prompt}"

        cap = max(0, min(wait_for_result, MAX_SUB_SESSION_WAIT_SECONDS))
        started_at = time.monotonic()
        outcome, result = await run_copilot_turn_via_queue(
            session_id=inner_session_id,
            user_id=user_id,
            message=effective_prompt,
            timeout=cap,
            # The parent keeps only the sub's final text, cards included, and
            # a resumed sub may predate ``text_only_result``.
            permissions=without_render_ui(get_current_permissions()),
            tool_call_id=(f"sub:{session.session_id}" if session.session_id else "sub"),
            tool_name="run_sub_session",
            # An isolate shares its spawner's memory namespace, so it must not
            # write to it; depth bounds how far it may spawn onward.
            spawn=SpawnRequest(may_spawn=True, shares_memory=True),
            allow_queue=False,
            message_metadata=sent_from_metadata(session),
        )
        elapsed = time.monotonic() - started_at
        discarded = opened_here and await discard_unused_sub_session(
            inner_session_id, user_id, outcome
        )
        workspace_files = (
            await list_sub_workspace_files(user_id, inner_session_id)
            if outcome == "completed"
            else None
        )
        stopped = await stopped_while_waiting(outcome, inner_session_id)
        outcome_response = (
            stopped_response(
                stopped,
                parent_session_id=session.session_id,
                actor="Subtask",
                borrowed=False,
                elapsed=elapsed,
            )
            if stopped is not None
            else response_from_outcome(
                outcome=outcome,
                result=result,
                inner_session_id=inner_session_id,
                parent_session_id=session.session_id,
                elapsed=elapsed,
                workspace_files=workspace_files,
                organization_id=session.organization_id,
                team_id=session.team_id,
            )
        )
        outcome_response.message += await build_spawn_state_note()
        if discarded:
            # The row is gone, so its id and link would send the model to poll
            # a sub-session that no longer exists. Keep the reason, drop the
            # handles — the same shape handoff_to_expert returns on refusal.
            return ErrorResponse(
                message=outcome_response.message, session_id=session.session_id
            ).from_outside()
        outcome_response.message += await missing_folders_note(
            user_id, session, inner_session_id
        )
        return outcome_response


async def _create_sub_session(user_id: str, session: ChatSession) -> ChatSession:
    """Open a fresh sub where *session* runs: on its computer and in its
    folder when it is a Local PC chat. Raises ``LocalRuntimeUnavailable`` when
    that can't be done; a sub never lands in the cloud instead."""
    async with child_runtime(user_id, session) as runtime:
        return await create_chat_session(
            user_id,
            dry_run=session.dry_run,
            organization_id=session.organization_id,
            team_id=session.team_id,
            llm_auth_provider=session.metadata.llm_auth_provider,
            llm_credential_id=session.metadata.llm_credential_id,
            expert_id=session.expert_id,
            # Provenance doubles as the resume capability above and as
            # the poll capability in get_sub_session_result. It also makes
            # subs visible to ``chain_refusal``'s walk, which is intended:
            # a sub hop spends delegation budget like any other hop (both
            # bounds refuse the same 4th hop), and a sub delegating back
            # to its own parent expert is seen as the loop it is.
            delegated_by_expert_id=session.expert_id,
            delegated_by_session_id=session.session_id,
            # A sub is machine-driven whatever opened it: its prompt is
            # written by the parent model, not typed by the user, and no
            # tool restriction applies to it. Inheriting an "interactive"
            # origin would put the staffing tools one hop away from the
            # gate that refuses them directly.
            origin="automation",
            # The parent receives only the sub's final text.
            text_only_result=True,
            for_workflow=session.metadata.for_workflow,
            # It starts in the mode the parent's gate enforces.
            inherited_autopilot_mode=child_autopilot_mode(session, None),
            **runtime.create_args,
        )


def apply_delegated_expert(
    response: SubSessionStatusResponse,
    expert: DelegatedExpertInfo | None,
) -> SubSessionStatusResponse:
    """Attach delegated expert metadata without rewriting the response text."""
    if expert is None:
        return response
    return response.model_copy(update={"expert": expert})


def _sub_session_link(
    inner_session_id: str | None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> str | None:
    """Build the CoPilot UI URL for a sub-Otto session.

    Kept in one place so the format stays consistent across the
    running/completed/error paths, and so the frontend only has one
    contract to honour.
    """
    if not inner_session_id:
        return None
    return copilot_path(inner_session_id, organization_id, team_id)


async def list_sub_workspace_files(
    user_id: str,
    inner_session_id: str,
    *,
    written_from: datetime | None = None,
    written_until: datetime | None = None,
    among: set[str] | None = None,
) -> list[WorkspaceFileInfoData] | None:
    """Authoritative manifest of the persistent files a sub wrote, read from
    the sub's session workspace. ``written_from`` and ``written_until``
    restrict the query to the files written in that window, ahead of the
    manifest limit: a recorded background result lists the files of its own
    turn, so a later turn's never join it, nor crowd it out.

    A sub may deliver its real output by writing workspace files and only
    summarising in its final message (SECRT-2377). This queries the sub's
    session for ``agent-created`` files directly, so it captures writes from
    *any* turn — including ones absent from the current turn's tool-call log
    (e.g. the cold-poll / already-terminal path in ``get_sub_session_result``).

    The ``origin=agent-created`` filter means only files the sub persisted via
    ``write_workspace_file`` are listed — transient working-directory artefacts
    (e.g. a ``git clone`` the sub inspects but never persists) are not workspace
    files and never appear here, and neither do the sub's own working files
    (its build scratchpad). What a block saves has no such mark: a
    caller that knows which files are the sub's lists those *among* them, all but
    the user's uploads. When the sub persists more than
    ``_WORKSPACE_FILE_MANIFEST_LIMIT`` files, the most recently written ones win
    (the listing is ordered ``createdAt`` descending).

    Returns ``None`` on lookup failure so callers can fall back to mining the
    tool-call log; an empty list means the sub genuinely wrote nothing.
    """
    if among is not None and not among:
        return []
    try:
        manager = await get_workspace_manager(user_id, inner_session_id)
        files = await manager.list_files(
            limit=_WORKSPACE_FILE_MANIFEST_LIMIT,
            metadata_equals=AGENT_CREATED_METADATA if among is None else None,
            metadata_not_equals=None if among is None else USER_UPLOAD_METADATA,
            file_ids=None if among is None else sorted(among),
            include_internal=False,
            created_after=written_from,
            created_before=written_until,
        )
    except Exception:
        logger.warning(
            f"Failed to list workspace files for sub {inner_session_id[:12]}",
            exc_info=True,
        )
        return None
    return [
        WorkspaceFileInfoData(
            file_id=f.id,
            name=f.name,
            path=f.path,
            mime_type=f.mime_type,
            size_bytes=f.size_bytes,
        )
        for f in files
    ]


def _workspace_files_from_tool_calls(
    tool_calls: list[ToolCallEntry],
) -> list[WorkspaceFileInfoData]:
    """Mine the files a sub wrote from its tool-call log — the cheap fallback
    when the authoritative workspace listing is unavailable.

    ``write_workspace_file`` outputs already carry the fully session-qualified
    ``path`` (the workspace manager resolves it on write), so it is directly
    usable with ``read_workspace_file``. The output is an opaque
    ``WorkspaceWriteResponse`` payload — a JSON string on the live-drain path,
    a dict on the persisted-replay path — so we parse defensively and skip
    anything that doesn't carry the fields we need.
    """
    files: list[WorkspaceFileInfoData] = []
    seen_ids: set[str] = set()
    for tc in tool_calls:
        if tc.tool_name != "write_workspace_file" or tc.success is False:
            continue
        payload = _as_payload(tc.output)
        if payload is None:
            continue
        file_id = payload.get("file_id")
        path = payload.get("path")
        if not file_id or not path or file_id in seen_ids:
            continue
        seen_ids.add(file_id)
        name = payload.get("name") or path.rsplit("/", 1)[-1]
        # The log does not carry the mark, but this tool's writes are marked by
        # name and path alone, so the same rule gives the same answer.
        if is_internal_workspace_file(
            name=name, path=path, metadata=AGENT_CREATED_METADATA
        ):
            continue
        files.append(
            WorkspaceFileInfoData(
                file_id=file_id,
                name=name,
                path=path,
                mime_type=payload.get("mime_type") or "",
                size_bytes=_coerce_size_bytes(payload.get("size_bytes")),
            )
        )
    return files


def _coerce_size_bytes(raw: Any) -> int:
    """Coerce a mined ``size_bytes`` to a non-negative int — the payload is
    untrusted (JSON parsed from the tool log), so a missing, malformed, or
    negative value must not surface as invalid size data."""
    try:
        return max(0, int(raw or 0))
    except (TypeError, ValueError):
        return 0


def _as_payload(output: Any) -> dict[str, Any] | None:
    """Coerce a tool-call ``output`` (JSON string or dict) into a dict, or
    ``None`` when it isn't a usable object."""
    if isinstance(output, dict):
        return output
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
        except (json.JSONDecodeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


# Outcomes meaning the turn never reached the sub's session, so the row we
# opened for it holds nothing. Notably NOT ``failed``: there the turn ran and
# errored, and its thread is the only record of that.
_NOTHING_QUEUED: frozenset[SessionOutcome] = frozenset(
    {"refused", "rejected_concurrent_turn_cap"}
)


async def discard_unused_sub_session(
    session_id: str, user_id: str, outcome: SessionOutcome
) -> bool:
    """Drop a thread opened for a turn that was then refused, reporting
    whether it is gone.

    A tree refusal or the concurrent-turn cap rejects the turn after the
    session row exists, leaving an empty conversation the user can open from
    their history. Callers use the return value to withhold the sub-session
    handles, which would otherwise point at a row that no longer exists.
    Best-effort by contract: a failed cleanup must not turn a refusal into an
    error, so it reports False and the handles stay valid.
    """
    if outcome not in _NOTHING_QUEUED:
        return False
    try:
        await delete_chat_session(session_id, user_id)
    except Exception:
        logger.warning(
            "Failed to clean up unused sub-session %s", session_id, exc_info=True
        )
        return False
    return True


def running_wake_guidance(wakes_chat: bool) -> str:
    """What a still-running poll tells the model about being woken."""
    if wakes_chat:
        # A background subtask reports back on its own once
        # this chat is idle, so polling is optional.
        return (
            "It runs in the background and this chat is woken "
            "when it finishes, so you can end your turn; poll "
            "with tool:get_sub_session_result only if you need "
            "it sooner."
        )
    return (
        "Nothing wakes this chat when it finishes, so keep "
        "polling with tool:get_sub_session_result "
        f"(wait_if_running up to {MAX_SUB_SESSION_WAIT_SECONDS}; "
        "include_progress=true shows progress). If you have to "
        "end your turn first, tell the user you'll report the "
        "result here when they next write, and read it then. "
        "Never send them to another chat to get it."
    )


def response_from_outcome(
    *,
    outcome: SessionOutcome,
    result: SessionResult,
    inner_session_id: str,
    parent_session_id: str | None,
    elapsed: float,
    workspace_files: list[WorkspaceFileInfoData] | None = None,
    actor: str = "Subtask",
    wakes_chat: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> SubSessionStatusResponse:
    """Translate a ``(SessionOutcome, SessionResult)`` tuple into the
    ``SubSessionStatusResponse`` contract the LLM sees.

    ``actor`` names who ran the turn in the human-readable message — the
    default ``"Subtask"`` for a same-scope sub, or the delegate's name
    when the caller already knows it (e.g. ``delegate_to_expert``), so the
    message is built correctly once instead of via a post-hoc string
    substitution against this function's own wording.

    ``completed`` surfaces the aggregated response text, plus a manifest of
    any workspace files the sub wrote (SECRT-2377). Pass ``workspace_files``
    to supply the authoritative listing from the sub's session; when omitted,
    the files are mined from ``result.tool_calls`` as a fallback.
    ``failed`` returns the error marker with the same handles.
    ``running`` returns just the polling handles so the agent can resume.
    ``queued`` means the target session already had a turn in flight; the
    message was appended to its pending buffer and will be processed by
    the existing turn on its next drain.
    """
    link = _sub_session_link(inner_session_id, organization_id, team_id)
    if outcome == "queued":
        return SubSessionStatusResponse(
            message=(
                f"Target session already had a turn in flight; the message "
                f"was queued ({result.pending_buffer_length} now pending) and "
                "will be processed by the existing turn on its next drain. "
                f"Call tool:get_sub_session_result to poll progress"
                f"{f' or watch live at {link}' if link else ''}."
            ),
            session_id=parent_session_id,
            status="queued",
            sub_session_id=inner_session_id,
            sub_autopilot_session_id=inner_session_id,
            sub_autopilot_session_link=link,
            elapsed_seconds=round(elapsed, 2),
        ).from_outside()

    if outcome == "queued_for_slot":
        return SubSessionStatusResponse(
            message=(
                f"{actor} is queued: the user's task slots for sub-work are all "
                "taken, and it starts on its own when one frees. Call "
                "tool:get_sub_session_result to wait for it or check on it"
                f"{f', or watch at {link}' if link else ''}."
            ),
            session_id=parent_session_id,
            status="queued",
            sub_session_id=inner_session_id,
            sub_autopilot_session_id=inner_session_id,
            sub_autopilot_session_link=link,
            elapsed_seconds=round(elapsed, 2),
        ).from_outside()

    if outcome == "running":
        return SubSessionStatusResponse(
            message=(
                f"{actor} is still running after {elapsed:.0f}s."
                f"{f' Watch live at {link}.' if link else ''} "
                + running_wake_guidance(wakes_chat)
            ),
            session_id=parent_session_id,
            status="running",
            sub_session_id=inner_session_id,
            sub_autopilot_session_id=inner_session_id,
            sub_autopilot_session_link=link,
            elapsed_seconds=round(elapsed, 2),
        ).from_outside()

    if outcome == "refused":
        # There is no answer to give: the turn never started, or what it wrote
        # can't be handed over. The refusal says why.
        return SubSessionStatusResponse(
            message=result.refusal or f"{actor} could not start this task.",
            session_id=parent_session_id,
            status="error",
            sub_session_id=inner_session_id,
            sub_autopilot_session_id=inner_session_id,
            sub_autopilot_session_link=link,
            elapsed_seconds=round(elapsed, 2),
        ).from_outside()

    if outcome == "rejected_concurrent_turn_cap":
        # No sub-session record / transcript exists yet — the per-user
        # concurrent-turn cap rejected before ``create_session`` ran.
        # Render the actionable message instead of a "see transcript"
        # pointer to nothing.
        return SubSessionStatusResponse(
            message=spawn_limit_message(),
            session_id=parent_session_id,
            status="error",
            sub_session_id=inner_session_id,
            sub_autopilot_session_id=inner_session_id,
            sub_autopilot_session_link=link,
            elapsed_seconds=round(elapsed, 2),
        ).from_outside()

    if outcome == "failed":
        return SubSessionStatusResponse(
            message=f"{actor} failed. See the sub's transcript for details.",
            session_id=parent_session_id,
            status="error",
            sub_session_id=inner_session_id,
            sub_autopilot_session_id=inner_session_id,
            sub_autopilot_session_link=link,
            elapsed_seconds=round(elapsed, 2),
        ).from_outside()

    # completed — prefer the authoritative listing supplied by the caller;
    # fall back to mining the tool-call log when it's unavailable.
    if workspace_files is None:
        workspace_files = _workspace_files_from_tool_calls(result.tool_calls)
    message = f"{actor} completed.{f' View at {link}.' if link else ''}"
    if workspace_files:
        # The sub may have put its real output in files and only summarised in
        # `response`. Flag the files explicitly so the parent reads them rather
        # than treating the run as empty (SECRT-2377).
        message += (
            f" It wrote {len(workspace_files)} workspace file(s); read them via "
            "read_workspace_file(path=<read_path>) — see sub_workspace_files."
        )
    return SubSessionStatusResponse(
        message=message,
        session_id=parent_session_id,
        status="completed",
        sub_session_id=inner_session_id,
        sub_autopilot_session_id=inner_session_id,
        sub_autopilot_session_link=link,
        response=result.response_text,
        sub_tool_call_count=len(result.tool_calls),
        sub_workspace_files=workspace_files or None,
        elapsed_seconds=round(elapsed, 2),
    ).from_outside(result.response_text, workspace_files)
