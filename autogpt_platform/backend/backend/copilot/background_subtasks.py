"""Accept a bounded background subtask without waiting for its model work."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from backend.copilot.active_turns import get_inflight_turn_limit
from backend.copilot.background_task import (
    BackgroundChildScope,
    BackgroundContext,
    BackgroundTask,
    operation_id,
    task_metadata,
)
from backend.copilot.context import (
    get_current_envelope,
    get_current_permissions,
    get_current_turn_id,
)
from backend.copilot.credential_selection import (
    CredentialPin,
    selected_credentials,
    turn_credential_pins,
)
from backend.copilot.gate import child_autopilot_mode
from backend.copilot.llm_attribution import is_turn_impersonated
from backend.copilot.model import (
    ChatSession,
    _get_session_lock,
    create_chat_session,
    delete_chat_session,
    invalidate_session_cache,
)
from backend.copilot.org_cost_context import capture_org_cost_context
from backend.copilot.permissions import ALL_TOOL_NAMES, CopilotPermissions
from backend.copilot.tool_call_context import current_tool_call_id
from backend.copilot.tree import (
    SpawnRequest,
    TreeRefusal,
    TurnEnvelope,
    admit_turn,
    derive_child_envelope,
    release_turn,
)
from backend.copilot.turn_queue import count_inflight_turns, dispatch_next_for_user
from backend.data.db_accessors import background_task_db
from backend.util.feature_flag import Flag, is_feature_enabled

logger = logging.getLogger(__name__)

RESULT_TOOL = "get_sub_session_result"


async def _inherited_credential_pins(
    parent_session_id: str, *, delegated: bool
) -> dict[str, CredentialPin]:
    """Credentials the child turn inherits from its parent.

    A delegated teammate thread keeps its own account choices, so it inherits
    none. A parent-scope subtask gets the parent's selections plus the running
    turn's pins.
    """
    if delegated:
        return {}
    return {
        key: CredentialPin(id=value)
        for key, value in (await selected_credentials(parent_session_id)).items()
    } | dict(turn_credential_pins())


async def start_background_subtask(
    user_id: str,
    parent: ChatSession,
    prompt: str,
    *,
    open_delegated_child: Callable[[], Awaitable[ChatSession]] | None = None,
    discard_child_on_failure: bool = True,
    message_metadata: dict[str, Any] | None = None,
) -> BackgroundTask:
    """Accept *prompt* as a background child of *parent* and return its record.

    By default the child is a fresh chat in the parent's own scope.
    ``open_delegated_child`` hands the work to a teammate instead: it returns
    the teammate's thread (opened, or an earlier one resumed) and the child is
    then recorded in that thread's scope, with the teammate's own memory and
    spawn rights, while the finished work still wakes the parent.
    ``discard_child_on_failure`` is False for a thread that existed before.
    """
    if not await is_feature_enabled(Flag.COPILOT_BACKGROUND_SUBTASKS, user_id):
        raise TreeRefusal("Background subtasks are not enabled for this account.")
    envelope, call_id, turn_id = (
        get_current_envelope(),
        current_tool_call_id(),
        get_current_turn_id(),
    )
    if envelope is None or not call_id or not turn_id:
        raise TreeRefusal(
            "This subtask's limits could not be preserved. Start it again."
        )
    permissions = get_current_permissions()
    if not _can_read_result(envelope, permissions):
        raise TreeRefusal(
            f"This turn may not call {RESULT_TOOL}, so background work could not "
            "report back here. Run the subtask in the foreground instead."
        )
    task_id = operation_id(f"{parent.session_id}:{turn_id}", call_id)
    existing = await background_task_db().get_background_task(task_id, user_id)
    if existing:
        return existing
    if await count_inflight_turns(user_id) >= get_inflight_turn_limit():
        raise TreeRefusal(
            "Too many tasks are running or queued. Try again when one finishes."
        )
    child_envelope = derive_child_envelope(
        envelope,
        SpawnRequest(may_spawn=True, shares_memory=open_delegated_child is None),
        spawner_permissions=permissions,
    )
    await admit_turn(child_envelope, user_id=user_id, org_id=parent.organization_id)
    child: ChatSession | None = None
    try:
        if open_delegated_child is not None:
            child = await open_delegated_child()
            if child.user_id != user_id or child.expert_id == parent.expert_id:
                raise TreeRefusal("That teammate's thread could not be used.")
        else:
            child = await _open_own_child(user_id, parent)
        task = BackgroundTask(
            id=task_id,
            user_id=user_id,
            parent_session_id=parent.session_id,
            child_session_id=child.session_id,
            launch_turn_id=turn_id,
            child_turn_id=operation_id(task_id, "child"),
            deadline=child_envelope.deadline_at,
            context=BackgroundContext(
                envelope=envelope,
                child_envelope=child_envelope,
                permissions=permissions,
                cost_context=await capture_org_cost_context(
                    user_id, parent.organization_id
                ),
                organization_id=parent.organization_id,
                team_id=parent.team_id,
                expert_id=parent.expert_id,
                llm_auth_provider=parent.metadata.llm_auth_provider,
                llm_credential_id=parent.metadata.llm_credential_id,
                credential_pins=await _inherited_credential_pins(
                    parent.session_id, delegated=open_delegated_child is not None
                ),
                impersonated=is_turn_impersonated(),
                child_scope=(
                    BackgroundChildScope(
                        organization_id=child.organization_id,
                        team_id=child.team_id,
                        expert_id=child.expert_id,
                    )
                    if open_delegated_child is not None
                    else None
                ),
            ),
        )
        async with _get_session_lock(child.session_id) as locked:
            if not locked:
                raise RuntimeError("Could not queue this subtask. Try again.")
            await background_task_db().create_background_task(
                task,
                prompt,
                {
                    **(message_metadata or {}),
                    **task_metadata(task, "child", child_envelope),
                },
            )
    except BaseException as error:
        # An ambiguous commit is recovered from its durable operation identity.
        committed = await asyncio.shield(
            background_task_db().get_background_task(task_id, user_id)
        )
        if committed is None or (
            child and committed.child_session_id != child.session_id
        ):
            await release_turn(child_envelope)
            if child and discard_child_on_failure:
                await delete_chat_session(child.session_id, user_id)
        if committed is not None:
            if isinstance(error, asyncio.CancelledError):
                await asyncio.shield(
                    background_task_db().cancel_background_tasks(
                        user_id, parent.session_id, turn_id
                    )
                )
            else:
                return committed
        raise
    await invalidate_session_cache(child.session_id)
    try:
        await dispatch_next_for_user(user_id)
    except Exception:
        logger.exception(f"Background subtask {task.id} awaits dispatcher recovery")
    return task


async def _open_own_child(user_id: str, parent: ChatSession) -> ChatSession:
    """A fresh chat in the parent's own scope."""
    return await create_chat_session(
        user_id=user_id,
        dry_run=parent.dry_run,
        organization_id=parent.organization_id,
        team_id=parent.team_id,
        expert_id=parent.expert_id,
        origin="automation",
        # The parent receives only the child's final text.
        text_only_result=True,
        delegated_by_session_id=parent.session_id,
        delegated_by_expert_id=parent.expert_id,
        llm_auth_provider=parent.metadata.llm_auth_provider,
        llm_credential_id=parent.metadata.llm_credential_id,
        # It starts in the mode the parent's gate enforces, as a foreground
        # subtask does, so Ask First still asks for what the child calls.
        inherited_autopilot_mode=child_autopilot_mode(parent, None),
    )


def _can_read_result(
    envelope: TurnEnvelope, permissions: CopilotPermissions | None
) -> bool:
    """The continuation runs under the launching turn's allow-list and reads
    the subtask's result through the result tool, so a list that leaves that
    tool out cannot take background work: it is refused at launch rather than
    stranding the result."""
    if not envelope.permits(RESULT_TOOL):
        return False
    return permissions is None or RESULT_TOOL in permissions.effective_allowed_tools(
        ALL_TOOL_NAMES
    )
