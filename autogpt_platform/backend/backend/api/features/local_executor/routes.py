"""Authenticated HTTP routes for the Local PC executor."""

from __future__ import annotations

import asyncio
import logging
from typing import Annotated, NoReturn

from autogpt_libs import auth
from fastapi import APIRouter, Depends, HTTPException, Security, status
from pydantic import ValidationError

from backend.api.features.local_executor.consent import set_computer_use_consent
from backend.api.features.local_executor.gating import (
    is_computer_use_enabled,
    is_local_executor_enabled,
    is_local_projects_enabled,
    is_workflow_recording_enabled,
    local_executor_turned_off,
)
from backend.api.features.local_executor.models import (
    ComputerUseConsentRequest,
    ComputerUseConsentResponse,
    DirectoryListRequest,
    DirectoryListResponse,
    ExecutorMachine,
    ExecutorsResponse,
    ExecutorStatus,
    MachineID,
    OrganizationRefusal,
    ProjectID,
    RecordingID,
    RecordingReviewRequest,
    RecordingStartRequest,
    RecordingStartResponse,
    RecordingStopRequest,
    RecordingStopResponse,
    SessionID,
)
from backend.api.features.local_executor.organization import (
    OrganizationRefusedError,
    organization_rule,
    require_computers,
    require_screens,
)
from backend.api.features.local_executor.state import mark_recording_reviewed
from backend.api.features.local_executor.websocket import router as websocket_router
from backend.copilot.config import ChatConfig
from backend.copilot.local_projects import (
    LocalProject,
    LocalProjectInput,
    TooManyProjectsError,
    create_project,
    delete_project,
    get_project,
    list_projects,
    update_project,
)
from backend.copilot.model import (
    CHAT_STATUS_RUNNING,
    ChatSession,
    ChatSessionInfo,
    get_chat_session_metadata,
)
from backend.copilot.sdk.computer_use_asking import how_it_asks
from backend.copilot.sdk.computer_use_policy import computer_use_scope
from backend.copilot.sdk.recording_tools import (
    RecordingStateUnavailable,
    RecordingSummaryUnavailable,
    register_recording_reviewed,
    start_recording,
    stop_recording,
)
from backend.copilot.tools.local_pc_machine import (
    MachineConnectionStaleError,
    MachineControlError,
    MachineNotConnectedError,
    MachineSessionBinding,
    detach_machine_session,
    get_machine_presence,
    list_machine_presences,
    machine_rpc,
    restore_machine_session,
)
from backend.copilot.tools.local_pc_relay_protocol import RelayPresence
from backend.copilot.tools.local_pc_shim import (
    LocalPCShim,
    ShimHello,
    ShimRecordingError,
    get_shim_manager,
)
from backend.copilot.tools.recording_models import RecordingReviewApplied
from backend.data.entitlement import enforce_entitlement, enforce_payment_paywall

router = APIRouter()
router.include_router(websocket_router)
logger = logging.getLogger(__name__)


@router.get(
    "/api/copilot/executors",
    response_model=ExecutorsResponse,
    tags=["copilot"],
)
async def list_local_executors(
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(auth.get_request_context)],
) -> ExecutorsResponse:
    """List this user's currently connected persistent Local PC executors, or
    say that the organization they are in doesn't allow members' computers."""
    await _require_local_executor_enabled(user_id)
    refusal = (await organization_rule(ctx.org_id)).computers_refusal()
    if refusal is not None:
        return ExecutorsResponse(executors=[], organization_refusal=_told(refusal))
    client_id = ChatConfig().local_pc_executor_oauth_client_id
    presences = await list_machine_presences(user_id, client_id)
    return ExecutorsResponse(
        executors=[
            ExecutorMachine(
                machine_id=str(presence.hello["machine_id"]),
                connection_id=presence.connection_id,
                display_name=str(
                    presence.hello.get("display_name") or presence.hello["machine_id"]
                ),
                platform=str(presence.hello.get("platform") or ""),
                arch=str(presence.hello.get("arch") or ""),
                shim_version=str(presence.hello.get("shim_version") or ""),
                capabilities=[
                    str(capability)
                    for capability in presence.hello.get("capabilities") or []
                    if isinstance(capability, str)
                ],
            )
            for presence in presences
        ]
    )


@router.post(
    "/api/copilot/executors/{machine_id}/directories",
    response_model=DirectoryListResponse,
    tags=["copilot"],
    dependencies=[Depends(enforce_payment_paywall)],
)
async def list_local_executor_directories(
    machine_id: MachineID,
    request: DirectoryListRequest,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(auth.get_request_context)],
) -> DirectoryListResponse:
    """Browse directories through an owner-scoped persistent machine channel."""
    await _require_local_executor_enabled(user_id)
    await require_computers(ctx.org_id)
    client_id = ChatConfig().local_pc_executor_oauth_client_id
    try:
        presence = await get_machine_presence(
            user_id,
            client_id,
            machine_id,
            expected_connection_id=request.expected_connection_id,
        )
        message = await machine_rpc(
            presence,
            "DIRECTORY_LIST_REQUEST",
            request.model_dump(exclude={"expected_connection_id"}, exclude_none=True),
        )
        payload = message["payload"]
        return DirectoryListResponse.model_validate(
            {**payload, "connection_id": presence.connection_id}
        )
    except (MachineNotConnectedError, MachineConnectionStaleError) as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc
    except MachineControlError as exc:
        status_code = (
            status.HTTP_409_CONFLICT
            if exc.code in {"DIRECTORY_REFERENCE_INVALID", "DIRECTORY_UNAVAILABLE"}
            else status.HTTP_502_BAD_GATEWAY
        )
        raise HTTPException(
            status_code=status_code,
            detail={"code": exc.code, "message": str(exc), "details": exc.details},
        ) from exc
    except ValidationError as exc:
        # The listing is the companion's data; never echo it back.
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The Local PC executor returned an invalid folder listing",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@router.get(
    "/api/copilot/sessions/{session_id}/executor",
    response_model=ExecutorStatus,
    tags=["copilot"],
)
async def get_session_executor(
    session_id: SessionID,
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> ExecutorStatus:
    """Return executor metadata only when the caller owns the session."""
    session = await _require_owned_session(session_id, user_id)
    await _require_session_status_enabled(session, user_id)
    refusal = await _refused_by_organization(session)
    if refusal is not None and refusal.refuses == "computers":
        return ExecutorStatus(
            kind="none", computer_use_consent="pending", organization_refusal=refusal
        )
    hello = await _get_session_executor_hello(session, user_id)
    # Where the organization keeps Otto off the screen, the machine shows
    # neither computer use nor recording.
    screen = hello if refusal is None else None
    # Outside the computer-use rollout it shows no computer use, so the consent
    # dialog never opens.
    computer = screen if await is_computer_use_enabled(user_id) else None
    asking = await how_it_asks(
        user_id,
        # The gate reads the chat's metadata, never its messages.
        ChatSession(**session.model_dump(), messages=[]),
        computer_use_scope(computer) if computer is not None else None,
    )
    if hello is None:
        return ExecutorStatus(
            kind="none",
            computer_use_consent=asking.consent,
            computer_use_asks_on_a_card=asking.on_a_card,
            organization_refusal=refusal,
        )
    return ExecutorStatus(
        kind="shim",
        computer_use_consent=asking.consent,
        computer_use_asks_on_a_card=asking.on_a_card,
        platform=hello.platform or None,
        arch=hello.arch or None,
        allowed_root=hello.allowed_root or None,
        machine_id=hello.machine_id or None,
        shim_version=hello.shim_version or None,
        capabilities=hello.capabilities or None,
        computer_use_driver=_computer_use_driver_label(computer),
        computer_use_tools=_grantable_computer_use_tools(computer),
        recording_channels=(screen.recording_channels if screen else None) or None,
        recording_routes=(screen.recording_routes if screen else None) or None,
        organization_refusal=refusal,
    )


@router.post(
    "/api/copilot/sessions/{session_id}/executor/consent",
    tags=["copilot"],
)
async def set_session_computer_use_consent(
    session_id: SessionID,
    request: ComputerUseConsentRequest,
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> ComputerUseConsentResponse:
    """Persist the authenticated owner's explicit per-session decision."""
    session = await _require_owned_session(session_id, user_id)
    if session.metadata.execution_target.kind != "local":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This session is not bound to a Local PC executor",
        )
    await _require_local_executor_enabled(user_id)
    if request.approved and not await is_computer_use_enabled(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Computer use is not enabled",
        )
    if request.approved:
        await require_screens(session.organization_id)
    hello = await _get_session_executor_hello(session, user_id)
    if request.approved:
        if hello is None or not hello.machine_id or computer_use_scope(hello) is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No computer-use capable Local PC executor is connected",
            )
        if (
            request.expected_machine_id != hello.machine_id
            or request.expected_driver != _computer_use_driver_label(hello)
            or request.expected_tools != _grantable_computer_use_tools(hello)
        ):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="The Local PC executor scope changed; review it and try again",
            )
    consent = await set_computer_use_consent(
        session_id,
        user_id,
        approved=request.approved,
        machine_id=hello.machine_id if hello else None,
        driver=_computer_use_driver_label(hello),
        tools=_grantable_computer_use_tools(hello),
    )
    return ComputerUseConsentResponse(computer_use_consent=consent)


@router.post(
    "/api/copilot/sessions/{session_id}/executor/recording/start",
    tags=["copilot"],
)
async def start_session_recording(
    session_id: SessionID,
    request: RecordingStartRequest,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(auth.get_request_context)],
) -> RecordingStartResponse:
    """Request native shim consent, then start recording without exposing its
    token. A paid feature of the chat: the plan of the organization the chat
    runs in decides, whichever one the request names."""
    shim = await _require_owned_shim(session_id, user_id, recording=True, paid_from=ctx)
    _require_recording_capability(shim)
    try:
        recording_id = await start_recording(
            shim,
            session_id,
            mode=request.mode,
            interpretation_route=request.interpretation_route,
            channels=list(request.channels),
        )
    except ShimRecordingError as exc:
        _raise_recording_http_error(exc)
    except RecordingStateUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "code": exc.code,
                "message": exc.message,
                "details": {"recording_id": exc.recording_id},
            },
        ) from exc
    return RecordingStartResponse(recording_id=recording_id)


@router.post(
    "/api/copilot/sessions/{session_id}/executor/recording/stop",
    tags=["copilot"],
)
async def stop_session_recording(
    session_id: SessionID,
    request: RecordingStopRequest,
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> RecordingStopResponse:
    """Stop and fetch the redacted recording for user review."""
    # Cleanup remains available after the workflow-recording rollout switch is
    # disabled, or the chat's organization keeps Otto off the screen. Start and
    # review stay gated; stop still requires the session owner, Local PC
    # rollout, a live shim, and the recording capability.
    shim = await _require_owned_shim(session_id, user_id)
    _require_recording_capability(shim)
    try:
        # The non-idempotent STOP is saved before the idempotent FETCH, so a
        # retry after a failed FETCH or response recovers without a second.
        summary = await stop_recording(shim, session_id, request.recording_id)
        recording = await shim.recording.fetch(request.recording_id)
    except ShimRecordingError as exc:
        _raise_recording_http_error(exc)
    except RecordingSummaryUnavailable as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    finally:
        shim.close_recording(request.recording_id)
    return RecordingStopResponse(summary=summary, recording=recording)


@router.post(
    "/api/copilot/sessions/{session_id}/executor/recording/{recording_id}/review",
    tags=["copilot"],
)
async def review_session_recording(
    session_id: SessionID,
    recording_id: RecordingID,
    request: RecordingReviewRequest,
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> RecordingReviewApplied:
    """Apply the owner's removals and redactions to shim-owned recording data."""
    shim = await _require_owned_shim(session_id, user_id, recording=True)
    _require_recording_capability(shim)
    try:
        applied = await shim.recording.apply_review(
            recording_id,
            removed_step_seqs=request.removed_step_seqs,
            redacted_step_seqs=request.redacted_step_seqs,
        )
    except ShimRecordingError as exc:
        _raise_recording_http_error(exc)
    await mark_recording_reviewed(
        session_id, recording_id, step_count=applied.step_count
    )
    register_recording_reviewed(shim, recording_id, applied)
    await _release_reviewed_local_shim(session_id, user_id, shim)
    return applied


@router.get(
    "/api/copilot/local-projects",
    response_model=list[LocalProject],
    tags=["copilot"],
)
async def list_local_projects(
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> list[LocalProject]:
    """This user's saved projects."""
    await _require_local_projects_enabled(user_id)
    return await list_projects(user_id)


@router.post(
    "/api/copilot/local-projects",
    response_model=LocalProject,
    status_code=status.HTTP_201_CREATED,
    tags=["copilot"],
    dependencies=[Depends(enforce_payment_paywall)],
)
async def create_local_project(
    body: LocalProjectInput,
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> LocalProject:
    """Save folders and environments to pick when starting a conversation."""
    await _require_local_projects_enabled(user_id)
    try:
        return await create_project(user_id, body)
    except TooManyProjectsError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail=str(exc)
        ) from exc


@router.get(
    "/api/copilot/local-projects/{project_id}",
    response_model=LocalProject,
    tags=["copilot"],
)
async def get_local_project(
    project_id: ProjectID,
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> LocalProject:
    await _require_local_projects_enabled(user_id)
    return _found(await get_project(user_id, project_id))


@router.put(
    "/api/copilot/local-projects/{project_id}",
    response_model=LocalProject,
    tags=["copilot"],
    dependencies=[Depends(enforce_payment_paywall)],
)
async def update_local_project(
    project_id: ProjectID,
    body: LocalProjectInput,
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> LocalProject:
    """Change a project. Conversations already running keep what they had."""
    await _require_local_projects_enabled(user_id)
    return _found(await update_project(user_id, project_id, body))


@router.delete(
    "/api/copilot/local-projects/{project_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    tags=["copilot"],
)
async def delete_local_project(
    project_id: ProjectID,
    user_id: Annotated[str, Security(auth.get_user_id)],
) -> None:
    await _require_local_projects_enabled(user_id)
    if not await delete_project(user_id, project_id):
        raise _project_not_found()


def _project_not_found() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND, detail="Project not found"
    )


def _found(project: LocalProject | None) -> LocalProject:
    if project is None:
        raise _project_not_found()
    return project


async def _require_owned_session(session_id: str, user_id: str) -> ChatSessionInfo:
    session = await get_chat_session_metadata(session_id, user_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found",
        )
    return session


async def _get_session_executor_hello(
    session: ChatSessionInfo,
    user_id: str,
) -> ShimHello | None:
    """Resolve an active child HELLO or project the persistent machine HELLO."""
    target = session.metadata.execution_target
    if target.kind != "local":
        return None
    hello = await get_shim_manager().get_hello_async(session.session_id)
    if hello is not None:
        if (
            hello.machine_id == target.machine_id
            and hello.allowed_root == target.allowed_root
        ):
            return hello
        logger.warning(
            "[LocalPC] Ignoring mismatched data HELLO for session %s",
            session.session_id[:12],
        )

    try:
        presence = await get_machine_presence(
            user_id,
            ChatConfig().local_pc_executor_oauth_client_id,
            target.machine_id,
        )
        return ShimHello.from_payload(
            {**presence.hello, "allowed_root": target.allowed_root}
        )
    except (MachineNotConnectedError, MachineConnectionStaleError, ValueError):
        return None


async def _restore_owned_local_shim(
    session: ChatSessionInfo,
    user_id: str,
) -> LocalPCShim:
    target = session.metadata.execution_target
    if target.kind != "local":
        raise ConnectionError("This session is not bound to a Local PC executor")
    presence = await get_machine_presence(
        user_id,
        ChatConfig().local_pc_executor_oauth_client_id,
        target.machine_id,
    )
    binding = MachineSessionBinding(
        session_id=session.session_id,
        allowed_root=target.allowed_root,
        fingerprint=target.root_fingerprint,
        revision=target.revision,
        root_grant=target.root_grant,
    )
    restored = await restore_machine_session(presence, binding)
    try:
        if restored != binding:
            raise ConnectionError("The Local PC executor restored a different binding")
        shim = await get_shim_manager().get_or_create_shim_for_session(
            session.session_id, timeout=8.0
        )
        if (
            shim.machine_id != target.machine_id
            or shim.allowed_root != target.allowed_root
        ):
            await shim.kill()
            raise ConnectionError(
                "The Local PC executor data channel does not match the session binding"
            )
        return shim
    except BaseException:
        # The restore attached the chat on the machine: undo that, as a failed
        # create does, even while the request is being cancelled.
        cleanup = asyncio.create_task(
            _detach_restored_session(presence, session.session_id, user_id)
        )
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            await cleanup
        raise


async def _detach_restored_session(
    presence: RelayPresence, session_id: str, user_id: str
) -> None:
    """Detach a session a failed restore attached, best effort, unless a turn
    is running: it shares the attachment and detaches it when it ends."""
    try:
        session = await get_chat_session_metadata(session_id, user_id)
        if session is not None and session.chat_status == CHAT_STATUS_RUNNING:
            return
        await detach_machine_session(presence, session_id)
    except Exception:
        logger.warning(
            "[LocalPC] Failed to detach restored session %s",
            session_id[:12],
            exc_info=True,
        )


async def _release_reviewed_local_shim(
    session_id: str,
    user_id: str,
    shim: LocalPCShim,
) -> None:
    """Detach the reviewed session from its machine and close its shim, as a
    turn does when it ends, unless a turn is running: it shares this shim,
    and releases it itself when it ends."""
    try:
        session = await get_chat_session_metadata(session_id, user_id)
    except Exception:
        logger.warning(
            "[LocalPC] Failed to read reviewed recording session %s",
            session_id[:12],
            exc_info=True,
        )
        session = None
    if session is not None and session.chat_status == CHAT_STATUS_RUNNING:
        return
    try:
        if session is not None and session.metadata.execution_target.kind == "local":
            target = session.metadata.execution_target
            presence = await get_machine_presence(
                user_id,
                ChatConfig().local_pc_executor_oauth_client_id,
                target.machine_id,
            )
            await detach_machine_session(presence, session_id)
    except Exception:
        logger.warning(
            "[LocalPC] Failed to detach reviewed recording session %s",
            session_id[:12],
            exc_info=True,
        )
    finally:
        await shim.kill()


async def _require_owned_shim(
    session_id: str,
    user_id: str,
    *,
    recording: bool = False,
    paid_from: auth.RequestContext | None = None,
) -> LocalPCShim:
    """The chat's connected Local PC. *paid_from*, the request of a paid
    feature, first has the plan of the organization the chat runs in decide,
    whichever one the request names."""
    session = await _require_owned_session(session_id, user_id)
    if paid_from is not None:
        await enforce_entitlement(
            user_id,
            session.organization_id,
            name_the_owner=True,
            on_screen=paid_from.org_id,
        )
    target = session.metadata.execution_target
    if target.kind != "local":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This session is not bound to a Local PC executor",
        )
    await _require_local_executor_enabled(user_id)
    if recording:
        await _require_workflow_recording_enabled(user_id)
        await require_screens(session.organization_id)
    try:
        shim = await get_shim_manager().get_or_create_shim_for_session(
            session_id, timeout=1.0
        )
        if (
            shim.machine_id != target.machine_id
            or shim.allowed_root != target.allowed_root
        ):
            await shim.kill()
            raise ConnectionError(
                "The connected Local PC executor does not match the session binding"
            )
        return shim
    except (ConnectionError, TimeoutError):
        try:
            return await _restore_owned_local_shim(session, user_id)
        except Exception as restore_exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="No Local PC executor is connected for this session",
            ) from restore_exc


async def _refused_by_organization(
    session: ChatSessionInfo,
) -> OrganizationRefusal | None:
    """What the chat's organization doesn't allow of the computer it runs on."""
    if session.metadata.execution_target.kind != "local":
        return None
    refusal = (await organization_rule(session.organization_id)).screens_refusal()
    return _told(refusal) if refusal is not None else None


def _told(refusal: OrganizationRefusedError) -> OrganizationRefusal:
    """The organization's no, as the page shows it. What could not be checked
    is no answer: the request fails, and the page asks again."""
    if refusal.unchecked:
        raise refusal
    return OrganizationRefusal(
        organization=refusal.organization,
        refuses=(
            "screens"
            if refusal.code == "local_pc_screens_off_in_organization"
            else "computers"
        ),
        message=refusal.message,
    )


async def _require_local_projects_enabled(user_id: str) -> None:
    if not await is_local_projects_enabled(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Projects are not enabled",
        )


async def _require_local_executor_enabled(user_id: str) -> None:
    if not await is_local_executor_enabled(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Local PC executor is not enabled",
        )


async def _require_session_status_enabled(
    session: ChatSessionInfo, user_id: str
) -> None:
    """The rollout check for a session's executor status.

    A chat bound to a computer shows a badge that says it runs there, and a
    flag read that fails gives the default, off. So that chat is refused only
    when the flag service itself says off, as an open connection is. Any
    other chat has no badge to keep, and is refused as every other route
    refuses it.
    """
    if session.metadata.execution_target.kind != "local":
        await _require_local_executor_enabled(user_id)
        return
    if await local_executor_turned_off(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Local PC executor is not enabled",
        )


async def _require_workflow_recording_enabled(user_id: str) -> None:
    if not await is_workflow_recording_enabled(user_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Workflow recording is not enabled",
        )


def _require_recording_capability(shim: LocalPCShim) -> None:
    if "recording" not in shim.capabilities:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The connected Local PC executor does not support recording",
        )


def _grantable_computer_use_tools(hello: ShimHello | None) -> list[str] | None:
    """The driver tools approving computer use would grant: the same scope
    the computer-use tools check at each call."""
    scope = computer_use_scope(hello) if hello is not None else None
    return list(scope.tools) if scope is not None else None


def _computer_use_driver_label(hello: ShimHello | None) -> str | None:
    scope = computer_use_scope(hello) if hello is not None else None
    return scope.driver if scope is not None else None


def _raise_recording_http_error(exc: ShimRecordingError) -> NoReturn:
    if exc.code in {"CONSENT_DENIED", "CONSENT_REQUIRED"}:
        status_code = status.HTTP_403_FORBIDDEN
    elif exc.code == "RECORDING_NOT_FOUND":
        status_code = status.HTTP_404_NOT_FOUND
    elif exc.code == "RECORDING_ALREADY_ACTIVE":
        status_code = status.HTTP_409_CONFLICT
    elif exc.code in {
        "RECORDING_CHANNEL_UNAVAILABLE",
        "INTERPRETATION_UNAVAILABLE",
        "CONSENT_SCOPE_MISMATCH",
        "RECORDING_REVIEW_INVALID",
    }:
        status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    else:
        status_code = status.HTTP_502_BAD_GATEWAY
    raise HTTPException(
        status_code=status_code,
        detail={"code": exc.code, "message": str(exc), "details": exc.details},
    ) from exc
