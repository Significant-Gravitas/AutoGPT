"""An expert's idle instructions as its owner manages them: read, set, edit,
pause, resume and remove.

One per expert. Every route is the caller's own expert or a 404, so another
account cannot tell whether an expert has idle instructions, let alone read or
change them.
"""

from typing import Any

from autogpt_libs.auth import (
    RequestContext,
    get_request_context,
    get_user_id,
    requires_user,
)
from fastapi import APIRouter, HTTPException, Response, Security

from backend.api.features.experts import experts_db
from backend.api.features.experts import idle_instructions as idle_db
from backend.api.features.experts.idle_instructions import (
    IdleInstruction,
    IdleInstructionInput,
)
from backend.api.features.experts.tenancy import expert_paid_for

router = APIRouter(
    prefix="/{expert_id}/idle-instruction",
    dependencies=[Security(requires_user)],
)

_NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"description": "Expert or idle instruction not found"}
}


@router.get("", operation_id="get_expert_idle_instruction", responses=_NOT_FOUND)
async def get_expert_idle_instruction(
    expert_id: str, user_id: str = Security(get_user_id)
) -> IdleInstruction | None:
    """What the expert does when idle, when it last ran, and in which chat.
    Null when none is set."""
    await _require_expert(user_id, expert_id)
    return await idle_db.get_idle_instruction(user_id, expert_id)


@router.put(
    "",
    operation_id="set_expert_idle_instruction",
    responses={
        **_NOT_FOUND,
        400: {"description": "The workflow is not installed on this expert"},
        402: {"description": "The plan of the organization the expert is in"},
    },
)
async def set_expert_idle_instruction(
    expert_id: str,
    data: IdleInstructionInput,
    user_id: str = Security(get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> IdleInstruction:
    """Set or replace the expert's idle instruction. The plan of the
    organization the expert was hired into decides, whichever one the request
    names."""
    await expert_paid_for(user_id, expert_id, ctx)
    await _require_expert(user_id, expert_id)
    try:
        return await idle_db.set_idle_instruction(user_id, expert_id, data)
    except idle_db.IdleInstructionNotFoundError:
        raise _expert_not_found()
    except idle_db.IdleInstructionInvalidError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post(
    "/pause", operation_id="pause_expert_idle_instruction", responses=_NOT_FOUND
)
async def pause_expert_idle_instruction(
    expert_id: str, user_id: str = Security(get_user_id)
) -> IdleInstruction:
    """Stop it running, keeping the settings."""
    return await _set_paused(user_id, expert_id, paused=True)


@router.post(
    "/resume",
    operation_id="resume_expert_idle_instruction",
    responses={
        **_NOT_FOUND,
        402: {"description": "The plan of the organization the expert is in"},
    },
)
async def resume_expert_idle_instruction(
    expert_id: str,
    user_id: str = Security(get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> IdleInstruction:
    """Let a paused idle instruction run again. The plan of the organization
    the expert was hired into decides, whichever one the request names."""
    await expert_paid_for(user_id, expert_id, ctx)
    return await _set_paused(user_id, expert_id, paused=False)


@router.delete(
    "",
    status_code=204,
    operation_id="delete_expert_idle_instruction",
    responses=_NOT_FOUND,
)
async def delete_expert_idle_instruction(
    expert_id: str, user_id: str = Security(get_user_id)
) -> Response:
    await _require_expert(user_id, expert_id)
    try:
        await idle_db.delete_idle_instruction(user_id, expert_id)
    except idle_db.IdleInstructionNotFoundError:
        raise HTTPException(status_code=404, detail="Idle instruction not found")
    return Response(status_code=204)


async def _set_paused(user_id: str, expert_id: str, *, paused: bool) -> IdleInstruction:
    await _require_expert(user_id, expert_id)
    try:
        return await idle_db.set_idle_paused(user_id, expert_id, paused=paused)
    except idle_db.IdleInstructionNotFoundError:
        raise HTTPException(status_code=404, detail="Idle instruction not found")


async def _require_expert(user_id: str, expert_id: str) -> None:
    expert = await experts_db.get_expert(user_id, expert_id, include_workflows=False)
    if expert is None or expert.is_archived:
        raise _expert_not_found()


def _expert_not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Expert not found")
