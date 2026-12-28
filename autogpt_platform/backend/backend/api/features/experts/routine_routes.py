"""An expert's routines as its owner manages them by hand: list them, switch
one on or off, remove one, and read its recent runs.

Setting one up or rewording it stays a conversation with the expert (the
``schedule_routine`` tool), since that is where its questions get answered.
"""

import logging
from typing import Any

from autogpt_libs.auth import (
    RequestContext,
    get_request_context,
    get_user_id,
    requires_user,
)
from fastapi import APIRouter, HTTPException, Response, Security

from backend.api.features.experts import experts_db
from backend.api.features.experts import routines as routines_db
from backend.api.features.experts.models import ExpertRoutine
from backend.api.features.experts.tenancy import expert_paid_for
from backend.copilot.scheduled_chats.run_log import RoutineRun, list_routine_runs
from backend.util.exceptions import (
    RoutineNotFoundError,
    RoutineUnansweredAsksError,
    RoutineUnreadableLimitsError,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/{expert_id}/routines",
    dependencies=[Security(requires_user)],
)

_NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"description": "Expert or routine not found"}
}


@router.get("", operation_id="list_expert_routines", responses=_NOT_FOUND)
async def list_expert_routines(
    expert_id: str, user_id: str = Security(get_user_id)
) -> list[ExpertRoutine]:
    """Every routine the expert has, switched on or off."""
    await _require_expert(user_id, expert_id)
    return await routines_db.list_routines(user_id, expert_id)


@router.post(
    "/{routine_id}/enable",
    operation_id="enable_expert_routine",
    responses={
        **_NOT_FOUND,
        402: {"description": "The plan of the organization the expert is in"},
        400: {"description": "It can't run as it stands, e.g. a past time"},
        409: {"description": "It has questions to answer first, in chat"},
    },
)
async def enable_expert_routine(
    expert_id: str,
    routine_id: str,
    user_id: str = Security(get_user_id),
    ctx: RequestContext = Security(get_request_context),
) -> ExpertRoutine:
    """Switch a routine back on as it was last set up. The plan of the
    organization the expert was hired into decides, whichever one the request
    names."""
    await expert_paid_for(user_id, expert_id, ctx)
    try:
        return await routines_db.enable_routine(user_id, expert_id, routine_id)
    except RoutineNotFoundError:
        raise _routine_not_found()
    except RoutineUnansweredAsksError:
        raise HTTPException(
            status_code=409,
            detail="This routine needs a few answers before it can run.",
        )
    except RoutineUnreadableLimitsError as e:
        # Changing it in chat reads the same saved limits and fails again.
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError:
        # A one-off whose time has passed, most often: only a new time,
        # agreed in chat, makes it runnable again.
        raise HTTPException(
            status_code=400,
            detail="This routine can't run as it is. Change it in chat.",
        )


@router.post(
    "/{routine_id}/disable",
    operation_id="disable_expert_routine",
    responses=_NOT_FOUND,
)
async def disable_expert_routine(
    expert_id: str, routine_id: str, user_id: str = Security(get_user_id)
) -> ExpertRoutine:
    """Switch a routine off, keeping it to switch back on later."""
    try:
        return await routines_db.disable_routine(user_id, expert_id, routine_id)
    except RoutineNotFoundError:
        raise _routine_not_found()


@router.delete(
    "/{routine_id}",
    status_code=204,
    operation_id="delete_expert_routine",
    responses={
        **_NOT_FOUND,
        503: {"description": "It was not removed; it is safe to try again"},
    },
)
async def delete_expert_routine(
    expert_id: str, routine_id: str, user_id: str = Security(get_user_id)
) -> Response:
    try:
        await routines_db.delete_routine(user_id, expert_id, routine_id)
    except RoutineNotFoundError:
        raise _routine_not_found()
    except Exception as e:
        logger.exception(f"Could not delete routine #{routine_id}")
        raise HTTPException(
            status_code=503,
            detail="This routine couldn't be removed just now. Try again.",
        ) from e
    return Response(status_code=204)


@router.get(
    "/{routine_id}/runs",
    operation_id="list_expert_routine_runs",
    responses=_NOT_FOUND,
)
async def list_expert_routine_runs(
    expert_id: str, routine_id: str, user_id: str = Security(get_user_id)
) -> list[RoutineRun]:
    """The routine's latest runs, newest first, each running, succeeded or
    failed, with why it failed."""
    try:
        await routines_db.get_owned_routine(user_id, expert_id, routine_id)
    except RoutineNotFoundError:
        raise _routine_not_found()
    return await list_routine_runs(user_id, routine_id)


async def _require_expert(user_id: str, expert_id: str) -> None:
    expert = await experts_db.get_expert(user_id, expert_id, include_workflows=False)
    if expert is None or expert.is_archived:
        raise HTTPException(status_code=404, detail="Expert not found")


def _routine_not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Routine not found")
