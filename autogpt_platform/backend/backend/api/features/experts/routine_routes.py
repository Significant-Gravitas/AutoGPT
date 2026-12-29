"""Routines as their owner manages them by hand: list them, switch one on or
off, remove one, and read its recent runs. An expert's are under the expert;
the account's own, which Otto runs, are at ``/routines``.

Setting one up or rewording it stays a conversation (the ``schedule_routine``
tool), since that is where its questions get answered.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from autogpt_libs.auth import (
    RequestContext,
    get_request_context,
    get_user_id,
    requires_user,
)
from fastapi import APIRouter, Depends, HTTPException, Response, Security

from backend.api.features.experts import experts_db
from backend.api.features.experts import routines as routines_db
from backend.api.features.experts.models import ExpertRoutine
from backend.api.features.experts.tenancy import expert_paid_for
from backend.copilot.scheduled_chats.run_log import RoutineRun, list_routine_runs
from backend.data.entitlement import enforce_payment_paywall
from backend.util.exceptions import (
    NotAuthorizedError,
    RoutineChangingError,
    RoutineNotFoundError,
    RoutineUnansweredAsksError,
    RoutineUnreadableLimitsError,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/{expert_id}/routines",
    dependencies=[Security(requires_user)],
)

# The account's own routines, found only in the organization the request names:
# the one whose plan decides, and whose chats with Otto set them up.
account_router = APIRouter(
    prefix="/routines",
    dependencies=[Security(requires_user)],
)

_NOT_FOUND: dict[int | str, dict[str, Any]] = {
    404: {"description": "Expert or routine not found"}
}
_CANT_ENABLE: dict[int | str, dict[str, Any]] = {
    **_NOT_FOUND,
    402: {"description": "The plan of the organization the routine is in"},
    400: {"description": "It can't run as it stands, e.g. a past time"},
    409: {"description": "It has questions to answer first, in chat"},
    503: {"description": "It kept changing meanwhile; it is safe to try again"},
}
_CANT_DELETE: dict[int | str, dict[str, Any]] = {
    **_NOT_FOUND,
    503: {"description": "It was not removed; it is safe to try again"},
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
    responses=_CANT_ENABLE,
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
    with _enable_errors():
        return await routines_db.enable_routine(user_id, expert_id, routine_id)


@router.post(
    "/{routine_id}/disable",
    operation_id="disable_expert_routine",
    responses=_NOT_FOUND,
)
async def disable_expert_routine(
    expert_id: str, routine_id: str, user_id: str = Security(get_user_id)
) -> ExpertRoutine:
    """Switch a routine off, keeping it to switch back on later."""
    with _missing_routine():
        return await routines_db.disable_routine(user_id, expert_id, routine_id)


@router.delete(
    "/{routine_id}",
    status_code=204,
    operation_id="delete_expert_routine",
    responses=_CANT_DELETE,
)
async def delete_expert_routine(
    expert_id: str, routine_id: str, user_id: str = Security(get_user_id)
) -> Response:
    with _delete_errors(routine_id):
        await routines_db.delete_routine(user_id, expert_id, routine_id)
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
    with _missing_routine():
        await routines_db.get_owned_routine(user_id, expert_id, routine_id)
    return await list_routine_runs(user_id, routine_id)


@account_router.get("", operation_id="list_account_routines", responses=_NOT_FOUND)
async def list_account_routines(
    ctx: RequestContext = Security(get_request_context),
) -> list[ExpertRoutine]:
    """Every routine Otto has here, switched on or off."""
    with _missing_routine():
        return await routines_db.list_routines(
            ctx.user_id, None, organization_id=ctx.org_id
        )


@account_router.post(
    "/{routine_id}/enable",
    operation_id="enable_account_routine",
    responses=_CANT_ENABLE,
    dependencies=[Depends(enforce_payment_paywall)],
)
async def enable_account_routine(
    routine_id: str, ctx: RequestContext = Security(get_request_context)
) -> ExpertRoutine:
    """Switch one of Otto's routines back on as it was last set up."""
    with _enable_errors():
        return await routines_db.enable_routine(
            ctx.user_id, None, routine_id, organization_id=ctx.org_id
        )


@account_router.post(
    "/{routine_id}/disable",
    operation_id="disable_account_routine",
    responses=_NOT_FOUND,
)
async def disable_account_routine(
    routine_id: str, ctx: RequestContext = Security(get_request_context)
) -> ExpertRoutine:
    """Switch one of Otto's routines off, keeping it to switch back on later."""
    with _missing_routine():
        return await routines_db.disable_routine(
            ctx.user_id, None, routine_id, organization_id=ctx.org_id
        )


@account_router.delete(
    "/{routine_id}",
    status_code=204,
    operation_id="delete_account_routine",
    responses=_CANT_DELETE,
)
async def delete_account_routine(
    routine_id: str, ctx: RequestContext = Security(get_request_context)
) -> Response:
    with _delete_errors(routine_id):
        await routines_db.delete_routine(
            ctx.user_id, None, routine_id, organization_id=ctx.org_id
        )
    return Response(status_code=204)


@account_router.get(
    "/{routine_id}/runs",
    operation_id="list_account_routine_runs",
    responses=_NOT_FOUND,
)
async def list_account_routine_runs(
    routine_id: str, ctx: RequestContext = Security(get_request_context)
) -> list[RoutineRun]:
    """The latest runs of one of Otto's routines, newest first."""
    with _missing_routine():
        await routines_db.get_owned_routine(
            ctx.user_id, None, routine_id, organization_id=ctx.org_id
        )
    return await list_routine_runs(ctx.user_id, routine_id)


async def _require_expert(user_id: str, expert_id: str) -> None:
    expert = await experts_db.get_expert(user_id, expert_id, include_workflows=False)
    if expert is None or expert.is_archived:
        raise HTTPException(status_code=404, detail="Expert not found")


@contextmanager
def _missing_routine() -> Iterator[None]:
    try:
        yield
    except RoutineNotFoundError:
        raise HTTPException(status_code=404, detail="Routine not found")


@contextmanager
def _enable_errors() -> Iterator[None]:
    try:
        with _missing_routine():
            yield
    except RoutineUnansweredAsksError:
        raise HTTPException(
            status_code=409,
            detail="This routine needs a few answers before it can run.",
        )
    except RoutineChangingError:
        raise HTTPException(
            status_code=503,
            detail="This routine was being changed just now. Try again.",
        )
    except RoutineUnreadableLimitsError as e:
        # Changing it in chat reads the same saved limits and fails again.
        raise HTTPException(status_code=400, detail=str(e))
    except NotAuthorizedError:
        # A ValueError too, but no change in chat brings access back; the app
        # answers it with 403.
        raise
    except ValueError:
        # A one-off whose time has passed, most often: only a new time,
        # agreed in chat, makes it runnable again.
        raise HTTPException(
            status_code=400,
            detail="This routine can't run as it is. Change it in chat.",
        )


@contextmanager
def _delete_errors(routine_id: str) -> Iterator[None]:
    try:
        with _missing_routine():
            yield
    except (HTTPException, NotAuthorizedError):
        # Trying again can't help either; the app answers the second with 403.
        raise
    except Exception as e:
        logger.exception(f"Could not delete routine #{routine_id}")
        raise HTTPException(
            status_code=503,
            detail="This routine couldn't be removed just now. Try again.",
        ) from e
