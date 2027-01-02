"""The experts a team owns. Mounted under ``/api/orgs/{org_id}/workspaces``.

Hiring, raising, adding a workflow or a routine, switching a routine on, giving a
connection, resuming, resetting a limit and approving more spending need the
organization's plan. Reading, changing, pausing, switching off, archiving and
removing don't, so a team whose plan has ended can still see and stop what it has.

Each route checks the caller's own role in the team its path names
(`team_expert_writes.changing_team_experts`, or `team_expert_standing` for a
read), whatever team the request's headers name. Someone who may not see the
team gets 404.
"""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.models import RequestContext
from fastapi import APIRouter, Depends, HTTPException, Query, Response, Security
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime

from backend.api.features.experts import (
    team_expert_grants,
    team_expert_hiring,
    team_expert_routines,
    team_expert_spending,
    team_expert_workflows,
    team_experts,
    team_routine_hand_over,
    team_routine_reading,
)
from backend.api.features.experts.errors import (
    BudgetResetFailedError,
    ExpertLimitExceededError,
    ExpertTemplateNotFoundError,
    RaisedExpertLifetimeLimitExceededError,
)
from backend.api.features.experts.models import (
    ExpertBudgetReset,
    ExpertModeUpdate,
)
from backend.api.features.experts.team_expert_models import (
    AddTeamExpertRoutineRequest,
    AddTeamExpertWorkflowRequest,
    AskToTakeOverRequest,
    ChangeTeamExpertRoutineRequest,
    GiveTeamExpertConnectionRequest,
    HireForTeamRequest,
    RaiseForTeamRequest,
    SwitchTeamExpertRoutineOnRequest,
    TeamExpertAvatarUpdate,
    TeamExpertBudgetUpdate,
    TeamExpertConnectionList,
    TeamExpertDetail,
    TeamExpertList,
    TeamExpertProfileRefusal,
    TeamExpertProfileUpdate,
    TeamExpertRoutine,
    TeamExpertRoutineChanged,
    TeamExpertRoutineList,
    TeamExpertRoutineRefusal,
    TeamExpertRoutineSwitchedOn,
    TeamExpertWorkflowAdded,
    TeamRoutineTakers,
)
from backend.api.features.experts.team_routine_reading import (
    TeamExpertRun,
    TeamExpertRunCount,
    TeamExpertRunList,
)
from backend.api.features.orgs.rollout import require_org_collaboration
from backend.api.org_rollout import org_rollout_cleanup
from backend.copilot.sharing.models import SharedChatMessagesPage
from backend.data.entitlement import enforce_payment_paywall
from backend.util.exceptions import RoutineChangedError, RoutineUnansweredAsksError


async def caller_in_organization(
    org_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> str:
    """The caller's id, once organizations are on for them and the path's is
    the one the request is made in."""
    await require_org_collaboration(ctx.user_id)
    return member_in_organization(org_id, ctx)


def member_in_organization(
    org_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> str:
    """The caller's id, also with organizations off for them: for taking away what
    an expert may use (`org_rollout_cleanup`)."""
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return ctx.user_id


Caller = Annotated[str, Security(caller_in_organization)]

router = APIRouter(
    prefix="/{ws_id}/experts",
    responses={
        403: {"description": "The caller's role refuses it"},
        404: {"description": "No such team or expert, or not one the caller may see"},
    },
)


@router.get("", summary="List a team's experts", operation_id="list_team_experts")
async def list_team_experts(org_id: str, ws_id: str, user_id: Caller) -> TeamExpertList:
    return await team_experts.list_team_experts(user_id, org_id, ws_id)


@router.post(
    "/hire",
    summary="Hire an expert for a team",
    operation_id="hire_team_expert",
    dependencies=[Depends(enforce_payment_paywall)],
    responses={409: {"description": "The team has as many experts as it may"}},
)
async def hire_team_expert(
    org_id: str, ws_id: str, request: HireForTeamRequest, user_id: Caller
) -> TeamExpertDetail:
    """Hire a roster expert that the team owns. Hiring one it already has
    returns that one, brought back if it was archived."""
    try:
        expert_id = await team_expert_hiring.hire_for_team(
            user_id, org_id, ws_id, request.template_id, request.name
        )
    except ExpertTemplateNotFoundError as e:
        raise HTTPException(404, detail="Expert not found") from e
    except ExpertLimitExceededError as e:
        raise _active_limit(e) from e
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@router.post(
    "/raise",
    summary="Raise an expert for a team",
    operation_id="raise_team_expert",
    dependencies=[Depends(enforce_payment_paywall)],
    responses={409: {"description": "The team has as many experts as it may"}},
)
async def raise_team_expert(
    org_id: str, ws_id: str, request: RaiseForTeamRequest, user_id: Caller
) -> TeamExpertDetail:
    """Create a blank expert that the team owns."""
    try:
        expert_id = await team_expert_hiring.raise_for_team(
            user_id, org_id, ws_id, request
        )
    except ExpertLimitExceededError as e:
        raise _active_limit(e) from e
    except RaisedExpertLifetimeLimitExceededError as e:
        raise HTTPException(
            409, detail={"code": "raised_expert_lifetime_limit", "limit": e.limit}
        ) from e
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@router.get(
    "/{expert_id}", summary="Get a team's expert", operation_id="get_team_expert"
)
async def get_team_expert(
    org_id: str, ws_id: str, expert_id: str, user_id: Caller
) -> TeamExpertDetail:
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@router.patch(
    "/{expert_id}/profile",
    summary="Change a team expert's profile",
    operation_id="update_team_expert_profile",
    responses={
        409: {
            "model": TeamExpertProfileRefusal,
            "description": "Somebody saved others since `soul_version`",
        }
    },
)
async def update_team_expert_profile(
    org_id: str,
    ws_id: str,
    expert_id: str,
    request: TeamExpertProfileUpdate,
    user_id: Caller,
) -> TeamExpertDetail:
    await team_experts.update_profile(user_id, org_id, ws_id, expert_id, request)
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@router.patch(
    "/{expert_id}/avatar",
    summary="Change a team expert's picture",
    operation_id="update_team_expert_avatar",
)
async def update_team_expert_avatar(
    org_id: str,
    ws_id: str,
    expert_id: str,
    request: TeamExpertAvatarUpdate,
    user_id: Caller,
) -> TeamExpertDetail:
    await team_experts.update_avatar(
        user_id, org_id, ws_id, expert_id, request.avatar_url
    )
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@router.patch(
    "/{expert_id}/budget",
    summary="Change a team expert's budgets",
    operation_id="update_team_expert_budget",
)
async def update_team_expert_budget(
    org_id: str,
    ws_id: str,
    expert_id: str,
    request: TeamExpertBudgetUpdate,
    user_id: Caller,
) -> TeamExpertDetail:
    await team_experts.update_budget(user_id, org_id, ws_id, expert_id, request)
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@router.patch(
    "/{expert_id}/mode",
    summary="Change the approval mode of a team expert's new chats",
    operation_id="update_team_expert_mode",
)
async def update_team_expert_mode(
    org_id: str,
    ws_id: str,
    expert_id: str,
    request: ExpertModeUpdate,
    user_id: Caller,
) -> TeamExpertDetail:
    """Whoever manages the team's experts sets it, for every member's new chats."""
    await team_experts.update_mode(
        user_id, org_id, ws_id, expert_id, request.autopilot_mode
    )
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@router.post(
    "/{expert_id}/workflows",
    summary="Add a workflow to a team's expert",
    operation_id="add_team_expert_workflow",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def add_team_expert_workflow(
    org_id: str,
    ws_id: str,
    expert_id: str,
    request: AddTeamExpertWorkflowRequest,
    user_id: Caller,
) -> TeamExpertWorkflowAdded:
    """Add a marketplace workflow, or one the team owns. One that the expert has
    already, in whichever version, stays as it is (`already_there`)."""
    if request.store_listing_version_id:
        added = await team_expert_workflows.add_marketplace_workflow(
            user_id, org_id, ws_id, expert_id, request.store_listing_version_id
        )
    elif request.library_agent_id:
        added = await team_expert_workflows.add_team_workflow(
            user_id, org_id, ws_id, expert_id, request.library_agent_id
        )
    else:
        # The request's own check refuses it; this is for the type checker.
        raise ValueError("The request names no workflow")
    detail = await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)
    return TeamExpertWorkflowAdded(
        **dict(detail), workflow_id=added.row.id, already_there=added.already_there
    )


@router.delete(
    "/{expert_id}/workflows/{workflow_id}",
    summary="Remove a workflow from a team's expert",
    operation_id="remove_team_expert_workflow",
    status_code=204,
)
async def remove_team_expert_workflow(
    org_id: str, ws_id: str, expert_id: str, workflow_id: str, user_id: Caller
) -> None:
    await team_expert_workflows.remove_workflow(
        user_id, org_id, ws_id, expert_id, workflow_id
    )


@router.get(
    "/{expert_id}/connections",
    summary="List a team expert's connections",
    operation_id="list_team_expert_connections",
)
async def list_team_expert_connections(
    org_id: str, ws_id: str, expert_id: str, user_id: Caller
) -> TeamExpertConnectionList:
    return await team_expert_grants.list_connections(user_id, org_id, ws_id, expert_id)


@router.post(
    "/{expert_id}/connections",
    summary="Give a team's expert a connection",
    operation_id="give_team_expert_connection",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def give_team_expert_connection(
    org_id: str,
    ws_id: str,
    expert_id: str,
    request: GiveTeamExpertConnectionRequest,
    user_id: Caller,
) -> TeamExpertConnectionList:
    """Give it one of the team's or the organization's own connections."""
    await team_expert_grants.grant_connection(
        user_id, org_id, ws_id, expert_id, request.credential_id
    )
    return await team_expert_grants.list_connections(user_id, org_id, ws_id, expert_id)


@router.delete(
    "/{expert_id}/connections/{credential_id}",
    summary="Take a connection from a team's expert",
    operation_id="take_team_expert_connection",
    status_code=204,
)
# With organizations off for them, whoever manages the experts can still take
# back what they gave.
@org_rollout_cleanup
async def take_team_expert_connection(
    org_id: str,
    ws_id: str,
    expert_id: str,
    credential_id: str,
    user_id: Annotated[str, Security(member_in_organization)],
) -> None:
    await team_expert_grants.revoke_connection(
        user_id, org_id, ws_id, expert_id, credential_id
    )


@router.get(
    "/{expert_id}/routines",
    summary="List a team expert's routines",
    operation_id="list_team_expert_routines",
)
async def list_team_expert_routines(
    org_id: str, ws_id: str, expert_id: str, user_id: Caller
) -> TeamExpertRoutineList:
    """What it does on its own, on or off. For the team, and for the organization's
    owner and admins."""
    return await team_expert_routines.list_team_routines(
        user_id, org_id, ws_id, expert_id
    )


@router.post(
    "/{expert_id}/routines",
    summary="Add a routine to a team's expert",
    operation_id="add_team_expert_routine",
    dependencies=[Depends(enforce_payment_paywall)],
    responses={400: {"description": "Its times don't work"}},
)
async def add_team_expert_routine(
    org_id: str,
    ws_id: str,
    expert_id: str,
    request: AddTeamExpertRoutineRequest,
    user_id: Caller,
) -> TeamExpertRoutine:
    """It starts switched off."""
    return await team_expert_routines.add_team_routine(
        user_id, org_id, ws_id, expert_id, request, routine_id=str(uuid.uuid4())
    )


@router.patch(
    "/{expert_id}/routines/{routine_id}",
    summary="Change a team expert's routine",
    operation_id="update_team_expert_routine",
    response_model=TeamExpertRoutineChanged,
    responses={
        400: {"description": "Its times don't work"},
        409: {
            "model": TeamExpertRoutineRefusal,
            "description": "It has changed since `version`",
        },
    },
)
async def update_team_expert_routine(
    org_id: str,
    ws_id: str,
    expert_id: str,
    routine_id: str,
    request: ChangeTeamExpertRoutineRequest,
    user_id: Caller,
) -> TeamExpertRoutineChanged | JSONResponse:
    """New instructions or a new time make the caller responsible for a routine that
    is on."""
    place = (user_id, org_id, ws_id, expert_id)
    try:
        return await team_expert_routines.change_team_routine(
            *place, routine_id, request
        )
    except RoutineChangedError as e:
        return await _as_it_is_now(e, *place, routine_id)


@router.post(
    "/{expert_id}/routines/{routine_id}/enable",
    summary="Switch a team expert's routine on",
    operation_id="enable_team_expert_routine",
    dependencies=[Depends(enforce_payment_paywall)],
    response_model=TeamExpertRoutineSwitchedOn,
    responses={
        400: {"description": "Its times don't work, e.g. one that has passed"},
        409: {
            "model": TeamExpertRoutineRefusal,
            "description": "It has questions to answer first, or has changed",
        },
    },
)
async def enable_team_expert_routine(
    org_id: str,
    ws_id: str,
    expert_id: str,
    routine_id: str,
    user_id: Caller,
    request: SwitchTeamExpertRoutineOnRequest | None = None,
) -> TeamExpertRoutineSwitchedOn | JSONResponse:
    """The caller becomes responsible for it, also when it was on already."""
    try:
        return await team_expert_routines.switch_team_routine_on(
            user_id,
            org_id,
            ws_id,
            expert_id,
            routine_id,
            connection_ids=request.connection_ids if request else None,
            version=request.version if request else None,
            run_at=request.run_at if request else None,
            hand_over_id=request.hand_over_id if request else None,
        )
    except RoutineChangedError as e:
        return await _as_it_is_now(e, user_id, org_id, ws_id, expert_id, routine_id)
    except RoutineUnansweredAsksError as e:
        raise HTTPException(409, detail=str(e)) from e


_OVER: dict[int | str, dict[str, Any]] = {
    409: {
        "model": TeamExpertRoutineRefusal,
        "description": "The question or the routine isn't as it was shown any more",
    }
}


@router.get(
    "/{expert_id}/routines/{routine_id}/hand-over",
    summary="List who can take a team expert's routine over",
    operation_id="list_team_expert_routine_takers",
)
async def list_team_expert_routine_takers(
    org_id: str, ws_id: str, expert_id: str, routine_id: str, user_id: Caller
) -> TeamRoutineTakers:
    """Everybody but the caller who manages the team's experts. For those who do."""
    return await team_routine_hand_over.list_takers(
        user_id, org_id, ws_id, expert_id, routine_id
    )


@router.post(
    "/{expert_id}/routines/{routine_id}/hand-over",
    summary="Ask a colleague to take a team expert's routine over",
    operation_id="ask_to_take_over_team_expert_routine",
    dependencies=[Depends(enforce_payment_paywall)],
    response_model=TeamExpertRoutine,
    responses={400: {"description": "That person can't take it over"}, **_OVER},
)
async def ask_to_take_over_team_expert_routine(
    org_id: str,
    ws_id: str,
    expert_id: str,
    routine_id: str,
    request: AskToTakeOverRequest,
    user_id: Caller,
) -> TeamExpertRoutine | JSONResponse:
    """For whoever is responsible for it, which they stay until the colleague agrees:
    that is switching it on with `hand_over_id`."""
    place = (user_id, org_id, ws_id, expert_id, routine_id)
    try:
        return await team_routine_hand_over.ask_to_take_over(
            *place, request.user_id, request.version
        )
    except RoutineChangedError as e:
        return await _as_it_is_now(e, *place)


# Without the plan's check, as both only end the question.
@router.post(
    "/{expert_id}/routines/{routine_id}/hand-over/{hand_over_id}/take-back",
    summary="Take back a question about a team expert's routine",
    operation_id="take_back_team_expert_routine_hand_over",
    response_model=TeamExpertRoutine,
    responses=_OVER,
)
async def take_back_team_expert_routine_hand_over(
    org_id: str,
    ws_id: str,
    expert_id: str,
    routine_id: str,
    hand_over_id: str,
    user_id: Caller,
) -> TeamExpertRoutine | JSONResponse:
    """For the one who asked."""
    place = (user_id, org_id, ws_id, expert_id, routine_id)
    try:
        return await team_routine_hand_over.take_question_back(*place, hand_over_id)
    except RoutineChangedError as e:
        return await _as_it_is_now(e, *place)


@router.post(
    "/{expert_id}/routines/{routine_id}/hand-over/{hand_over_id}/decline",
    summary="Decline to take a team expert's routine over",
    operation_id="decline_team_expert_routine_hand_over",
    response_model=TeamExpertRoutine,
    responses=_OVER,
)
async def decline_team_expert_routine_hand_over(
    org_id: str,
    ws_id: str,
    expert_id: str,
    routine_id: str,
    hand_over_id: str,
    user_id: Caller,
) -> TeamExpertRoutine | JSONResponse:
    """For the one who was asked. The routine stays with the one who asked."""
    place = (user_id, org_id, ws_id, expert_id, routine_id)
    try:
        return await team_routine_hand_over.decline_to_take_over(*place, hand_over_id)
    except RoutineChangedError as e:
        return await _as_it_is_now(e, *place)


@router.post(
    "/{expert_id}/routines/{routine_id}/disable",
    summary="Switch a team expert's routine off",
    operation_id="disable_team_expert_routine",
)
async def disable_team_expert_routine(
    org_id: str, ws_id: str, expert_id: str, routine_id: str, user_id: Caller
) -> TeamExpertRoutine:
    """Also for the organization's owner and admins, in the team or not."""
    return await team_expert_routines.switch_team_routine_off(
        user_id, org_id, ws_id, expert_id, routine_id
    )


@router.get(
    "/{expert_id}/runs",
    summary="List the runs of a team expert's routines",
    operation_id="list_team_expert_runs",
)
async def list_team_expert_runs(
    org_id: str,
    ws_id: str,
    expert_id: str,
    user_id: Caller,
    routine_id: Annotated[
        str | None, Query(description="Only the runs of this routine.")
    ] = None,
    before: Annotated[
        str | None, Query(description="Only runs older than the one with this id.")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 20,
) -> TeamExpertRunList:
    """What it did on its own, newest first, and what it found. For the team."""
    return await team_routine_reading.list_team_runs(
        user_id,
        org_id,
        ws_id,
        expert_id,
        routine_id=routine_id,
        before=before,
        limit=limit,
    )


@router.get(
    "/{expert_id}/runs/count",
    summary="Count the runs of a team expert's routines",
    operation_id="count_team_expert_runs",
)
async def count_team_expert_runs(
    org_id: str,
    ws_id: str,
    expert_id: str,
    user_id: Caller,
    since: Annotated[
        AwareDatetime,
        Query(description="With its time zone, e.g. where the reader's week began."),
    ],
) -> TeamExpertRunCount:
    """How often it worked on its own since then, or should have. For the team."""
    return await team_routine_reading.count_team_runs(
        user_id, org_id, ws_id, expert_id, since
    )


# Declared after /runs/count, or "count" would match as a run_id.
@router.get(
    "/{expert_id}/runs/{run_id}",
    summary="Get a run of a team expert's routine",
    operation_id="get_team_expert_run",
    responses={
        404: {"description": "No such run of the expert, or the caller can't see it"}
    },
)
async def get_team_expert_run(
    org_id: str, ws_id: str, expert_id: str, run_id: str, user_id: Caller
) -> TeamExpertRun:
    """One run by its id, as the list has it. For the team."""
    return await team_routine_reading.get_team_run(
        user_id, org_id, ws_id, expert_id, run_id
    )


@router.get(
    "/{expert_id}/runs/{session_id}/messages",
    summary="Read a run of a team expert's routine",
    operation_id="read_team_expert_run",
)
async def read_team_expert_run(
    org_id: str,
    ws_id: str,
    expert_id: str,
    session_id: str,
    user_id: Caller,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    before_sequence: Annotated[
        int | None, Query(description="Only messages before this one.")
    ] = None,
) -> SharedChatMessagesPage:
    """What was said and done in it. For the team, and to read only: nobody writes in a
    run."""
    return await team_routine_reading.read_team_run(
        user_id,
        org_id,
        ws_id,
        expert_id,
        session_id,
        limit=limit,
        before_sequence=before_sequence,
    )


@router.delete(
    "/{expert_id}/routines/{routine_id}",
    summary="Remove a team expert's routine",
    operation_id="remove_team_expert_routine",
    status_code=204,
    response_class=Response,
    responses={
        409: {
            "model": TeamExpertRoutineRefusal,
            "description": "It has changed since `version`",
        }
    },
)
async def remove_team_expert_routine(
    org_id: str,
    ws_id: str,
    expert_id: str,
    routine_id: str,
    user_id: Caller,
    version: Annotated[
        str | None,
        Query(
            max_length=64,
            description="The routine's version that was shown. It stays if it has "
            "changed since.",
        ),
    ] = None,
) -> Response:
    """For good: one that came with the expert doesn't come back either."""
    place = (user_id, org_id, ws_id, expert_id)
    try:
        await team_expert_routines.remove_team_routine(*place, routine_id, version)
    except RoutineChangedError as e:
        return await _as_it_is_now(e, *place, routine_id)
    return Response(status_code=204)


async def _as_it_is_now(
    refused: RoutineChangedError,
    user_id: str,
    org_id: str,
    ws_id: str,
    expert_id: str,
    routine_id: str,
) -> JSONResponse:
    """The refusal, with the routine as the list shows it to the caller now."""
    listed = await team_expert_routines.list_team_routines(
        user_id, org_id, ws_id, expert_id
    )
    now = next((each for each in listed.routines if each.id == routine_id), None)
    refusal = TeamExpertRoutineRefusal(
        detail=str(refused), code="routine_changed", routine=now
    )
    return JSONResponse(refusal.model_dump(mode="json"), status_code=409)


@router.post(
    "/{expert_id}/pause",
    summary="Pause a team's expert",
    operation_id="pause_team_expert",
)
async def pause_team_expert(
    org_id: str, ws_id: str, expert_id: str, user_id: Caller
) -> TeamExpertDetail:
    """It runs no routine, workflow or paid tool until it is resumed. Also for the
    organization's owner and admins, in the team or not."""
    await team_experts.pause(user_id, org_id, ws_id, expert_id)
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@router.post(
    "/{expert_id}/resume",
    summary="Resume a team's expert",
    operation_id="resume_team_expert",
    dependencies=[Depends(enforce_payment_paywall)],
)
async def resume_team_expert(
    org_id: str, ws_id: str, expert_id: str, user_id: Caller
) -> TeamExpertDetail:
    """Its limits count from zero again, as for one's own expert."""
    async with _spend_counters():
        await team_expert_spending.resume(user_id, org_id, ws_id, expert_id)
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@router.post(
    "/{expert_id}/budget/reset",
    summary="Reset one of a team expert's spending limits",
    operation_id="reset_team_expert_budget_window",
    dependencies=[Depends(enforce_payment_paywall)],
    responses={503: {"description": "Could not reach the spend counter"}},
)
async def reset_team_expert_budget_window(
    org_id: str,
    ws_id: str,
    expert_id: str,
    request: ExpertBudgetReset,
    user_id: Caller,
) -> TeamExpertDetail:
    """The limit counts from zero again, and the weekly one also ends the pause
    it caused. Billing is unaffected."""
    async with _spend_counters():
        await team_expert_spending.restart_window(
            user_id, org_id, ws_id, expert_id, request.window
        )
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@router.post(
    "/{expert_id}/spending/approve",
    summary="Let a team's expert spend past the approval threshold",
    operation_id="approve_team_expert_spending",
    dependencies=[Depends(enforce_payment_paywall)],
    responses={503: {"description": "Could not reach the spend counter"}},
)
async def approve_team_expert_spending(
    org_id: str, ws_id: str, expert_id: str, user_id: Caller
) -> TeamExpertDetail:
    """For every member's work with it, until the week or day the threshold
    counts ends. Its limits still hold."""
    async with _spend_counters():
        await team_expert_spending.approve_more(user_id, org_id, ws_id, expert_id)
    return await team_experts.get_team_expert(user_id, org_id, ws_id, expert_id)


@asynccontextmanager
async def _spend_counters() -> AsyncIterator[None]:
    try:
        yield
    except BudgetResetFailedError as e:
        raise HTTPException(503, detail=_TRY_AGAIN) from e


_TRY_AGAIN = "Could not reach the expert's spend counter. Try again."


@router.delete(
    "/{expert_id}",
    summary="Archive a team's expert",
    operation_id="archive_team_expert",
    status_code=204,
)
async def archive_team_expert(
    org_id: str, ws_id: str, expert_id: str, user_id: Caller
) -> None:
    """Also for the organization's owner and admins, in the team or not."""
    await team_experts.archive(user_id, org_id, ws_id, expert_id)


def _active_limit(e: ExpertLimitExceededError) -> HTTPException:
    return HTTPException(409, detail={"code": "active_expert_limit", "limit": e.limit})
