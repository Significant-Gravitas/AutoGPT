"""``list_routines`` and ``schedule_routine`` in a chat with a team's expert.

Every member may see its routines there. Setting one up is for whoever manages the
team's experts (``api/features/experts/team_expert_routines.py``); anyone else is
told so.
"""

import uuid
from typing import Any

from pydantic import ValidationError

from backend.api.features.experts.team_expert_models import (
    AddTeamExpertRoutineRequest,
    ChangeTeamExpertRoutineRequest,
    TeamExpertRoutine,
)
from backend.data.db_accessors import (
    team_expert_connections_db,
    team_expert_routines_db,
)
from backend.data.entitlement import require_entitlement
from backend.integrations.credential_scope import TeamExpertActor
from backend.integrations.service_identity import (
    credential_display_name,
    service_for_credential,
)
from backend.util.exceptions import (
    ApprovalsOffError,
    ApprovalsUnreadError,
    NotAuthorizedError,
    NotFoundError,
    RoutineTimePassedError,
    RoutineUnansweredAsksError,
    UserPaywalledError,
)

from .models import ErrorResponse, ToolResponseBase
from .routine_responses import RoutineResponse, RoutinesResponse, run_at_after

ALWAYS_A_NEW_CHAT = (
    "A routine of a team's expert starts a new chat for each run. Leave out "
    "'session_mode' and 'session_id'."
)
NEW_TIME = "Ask the user for a new time and pass it as 'delay_seconds'."
WHICH_CONNECTIONS = (
    "Name each connection the routine may use in 'integrations': by its service, or by "
    "its id where the expert has several to one service. It has: {has}."
)


async def list_for_team(
    team: TeamExpertActor, session_id: str | None
) -> ToolResponseBase:
    listed = await team_expert_routines_db().list_team_routines(
        team.user_id, team.organization_id, team.team_id, team.expert_id
    )
    on = [routine for routine in listed.routines if routine.enabled]
    theirs = sum(1 for routine in on if routine.responsible_user_id == team.user_id)
    who = (
        "The user can set them up here."
        if listed.permissions.can_manage
        else "Only someone who manages the team's experts can set them up, which the "
        "user doesn't."
    )
    return RoutinesResponse(
        message=(
            f"{len(listed.routines)} routine(s); {len(on)} switched on, {theirs} of "
            f"them by the user, who is responsible for those. {who}"
        ),
        expert_id=team.expert_id,
        routines=listed.routines,
        session_id=session_id,
    )


async def schedule_for_team(
    team: TeamExpertActor,
    session_id: str | None,
    routine_id: str,
    enabled: bool,
    given: dict[str, Any],
) -> ToolResponseBase:
    """Add or change a routine, and switch it on or off."""

    def refused(message: str, error: str) -> ErrorResponse:
        return ErrorResponse(message=message, error=error, session_id=session_id)

    mode = str(given.get("session_mode") or "FRESH").upper()
    if given.get("session_id") or mode != "FRESH":
        return refused(ALWAYS_A_NEW_CHAT, "session_mode_not_available")
    connections = None
    if enabled:
        connections = await _named_connections(team, given)
        if isinstance(connections, str):
            return refused(connections, "which_connections")
    try:
        if enabled or not routine_id:
            # As the routes ask: work that runs on its own needs a plan.
            await require_entitlement(
                team.user_id, team.organization_id, action="set up routines"
            )
        routine, message = await _apply(team, routine_id, enabled, given, connections)
    except UserPaywalledError as e:
        return refused(str(e), "subscription_required")
    except NotAuthorizedError:
        return refused(
            "The user doesn't manage the team's experts, so nothing changed. Say so "
            "plainly. Someone who does can set this up, here or on your page.",
            "not_a_manager",
        )
    except (ApprovalsOffError, ApprovalsUnreadError) as e:
        return refused(str(e), e.code)
    except RoutineUnansweredAsksError as e:
        return refused(str(e), "unanswered_asks")
    except NotFoundError:
        return refused(
            f"Routine '{routine_id}' was not found on this expert.",
            "routine_not_found",
        )
    except ValidationError as e:
        problems = "; ".join(str(problem["msg"]) for problem in e.errors())
        return refused(f"That routine is not valid: {problems}", "invalid_routine")
    except RoutineTimePassedError as e:
        return refused(f"{e} {NEW_TIME}", "invalid_schedule")
    except ValueError as e:
        return refused(f"That schedule is not valid: {e}", "invalid_schedule")
    return RoutineResponse(
        message=message,
        expert_id=team.expert_id,
        routine=routine,
        session_id=session_id,
    )


async def _named_connections(
    team: TeamExpertActor, given: dict[str, Any]
) -> list[str] | str | None:
    """The ids of the connections the call names for the routine, None when it says
    nothing about them, or what to say when they can't be told."""
    named = [str(name).strip().lower() for name in given.get("integrations") or []]
    grants = given.get("grants_credentials")
    if grants is False:
        return []
    if not named and not grants:
        return None
    shared = await team_expert_connections_db().list_team_expert_connections(
        team.user_id, team.expert_id
    )
    services = {
        s.credentials.id: {
            str(s.credentials.provider).lower(),
            service_for_credential(s.credentials).service.lower(),
        }
        for s in shared
    }
    fits = [
        [id for id, called in services.items() if name == id or name in called]
        for name in named
    ]
    if named and all(len(ids) == 1 for ids in fits):
        return [id for ids in fits for id in ids]
    has = "; ".join(
        f"{credential_display_name(s.credentials)}, "
        f"{service_for_credential(s.credentials).service}, id {s.credentials.id}"
        for s in shared
    )
    return WHICH_CONNECTIONS.format(has=has or "none")


async def _apply(
    team: TeamExpertActor,
    routine_id: str,
    enabled: bool,
    given: dict[str, Any],
    connections: list[str] | None,
) -> tuple[TeamExpertRoutine, str]:
    """The routine as it is after the call, and what to say about it."""
    db = team_expert_routines_db()
    place = (team.user_id, team.organization_id, team.team_id, team.expert_id)
    named = {name: given.get(name) for name in ("title", "prompt", "crons")}
    named["run_at"] = run_at_after(given.get("delay_seconds"))
    if not routine_id:
        routine_id = str(uuid.uuid4())
        new = AddTeamExpertRoutineRequest.model_validate(named)
        if not enabled:
            added = await db.add_team_routine(*place, new, routine_id=routine_id)
            return added, f"'{added.title}' is switched off."
        switched = await db.add_team_routine_switched_on(
            *place, new, routine_id=routine_id, connection_ids=connections
        )
    else:
        wanted = ChangeTeamExpertRoutineRequest.model_validate(named)
        if not enabled:
            # The change first: whoever may only switch one off is refused it before
            # anything is done.
            if wanted.changed:
                await db.change_team_routine(*place, routine_id, wanted)
            off = await db.switch_team_routine_off(*place, routine_id)
            return off, f"'{off.title}' is switched off."
        switched = await db.switch_team_routine_on(
            *place, routine_id, wanted, connection_ids=connections
        )
    when = (
        f"{', '.join(switched.routine.crons)} in {switched.routine.timezone}"
        if switched.routine.crons
        else f"once at {switched.routine.run_at:%Y-%m-%d %H:%M} UTC"
    )
    message = (
        f"'{switched.routine.title}' is on: {when}, in a new chat each time. Tell the "
        f"user: {switched.notice}"
    )
    return switched.routine, message
