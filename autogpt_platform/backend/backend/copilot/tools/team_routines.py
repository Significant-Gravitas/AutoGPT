"""``list_routines`` and ``schedule_routine`` in a chat with a team's expert.

Every member may see its routines there. Setting one up is for whoever manages the
team's experts (``api/features/experts/team_expert_routines.py``); anyone else is
told so.
"""

import uuid
from typing import Any

from pydantic import ValidationError

from backend.api.features.experts.models import ExpertRoutine
from backend.api.features.experts.team_expert_models import (
    AddTeamExpertRoutineRequest,
    ChangeTeamExpertRoutineRequest,
    TeamExpertRoutine,
)
from backend.data.db_accessors import team_expert_routines_db
from backend.integrations.credential_scope import TeamExpertActor
from backend.util.exceptions import (
    NotAuthorizedError,
    NotFoundError,
    RoutineUnansweredAsksError,
)

from .models import ErrorResponse, ToolResponseBase
from .routine_responses import RoutineResponse, RoutinesResponse, run_at_after

ALWAYS_A_NEW_CHAT = (
    "A routine of a team's expert starts a new chat for each run. Leave out "
    "'session_mode' and 'session_id'."
)
NO_CONNECTIONS_YET = (
    "A routine of a team's expert can't use connections yet. Leave out "
    "'grants_credentials' and 'integrations', and tell the user."
)


async def list_for_team(
    team: TeamExpertActor, session_id: str | None
) -> ToolResponseBase:
    listed = await team_expert_routines_db().list_team_routines(
        team.user_id, team.organization_id, team.team_id, team.expert_id
    )
    on = sum(1 for routine in listed.routines if routine.enabled)
    who = (
        "The user can set them up here."
        if listed.permissions.can_manage
        else "Only someone who manages the team's experts can set them up, which the "
        "user doesn't."
    )
    return RoutinesResponse(
        message=f"{len(listed.routines)} routine(s); {on} switched on. {who}",
        expert_id=team.expert_id,
        routines=[_shown(routine) for routine in listed.routines],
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
    if given.get("grants_credentials") or given.get("integrations"):
        return refused(NO_CONNECTIONS_YET, "connections_not_available")
    try:
        routine, message = await _apply(team, routine_id, enabled, given)
    except NotAuthorizedError:
        return refused(
            "The user doesn't manage the team's experts, so nothing changed. Say so "
            "plainly. Someone who does can set this up, here or on your page.",
            "not_a_manager",
        )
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
    except ValueError as e:
        return refused(f"That schedule is not valid: {e}", "invalid_schedule")
    return RoutineResponse(
        message=message,
        expert_id=team.expert_id,
        routine=_shown(routine),
        session_id=session_id,
    )


async def _apply(
    team: TeamExpertActor, routine_id: str, enabled: bool, given: dict[str, Any]
) -> tuple[TeamExpertRoutine, str]:
    """The routine as it is after the call, and what to say about it."""
    db = team_expert_routines_db()
    place = (team.user_id, team.organization_id, team.team_id, team.expert_id)
    named = {name: given.get(name) for name in ("title", "prompt", "crons")}
    named["run_at"] = run_at_after(given.get("delay_seconds"))
    if not routine_id:
        routine = await db.add_team_routine(
            *place,
            AddTeamExpertRoutineRequest.model_validate(named),
            routine_id=str(uuid.uuid4()),
        )
    else:
        # Off before it is changed, so what is off from here on never ran changed.
        if not enabled:
            await db.switch_team_routine_off(*place, routine_id)
        wanted = ChangeTeamExpertRoutineRequest.model_validate(named)
        routine = await db.change_team_routine(*place, routine_id, wanted)
    if not enabled:
        return routine, f"'{routine.title}' is switched off."
    switched = await db.switch_team_routine_on(*place, routine.id)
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


def _shown(routine: TeamExpertRoutine) -> ExpertRoutine:
    return ExpertRoutine(
        id=routine.id,
        expert_id=routine.expert_id,
        title=routine.title,
        prompt=routine.prompt,
        crons=routine.crons,
        run_at=routine.run_at,
        asks=routine.asks,
        session_mode="FRESH",
        source="TEMPLATE" if routine.from_roster else "OWNER",
        enabled=routine.enabled,
    )
