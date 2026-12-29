"""What the routine tools answer and share, for a person's routines and a team's."""

from datetime import datetime, timedelta, timezone

from backend.api.features.experts.models import ExpertRoutine
from backend.api.features.experts.team_expert_models import TeamExpertRoutine

from .models import ResponseType, ToolResponseBase

# The shortest deferral ``schedule_followup`` accepts, kept identical so the
# two tools cannot disagree about what "soon" means.
MIN_DELAY_SECONDS = 60


class RoutinesResponse(ToolResponseBase):
    type: ResponseType = ResponseType.ROUTINES
    expert_id: str | None = None
    routines: list[ExpertRoutine] | list[TeamExpertRoutine]


class RoutineResponse(ToolResponseBase):
    type: ResponseType = ResponseType.ROUTINE
    expert_id: str | None = None
    routine: ExpertRoutine | TeamExpertRoutine


def run_at_after(delay_seconds: int | None) -> datetime | None:
    if delay_seconds is None:
        return None
    if delay_seconds < MIN_DELAY_SECONDS:
        raise ValueError(f"`delay_seconds` must be at least {MIN_DELAY_SECONDS}.")
    return datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)
