"""Why a team's expert is paused and who paused it, for its page and for Home."""

import prisma.models
from prisma.types import AuditLogWhereInput

from backend.api.features.experts.scheduling import (
    effective_weekly_budget,
    is_weekly_budget_pause,
    open_pause,
)
from backend.api.features.experts.team_expert_models import PauseOfTeamExpert
from backend.data.expert_spend import get_weekly_spend


async def pause_of(row: prisma.models.Expert) -> PauseOfTeamExpert | None:
    """Of *row*, a team's expert, or None while it isn't paused."""
    if row.schedulesPausedAt is None:
        return None
    event = await open_pause(row.id)
    if is_weekly_budget_pause(event):
        return PauseOfTeamExpert(
            why="weekly_budget",
            used=await get_weekly_spend(row.id),
            weekly_budget=effective_weekly_budget(row),
        )
    pause = await _by_hand(event) if event else None
    if pause is None:
        return PauseOfTeamExpert(why="by_hand")
    person = await prisma.models.User.prisma().find_unique(
        where={"id": pause.actorUserId}
    )
    details = pause.afterJson if isinstance(pause.afterJson, dict) else {}
    return PauseOfTeamExpert(
        why="by_hand",
        paused_by_user_id=pause.actorUserId,
        paused_by_name=(person.name or None) if person else None,
        from_outside_the_team=bool(details.get("fromOutsideTheTeam")),
    )


async def _by_hand(
    event: prisma.models.ExpertPauseEvent,
) -> prisma.models.AuditLog | None:
    """The record of whoever began the pause of *event*, which is written just before
    it, in one transaction. `schedulesPausedAt` can be later than both: their times are
    when that began."""
    began: AuditLogWhereInput = {
        "entityType": "Expert",
        "entityId": event.expertId,
        "action": "TEAM_EXPERT_PAUSED",
        "createdAt": {"gte": event.createdAt},
    }
    return await prisma.models.AuditLog.prisma().find_first(
        where=began, order={"createdAt": "desc"}
    )
