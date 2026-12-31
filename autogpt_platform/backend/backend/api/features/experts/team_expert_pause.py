"""Why a team's expert is paused and who paused it, for its page and for Home."""

import prisma.models
from prisma.types import AuditLogWhereInput

from backend.api.features.experts.scheduling import (
    effective_weekly_budget,
    has_open_weekly_budget_pause,
)
from backend.api.features.experts.team_expert_models import PauseOfTeamExpert
from backend.data.expert_spend import get_weekly_spend


async def pause_of(row: prisma.models.Expert) -> PauseOfTeamExpert | None:
    """Of *row*, a team's expert, or None while it isn't paused."""
    if row.schedulesPausedAt is None:
        return None
    if await has_open_weekly_budget_pause(row.id):
        return PauseOfTeamExpert(
            why="weekly_budget",
            used=await get_weekly_spend(row.id),
            weekly_budget=effective_weekly_budget(row),
        )
    pause = await _by_hand(row.id)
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


async def _by_hand(expert_id: str) -> prisma.models.AuditLog | None:
    """The record of whoever began the pause it is in."""
    # Written just before the audit row, in one transaction. `schedulesPausedAt` can be
    # later than both: their times are when that began.
    open_pause = await prisma.models.ExpertPauseEvent.prisma().find_first(
        where={"expertId": expert_id, "clearedAt": None}, order={"createdAt": "desc"}
    )
    if open_pause is None:
        return None
    began: AuditLogWhereInput = {
        "entityType": "Expert",
        "entityId": expert_id,
        "action": "TEAM_EXPERT_PAUSED",
        "createdAt": {"gte": open_pause.createdAt},
    }
    return await prisma.models.AuditLog.prisma().find_first(
        where=began, order={"createdAt": "desc"}
    )
