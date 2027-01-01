"""Why a team's expert is paused and who paused it, for its page and for Home."""

from datetime import datetime

import prisma.models
from prisma.types import AuditLogWhereInput

from backend.api.features.experts.scheduling import (
    effective_weekly_budget,
    is_weekly_budget_pause,
)
from backend.api.features.experts.team_expert_models import PauseOfTeamExpert
from backend.data.expert_spend import read_spends


async def pauses_of(
    rows: list[prisma.models.Expert], now: datetime | None = None
) -> dict[str, PauseOfTeamExpert]:
    """Of those of *rows*, teams' experts, that are paused, by the expert's id. In as
    many reads for many as for one."""
    paused = {row.id: row for row in rows if row.schedulesPausedAt is not None}
    if not paused:
        return {}
    # The newest of each, which comes last.
    events = {
        event.expertId: event
        for event in await prisma.models.ExpertPauseEvent.prisma().find_many(
            where={"expertId": {"in": list(paused)}, "clearedAt": None},
            order={"createdAt": "asc"},
        )
    }
    over = [id for id, event in events.items() if is_weekly_budget_pause(event)]
    spends = await read_spends(over, "week", now)
    by_hand = await _by_hand([events[id] for id in events if id not in spends])
    return {
        id: (
            PauseOfTeamExpert(
                why="weekly_budget",
                used=spends[id].spent or 0,
                weekly_budget=effective_weekly_budget(row),
            )
            if id in spends
            else by_hand.get(id, PauseOfTeamExpert(why="by_hand"))
        )
        for id, row in paused.items()
    }


async def _by_hand(
    events: list[prisma.models.ExpertPauseEvent],
) -> dict[str, PauseOfTeamExpert]:
    """Who began each pause of *events*, of those that are on record. That is written
    just before the pause, in one transaction. `schedulesPausedAt` can be later than
    both: their times are when that began."""
    if not events:
        return {}
    began: list[AuditLogWhereInput] = [
        {"entityId": event.expertId, "createdAt": {"gte": event.createdAt}}
        for event in events
    ]
    records = {
        record.entityId: record
        for record in await prisma.models.AuditLog.prisma().find_many(
            where={
                "entityType": "Expert",
                "action": "TEAM_EXPERT_PAUSED",
                "OR": began,
            },
            order={"createdAt": "asc"},
        )
    }
    people = {
        person.id: person
        for person in await prisma.models.User.prisma().find_many(
            where={"id": {"in": [record.actorUserId for record in records.values()]}}
        )
    }
    return {
        str(expert_id): _paused_by(record, people.get(record.actorUserId))
        for expert_id, record in records.items()
    }


def _paused_by(
    record: prisma.models.AuditLog, person: prisma.models.User | None
) -> PauseOfTeamExpert:
    details = record.afterJson if isinstance(record.afterJson, dict) else {}
    return PauseOfTeamExpert(
        why="by_hand",
        paused_by_user_id=record.actorUserId,
        paused_by_name=(person.name or None) if person else None,
        from_outside_the_team=bool(details.get("fromOutsideTheTeam")),
    )
