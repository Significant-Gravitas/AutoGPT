"""What is reported about a team's limits on experts, so that somebody can talk to the
company before a limit stops it: once when a team comes near one, and each time somebody
is refused at one. See `docs/engineering/tracking-plan.md`."""

import asyncio
import logging

import prisma.models

from backend.api.features.experts.errors import TEAM_EXPERT_LIMITS, TeamExpertLimit
from backend.data.expert_access import TeamExpertStanding, team_experts_where
from backend.data.redis_client import get_redis_async
from backend.util.funnel_analytics import emit_funnel_event
from backend.util.posthog_events import PostHogEvent

logger = logging.getLogger(__name__)

NEAR_PERCENT = 80
REPORTED_FOR_SECONDS = 30 * 24 * 60 * 60
REPORT_TIMEOUT_SECONDS = 1


async def report_near_limits(user_id: str, standing: TeamExpertStanding) -> None:
    """Once *user_id*'s hire for the team is saved. A failure costs the report, never
    the hire."""
    try:
        await asyncio.wait_for(
            _report_near_limits(user_id, standing), timeout=REPORT_TIMEOUT_SECONDS
        )
    except Exception as e:
        logger.warning(f"Team {standing.team_id}'s expert limits not reported: {e!r}")


def report_limit_hit(
    user_id: str, standing: TeamExpertStanding, kind: TeamExpertLimit, count: int
) -> None:
    """*user_id* is refused another expert for the team."""
    _emit(PostHogEvent.TEAM_EXPERTS_LIMIT_HIT, user_id, standing, kind, count)


async def _report_near_limits(user_id: str, standing: TeamExpertStanding) -> None:
    experts = team_experts_where(standing)
    counts: dict[TeamExpertLimit, int] = {
        "at_work": await prisma.models.Expert.prisma().count(
            where={**experts, "isArchived": False}
        ),
        "made": await prisma.models.Expert.prisma().count(
            where={**experts, "sourceTemplateId": None}
        ),
    }
    for kind, count in counts.items():
        if count * 100 < TEAM_EXPERT_LIMITS[kind] * NEAR_PERCENT:
            continue
        redis = await get_redis_async()
        reported = near_limit_key(standing.team_id, kind)
        if await redis.exists(reported):
            continue
        # Kept only once it is on its way: a report sent twice, by two hires at once or
        # when this can't be kept, does less harm than one that is never sent.
        if _emit(PostHogEvent.TEAM_EXPERTS_NEAR_LIMIT, user_id, standing, kind, count):
            await redis.set(reported, "1", ex=REPORTED_FOR_SECONDS)


def near_limit_key(team_id: str, kind: TeamExpertLimit) -> str:
    """With the limit in it, so that a team is reported again near a higher one."""
    return f"team_experts_near_limit:{team_id}:{kind}:{TEAM_EXPERT_LIMITS[kind]}"


def _emit(
    event: PostHogEvent,
    user_id: str,
    standing: TeamExpertStanding,
    kind: TeamExpertLimit,
    count: int,
) -> bool:
    return emit_funnel_event(
        user_id,
        event,
        {
            "limit_kind": kind,
            "count": count,
            "limit": TEAM_EXPERT_LIMITS[kind],
            "team_id": standing.team_id,
            "organization_id": standing.organization_id,
        },
    )
