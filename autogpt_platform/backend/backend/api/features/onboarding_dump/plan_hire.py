"""The hire that follows the trial: the plan's team joins the user's.

``hire_plan`` settles the plan first, so the team hired is the one whose
tasks Home lists. The team joins the organization the request works in, as
any other hire does: a company's invitee onboarding there gets their team
there, under the company's plan. It is idempotent and never fails the request
for one bad template: whoever could not join is reported, and their tasks
read as Otto's on Home. Each call that hired anyone is sent to PostHog as
``plan_experts_hired``, and so is the first one to fail anyone.
"""

import asyncio
import logging

from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.api.features.experts.models import Expert
from backend.api.features.onboarding_dump import plan_service, suggested_tasks
from backend.api.features.onboarding_dump.models import RecommendedExpert
from backend.api.features.onboarding_dump.plan_models import (
    PlanHiredExpert,
    PlanHireFailure,
    PlanHireResponse,
)
from backend.data.redis_client import get_redis_async
from backend.util.exceptions import ConflictError, ExpertLimitExceededError
from backend.util.funnel_analytics import emit_funnel_event
from backend.util.posthog_events import PostHogEvent

logger = logging.getLogger(__name__)

_FAILURE_REPORTED_KEY = "onboarding_dump:plan_hire_failure_reported"
_FAILURE_REPORTED_TTL_SECONDS = 24 * 60 * 60
# The hires are done by then: an unreachable Redis must not hold their answer.
_FAILURE_CLAIM_TIMEOUT_SECONDS = 1.0


async def hire_plan(user_id: str, *, organization_id: str) -> PlanHireResponse:
    """Hire the plan's team into *organization_id*, skipping anyone already
    on it there.

    A second call hires nobody and reports the same people. One failed hire
    is reported and the rest go ahead; the active expert limit stops the
    hiring there, and everyone not yet hired is reported with it. A plan that
    could not be settled hires nobody and raises ``ConflictError``: its team
    is one the pipeline may still replace.
    """
    # Settled first: a team hired while the pipeline still runs is the one
    # whose tasks Home then lists, not a team a later plan would replace.
    plan = await plan_service.settle_plan(user_id, organization_id=organization_id)
    if not plan.ready:
        raise ConflictError("The plan is still changing, try again")
    team = plan.team
    active = _on_team(
        await suggested_tasks.roster_by_template(
            user_id, organization_id=organization_id
        )
    )
    outcome = _HireOutcome()
    for position, expert in enumerate(team):
        if expert.template_id in active:
            outcome.hired.append(active[expert.template_id])
            continue
        try:
            await _hire(user_id, expert, outcome, organization_id)
        except ExpertLimitExceededError:
            # Nobody else can join; teammates already on the team still are.
            for rest in team[position:]:
                if rest.template_id in active:
                    outcome.hired.append(active[rest.template_id])
                else:
                    outcome.failed.append(_failure(rest))
            break
    await _report(user_id, len(team), outcome)
    return PlanHireResponse(hired=outcome.hired, failed=outcome.failed)


class _HireOutcome(BaseModel):
    hired: list[PlanHiredExpert] = []
    failed: list[PlanHireFailure] = []
    # How many of ``hired`` this call put on the team.
    joined: int = 0


async def _hire(
    user_id: str,
    expert: RecommendedExpert,
    outcome: _HireOutcome,
    organization_id: str,
) -> None:
    """Hire one teammate into *organization_id*, recording it in
    ``outcome``. A failed hire is recorded there; only the active expert
    limit, which stops the whole hire, is raised."""
    try:
        result = await experts_db.hire_expert(
            user_id,
            expert.template_id,
            None,
            surface="onboarding",
            via="plan",
            organization_id=organization_id,
        )
    except ExpertLimitExceededError:
        raise
    except Exception as e:
        logger.warning(f"Plan hire of {expert.template_id} failed: {e}")
        outcome.failed.append(_failure(expert))
        return
    # Counted from the hire itself: with the roster unread, or a second call
    # racing this one, a teammate already on the team reaches here too.
    outcome.joined += result.joined
    outcome.hired.append(
        PlanHiredExpert(
            template_id=expert.template_id,
            expert_id=result.expert.id,
            name=result.expert.name,
        )
    )


async def _report(user_id: str, team_size: int, outcome: _HireOutcome) -> None:
    """Log the hire, and send ``plan_experts_hired`` when it hired anyone or is
    the first to fail anyone: a repeat that finds the whole team on it, or the
    same people still unable to join, sends nothing."""
    joined, failed = outcome.joined, len(outcome.failed)
    already = len(outcome.hired) - joined
    logger.info(
        f"Brain dump plan hire for user {user_id}: {team_size} in the team, "
        f"{joined} joined, {already} already on it, {failed} failed"
    )
    is_first_failure = failed > 0 and await _claim_failure_report(user_id)
    if joined or is_first_failure:
        emit_funnel_event(
            user_id,
            PostHogEvent.PLAN_EXPERTS_HIRED,
            {"hired": joined, "already_on_team": already, "failed": failed},
        )


async def _claim_failure_report(user_id: str) -> bool:
    """Whether this call is the first to report a failed hire. Fails open: a
    Redis blip costs a duplicate event, never a missing one."""
    try:
        return await asyncio.wait_for(
            _set_failure_claim(user_id), timeout=_FAILURE_CLAIM_TIMEOUT_SECONDS
        )
    except Exception as e:
        logger.warning(f"Plan hire failure claim unavailable, reporting anyway: {e!r}")
        return True


async def _set_failure_claim(user_id: str) -> bool:
    redis = await get_redis_async()
    return bool(
        await redis.set(
            f"{_FAILURE_REPORTED_KEY}:{user_id}",
            "1",
            nx=True,
            ex=_FAILURE_REPORTED_TTL_SECONDS,
        )
    )


def _on_team(roster: dict[str, Expert]) -> dict[str, PlanHiredExpert]:
    return {
        template_id: PlanHiredExpert(
            template_id=template_id, expert_id=expert.id, name=expert.name
        )
        for template_id, expert in roster.items()
    }


def _failure(expert: RecommendedExpert) -> PlanHireFailure:
    return PlanHireFailure(template_id=expert.template_id, name=expert.name)
