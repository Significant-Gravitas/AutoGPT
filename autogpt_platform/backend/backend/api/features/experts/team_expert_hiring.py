"""Hiring or raising an expert for a team, which then owns it.

The team hires each roster template once: hiring it again brings the same
expert back, or finishes a setup that failed. It counts against the team's
own caps, the same numbers as a person's. Setup installs the template's
workflows, and its routines switched off. Its skills and schedules need the team
to own those too.
"""

import logging
from typing import Literal

import prisma.models
from prisma.enums import (
    ExpertSetupStatus,
    OwnerType,
    ResourceVisibility,
)
from prisma.types import ExpertCreateInput

from backend.api.features.experts.avatar_catalog import is_builtin_avatar_url
from backend.api.features.experts.errors import (
    TEAM_EXPERT_LIMITS,
    ExpertLimitExceededError,
    ExpertTemplateNotFoundError,
    RaisedExpertLifetimeLimitExceededError,
)
from backend.api.features.experts.experts_db import (
    WORKFLOW_INCLUDE,
    claim_setup,
    raised_identity,
    template_copy,
    template_row,
)
from backend.api.features.experts.team_expert_limits import (
    report_limit_hit,
    report_near_limits,
)
from backend.api.features.experts.team_expert_models import RaiseForTeamRequest
from backend.api.features.experts.team_expert_routines import install_roster_routines
from backend.api.features.experts.team_expert_workflows import add_marketplace_workflow
from backend.api.features.experts.team_expert_writes import (
    TeamExpertChange,
    changing_team_experts,
)
from backend.api.features.experts.visibility import template_visible
from backend.data.expert_access import TeamExpertStanding, team_experts_where
from backend.util.funnel_analytics import emit_funnel_event
from backend.util.posthog_events import PostHogEvent

logger = logging.getLogger(__name__)


async def hire_for_team(
    user_id: str,
    organization_id: str,
    team_id: str,
    template_id: str,
    name: str | None = None,
) -> str:
    """Hire *template_id* for the team and install its workflows and routines;
    the id of the expert.

    Raises:
        NotFoundError: no such team, or *user_id* may not see it.
        NotAuthorizedError: they may not manage the team's experts.
        ExpertTemplateNotFoundError: no such template that they may see.
        ExpertLimitExceededError: the team has as many experts as it may.
    """
    template = await template_row(template_id, WORKFLOW_INCLUDE)
    visible = template is not None and await template_visible(
        template.isDraft, template.accessFlag, user_id
    )
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        if template is None or not visible:
            raise ExpertTemplateNotFoundError(template_id)
        await change.lock_team()
        expert, how = await _hired_once(change, template, name)
    if how != "existing":
        # Before the setup, which can fail and then be finished by a later hire.
        await report_near_limits(user_id, change.standing)
    failed = 0
    if how == "created" or await claim_setup(expert.id):
        failed = await _set_up(user_id, organization_id, team_id, expert.id, template)
    # As for a person's own hire: not for one that the team had already, and after the
    # setup, for how much of it failed. One whose setup raises isn't counted. Without
    # the name the team gave it.
    if how != "existing":
        emit_funnel_event(
            user_id,
            PostHogEvent.EXPERT_HIRED,
            {
                "expert_id": expert.id,
                "template_id": template.id,
                "failed_preloads_count": failed,
                "for_team": True,
            },
        )
    return expert.id


async def raise_for_team(
    user_id: str,
    organization_id: str,
    team_id: str,
    profile: RaiseForTeamRequest,
) -> str:
    """Raise a blank expert for the team from *profile*; its id.

    Raises:
        NotFoundError: no such team, or *user_id* may not see it.
        NotAuthorizedError: they may not manage the team's experts.
        ExpertLimitExceededError: the team has as many experts as it may.
        RaisedExpertLifetimeLimitExceededError: it has raised as many as it
            may, archived ones included.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        await change.lock_team()
        await _check_room(change)
        raised = await change.tx.expert.count(
            where={**team_experts_where(change.standing), "sourceTemplateId": None}
        )
        if raised >= TEAM_EXPERT_LIMITS["made"]:
            report_limit_hit(user_id, change.standing, "made", raised)
            raise RaisedExpertLifetimeLimitExceededError(TEAM_EXPERT_LIMITS["made"])
        expert = await change.tx.expert.create(
            data={
                "name": profile.name,
                "avatarUrl": profile.avatar_url,
                "color": profile.color or "",
                "role": profile.role or "",
                "jobTitle": profile.job_title,
                "identity": profile.about or raised_identity(profile.name),
                "voicePreferences": profile.voice_preferences or "",
                "weeklyBudget": profile.weekly_budget,
                **_owned_by_team(change.standing, user_id),
            }
        )
        await change.record("TEAM_EXPERT_HIRED", expert.id)
    await report_near_limits(user_id, change.standing)
    return expert.id


async def _hired_once(
    change: TeamExpertChange, template: prisma.models.Expert, name: str | None
) -> tuple[prisma.models.Expert, Literal["existing", "created", "revived"]]:
    """The team's hire of *template*, brought back if it was archived or
    created if there is none, and which of these it is. The caller holds the
    team's expert lock."""
    existing = await change.tx.expert.find_first(
        where={
            **team_experts_where(change.standing),
            "sourceTemplateId": template.id,
        }
    )
    if existing is not None and not existing.isArchived:
        return existing, "existing"
    await _check_room(change)
    if existing is None:
        copied = template_copy(template, name)
        picture = copied.get("avatarUrl")
        created = await change.tx.expert.create(
            data={
                **copied,
                "avatarUrl": picture if is_builtin_avatar_url(picture or "") else None,
                **_owned_by_team(change.standing, change.user_id),
            }
        )
        await change.record(
            "TEAM_EXPERT_HIRED", created.id, sourceTemplateId=template.id
        )
        return created, "created"
    await change.tx.expert.update_many(
        where={"id": existing.id, **team_experts_where(change.standing)},
        # Its limits stay. That it never waits for approval was said of its last stay.
        data={"isArchived": False, "spendApprovalThreshold": None},
    )
    # It starts with no connections, whatever its archived row still holds.
    await change.tx.expertcredential.delete_many(where={"expertId": existing.id})
    # It comes back at work, whatever paused it before it was archived.
    revived = await change.clear_pause(existing.id)
    await change.record("TEAM_EXPERT_HIRED", existing.id, sourceTemplateId=template.id)
    return revived, "revived"


async def _check_room(change: TeamExpertChange) -> None:
    active = await change.tx.expert.count(
        where={**team_experts_where(change.standing), "isArchived": False}
    )
    if active >= TEAM_EXPERT_LIMITS["at_work"]:
        report_limit_hit(change.user_id, change.standing, "at_work", active)
        raise ExpertLimitExceededError(TEAM_EXPERT_LIMITS["at_work"])


async def _set_up(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    template: prisma.models.Expert,
) -> int:
    """Install the template's workflows, each in a write of its own, so one that fails,
    which the expert then names, leaves the rest; and its routines. How many of the
    workflows failed."""
    failures: list[str] = []
    for preload in template.Workflows or []:
        if preload.storeListingVersionId is None:
            continue
        try:
            await add_marketplace_workflow(
                user_id,
                organization_id,
                team_id,
                expert_id,
                preload.storeListingVersionId,
                schedule_cron=preload.scheduleCron,
            )
        except Exception:
            logger.exception(
                f"Failed to install preload {preload.storeListingVersionId} "
                f"on team expert #{expert_id}"
            )
            listing = preload.StoreListingVersion
            failures.append(listing.name if listing else preload.storeListingVersionId)
    failed_preloads = len(failures)
    failures += await install_roster_routines(expert_id, template.id)
    # By id alone: the setup is finished, or failed, whoever hired it may
    # manage the team's experts by now or not.
    await prisma.models.Expert.prisma().update_many(
        where={"id": expert_id, "ownerType": OwnerType.TEAM},
        data={
            "setupStatus": (
                ExpertSetupStatus.FAILED if failures else ExpertSetupStatus.READY
            ),
            "setupFailures": {"set": failures},
        },
    )
    return failed_preloads


def _owned_by_team(standing: TeamExpertStanding, user_id: str) -> ExpertCreateInput:
    """What makes a new expert the team's, hired by *user_id*, who doesn't
    own it."""
    return {
        "ownerType": OwnerType.TEAM,
        "visibility": ResourceVisibility.TEAM,
        "organizationId": standing.organization_id,
        "teamId": standing.team_id,
        "createdByUserId": user_id,
    }
