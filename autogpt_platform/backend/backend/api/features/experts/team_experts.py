"""Reading and changing the experts a team owns.

Everyone who may see the team reads them; who may do more is
`TeamExpertStanding`. A member chats with them where approvals are enforced
(`team_expert_chats`), and whoever manages them sets up their routines
(`team_expert_routines`). They have no memory or skills yet: those still belong to
a person, so what serves them asks for the person's own expert and doesn't find a
team's.

Every write raises NotFoundError for a team or an expert the caller may not
see, and NotAuthorizedError when they may see it and their role refuses.
"""

import asyncio
from datetime import datetime

import prisma.models
from prisma.types import ExpertUpdateManyMutationInput

from backend.api.features.experts.experts_db import WORKFLOW_INCLUDE
from backend.api.features.experts.models import ExpertSoulUpdate
from backend.api.features.experts.routine_responsibility import (
    STILL_ON,
    Managers,
    WhyStopped,
    names_of,
    time_has_passed,
    why_nobody,
    why_stopped,
)
from backend.api.features.experts.spend_approval import (
    approval_needed_by_team,
    approval_window,
)
from backend.api.features.experts.team_expert_models import (
    PauseOfTeamExpert,
    StoppedRoutine,
    TeamExpert,
    TeamExpertBudgetUpdate,
    TeamExpertDetail,
    TeamExpertLimitsUsed,
    TeamExpertList,
    TeamExpertPermissions,
    TeamExpertProfileUpdate,
    UsedOfALimit,
)
from backend.api.features.experts.team_expert_pause import pauses_of
from backend.api.features.experts.team_expert_writes import (
    EXPERT_NOT_FOUND,
    TEAM_NOT_FOUND,
    changing_team_experts,
)
from backend.api.features.integrations.sign_in_scopes import scopes_of_graphs
from backend.api.features.orgs.rollout import (
    org_collaboration_enabled,
    team_expert_chats_answer,
    team_expert_chats_enabled,
)
from backend.copilot.autopilot_mode import AutopilotMode
from backend.copilot.scheduled_chats.forget import forget_failures
from backend.data import expert_spend
from backend.data.expert_access import (
    ROUTINES_WHEN_ARCHIVED,
    TeamExpertStanding,
    expert_access,
    team_expert_standing,
    team_experts_where,
)
from backend.data.team_expert_connections import ConnectionPlace, granted_rows
from backend.integrations.credential_scope import TeamExpertActor
from backend.integrations.expert_connections import team_expert_actor
from backend.util.exceptions import (
    CodedError,
    ConflictError,
    ExpertNotFoundError,
    NotFoundError,
)


async def list_team_experts(
    user_id: str, organization_id: str, team_id: str
) -> TeamExpertList:
    """The team's experts that aren't archived, oldest first.

    Raises:
        NotFoundError: no such team, or *user_id* may not see it.
    """
    standing = await team_standing(user_id, organization_id, team_id)
    rows = await prisma.models.Expert.prisma().find_many(
        where={**team_experts_where(standing), "isArchived": False},
        include=WORKFLOW_INCLUDE,
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    services = await _connected_services(standing, rows)
    pauses = await _pauses_for(standing, rows)
    waiting = await _need_someone_responsible(standing, rows)
    scopes = await _workflow_scopes(organization_id, rows)
    return TeamExpertList(
        experts=[
            TeamExpert.of(
                row,
                standing,
                services.get(row.id, []),
                needs_someone_responsible=row.id in waiting,
                pause=pauses.get(row.id),
                workflow_scopes=scopes,
            )
            for row in rows
        ],
        permissions=await permissions_of(user_id, standing),
    )


async def get_team_expert(
    user_id: str, organization_id: str, team_id: str, expert_id: str
) -> TeamExpertDetail:
    """One of the team's experts that isn't archived.

    Raises:
        NotFoundError: no such team or expert, or *user_id* may not see it.
    """
    standing = await team_standing(user_id, organization_id, team_id)
    row = await prisma.models.Expert.prisma().find_first(
        where={"id": expert_id, **team_experts_where(standing), "isArchived": False},
        include=WORKFLOW_INCLUDE,
    )
    if row is None:
        raise NotFoundError(EXPERT_NOT_FOUND)
    services = await _connected_services(standing, [row])
    expert = TeamExpert.of(
        row,
        standing,
        services.get(row.id, []),
        needs_someone_responsible=bool(
            await _need_someone_responsible(standing, [row])
        ),
        pause=(await _pauses_for(standing, [row])).get(row.id),
        workflow_scopes=await _workflow_scopes(organization_id, [row]),
    )
    # What is used and whether it waits for approval are of the same moment.
    now = expert_spend.spend_now()
    limits_used = (
        await _limits_used(expert_id, now) if expert.budgets is not None else None
    )
    return TeamExpertDetail(
        expert=expert,
        limits_used=limits_used,
        permissions=await permissions_of(user_id, standing),
        stopped_routines=await _stopped_routines(standing, expert_id),
        # Said to those who see its limits.
        waits_for_spend_approval=(
            limits_used is not None
            and await approval_needed_by_team(
                row, now, spent=_in_the_approval_window(limits_used) or 0
            )
            is not None
        ),
    )


class SoulChangedError(CodedError, ConflictError):
    def __init__(
        self,
        message: str = "This expert was changed since you opened it, so nothing was "
        "saved.",
        code: str = "soul_changed",
    ) -> None:
        super().__init__(message, code)


async def update_profile(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    profile: TeamExpertProfileUpdate,
) -> None:
    """Save the expert's name and Soul, unless they aren't the ones *profile* was
    written on any more.

    Raises:
        NotFoundError: no such team or expert, or *user_id* may not see it.
        NotAuthorizedError: they may not manage the team's experts.
        SoulChangedError: somebody saved others since. Nothing changes.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        row = await change.lock_expert(expert_id)
        if profile.is_saved_in(row):
            return  # Sent twice, or opened and saved as it was.
        if not profile.was_written_on(row):
            raise SoulChangedError()
        await change.update(
            expert_id,
            {
                "name": profile.name,
                "identity": profile.identity,
                "voicePreferences": profile.voice_preferences,
                "boundaries": profile.boundaries,
            },
        )
        await change.record(
            "TEAM_EXPERT_CHANGED",
            expert_id,
            changed=sorted(ExpertSoulUpdate.model_fields),
        )


async def update_avatar(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    avatar_url: str | None,
) -> None:
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        await change.update(expert_id, {"avatarUrl": avatar_url})
        await change.record("TEAM_EXPERT_CHANGED", expert_id, changed=["avatar_url"])


async def update_budget(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    budget: TeamExpertBudgetUpdate,
) -> None:
    """Write the caps the request named; the rest keep their value."""
    named = budget.model_fields_set
    data: ExpertUpdateManyMutationInput = {}
    if "weekly_budget" in named:
        data["weeklyBudget"] = budget.weekly_budget
    if "daily_budget" in named:
        data["dailyBudget"] = budget.daily_budget or None
    if "five_hour_budget" in named:
        data["fiveHourBudget"] = budget.five_hour_budget or None
    if "approval_threshold" in named:
        data["spendApprovalThreshold"] = budget.approval_threshold
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        if not data:
            await change.expert(expert_id)
            return
        await change.update(expert_id, data)
        values = {"approvalThreshold": budget.approval_threshold}
        await change.record(
            "TEAM_EXPERT_CHANGED",
            expert_id,
            changed=sorted(named),
            **(values if "approval_threshold" in named else {}),
        )


async def update_mode(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    mode: AutopilotMode | None,
) -> None:
    """Set the approval mode the members' new chats with it start on, which is
    also the loosest any may have; None puts back the platform's default. An open
    chat in a looser one moves to it at its next turn."""
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        await change.update(expert_id, {"autopilotMode": mode})
        await change.record(
            "TEAM_EXPERT_CHANGED", expert_id, changed=["autopilot_mode"]
        )


async def pause(
    user_id: str, organization_id: str, team_id: str, expert_id: str
) -> None:
    """Pause the expert: it runs no routine or workflow and spends nothing, in a chat
    either. One already paused stays so."""
    async with changing_team_experts(
        user_id, organization_id, team_id, "stop"
    ) as change:
        if await change.start_pause(expert_id):
            await change.record("TEAM_EXPERT_PAUSED", expert_id)


async def archive(
    user_id: str, organization_id: str, team_id: str, expert_id: str
) -> None:
    """Archive the expert, take its connections away, as nobody can while it's
    archived, and switch its routines off. Hiring its template for the team again
    brings it back like that. One already archived stays so."""
    async with changing_team_experts(
        user_id, organization_id, team_id, "stop"
    ) as change:
        await change.lock_team()
        routines: list[prisma.models.ExpertRoutine] = []
        archived = await change.tx.expert.update_many(
            where={
                "id": expert_id,
                **team_experts_where(change.standing),
                "isArchived": False,
            },
            data={"isArchived": True},
        )
        if archived:
            await change.tx.expertcredential.delete_many(where={"expertId": expert_id})
            routines = await change.tx.expertroutine.find_many(
                where={"expertId": expert_id}
            )
            await change.tx.expertroutine.update_many(
                where={"expertId": expert_id}, data=ROUTINES_WHEN_ARCHIVED
            )
            await change.record("TEAM_EXPERT_ARCHIVED", expert_id)
        elif not await change.tx.expert.count(
            where={"id": expert_id, **team_experts_where(change.standing)}
        ):
            raise NotFoundError(EXPERT_NOT_FOUND)
    for routine in routines:
        await forget_failures(routine)


class TeamExpertChatRefused(Exception):
    """*user_id* may see the team's expert and can't chat with it."""


async def team_expert_for_chat(user_id: str, expert_id: str) -> TeamExpertActor | None:
    """The team's expert that *user_id* may start a chat with, or go on with one;
    None when there is none they may see.

    Raises:
        TeamExpertChatRefused: they may see it, and may not chat with it.
    """
    chats = await team_expert_chats_enabled(user_id)
    if chats:
        try:
            return await team_expert_actor(user_id, expert_id)
        except ExpertNotFoundError:
            pass
    refusal = await _chat_refusal(user_id, expert_id, chats=chats)
    if refusal is not None:
        raise TeamExpertChatRefused(refusal)
    return None


async def permissions_of(
    user_id: str, standing: TeamExpertStanding
) -> TeamExpertPermissions:
    chats = await team_expert_chats_answer(user_id)
    return TeamExpertPermissions.of(standing, chats=chats)


async def _chat_refusal(user_id: str, expert_id: str, *, chats: bool) -> str | None:
    """Why, when the expert is one a team they may see owns; None when it isn't,
    and so is simply not found."""
    row = await prisma.models.Expert.prisma().find_unique(where={"id": expert_id})
    if (
        row is None
        or row.isArchived
        or row.organizationId is None
        or row.teamId is None
        or not (chats or await org_collaboration_enabled(user_id))
    ):
        return None
    standing = await team_expert_standing(user_id, row.organizationId, row.teamId)
    if standing is None or expert_access(user_id, row, standing) is None:
        return None
    if chats:
        return f"{row.name} belongs to a team. Join the team to chat with it."
    return (
        f"{row.name} belongs to a team, which decides what it asks about first. "
        "Approvals aren't on for your account yet, so you can't chat with it. Chat "
        "with Otto or one of your own experts instead."
    )


async def _pauses_for(
    standing: TeamExpertStanding, rows: list[prisma.models.Expert]
) -> dict[str, PauseOfTeamExpert]:
    """Not read for somebody who isn't told."""
    return {} if standing.only_looks else await pauses_of(rows)


async def _limits_used(expert_id: str, now: datetime) -> TeamExpertLimitsUsed:
    async def used(window: expert_spend.SpendWindow) -> UsedOfALimit:
        return UsedOfALimit(
            used=await expert_spend.read_spend(expert_id, window, now),
            from_zero_at=expert_spend.window_end(window, now),
        )

    weekly, daily, five_hour = await asyncio.gather(
        used("week"), used("day"), used("fivehour")
    )
    return TeamExpertLimitsUsed(weekly=weekly, daily=daily, five_hour=five_hour)


def _in_the_approval_window(limits: TeamExpertLimitsUsed) -> int | None:
    return (limits.weekly if approval_window() == "week" else limits.daily).used


async def _connected_services(
    standing: TeamExpertStanding, experts: list[prisma.models.Expert]
) -> dict[str, list[str]]:
    """Per expert, the providers of the connections it may use now, each once."""
    grants = await prisma.models.ExpertCredential.prisma().find_many(
        where={"expertId": {"in": [expert.id for expert in experts]}},
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    live = {
        row.id: row.provider
        for row in await granted_rows(
            ConnectionPlace(
                organization_id=standing.organization_id, team_id=standing.team_id
            ),
            [grant.credentialId for grant in grants],
        )
    }
    services: dict[str, list[str]] = {}
    for grant in grants:
        provider = live.get(grant.credentialId)
        named = services.setdefault(grant.expertId, [])
        if provider is not None and provider not in named:
            named.append(provider)
    return services


async def _workflow_scopes(
    organization_id: str,
    rows: list[prisma.models.Expert],
) -> dict[str, dict[str, list[str]] | None]:
    """By workflow of the experts *rows*, what its steps need of a sign-in."""
    graphs = {
        workflow.id: workflow.LibraryAgent.AgentGraph
        for row in rows
        for workflow in row.Workflows or []
        if workflow.LibraryAgent and workflow.LibraryAgent.AgentGraph
    }
    return dict(
        zip(graphs, await scopes_of_graphs(list(graphs.values()), organization_id))
    )


async def _need_someone_responsible(
    standing: TeamExpertStanding, experts: list[prisma.models.Expert]
) -> set[str]:
    """The experts with a routine that waits for somebody to take it over, as Home
    asks those who manage them to."""
    routines = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": {"in": [expert.id for expert in experts]}, **STILL_ON}
    )
    managers = Managers(standing.organization_id)
    await managers.ask_of_responsible(
        (routine, standing.team_id) for routine in routines
    )
    return {
        routine.expertId
        for routine in routines
        if routine.expertId is not None
        and await why_nobody(routine, standing.team_id, managers)
    }


async def _stopped_routines(
    standing: TeamExpertStanding, expert_id: str
) -> list[StoppedRoutine]:
    if standing.only_looks:
        return []
    rows = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": expert_id, **STILL_ON},
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    managers = Managers(standing.organization_id)
    await managers.ask_of_responsible((row, standing.team_id) for row in rows)
    why: dict[str, WhyStopped | None] = {
        row.id: await why_stopped(row, standing.team_id, managers) for row in rows
    }
    names = await names_of(
        row.responsibleUserId for row in rows if why[row.id] and row.responsibleUserId
    )
    return [
        StoppedRoutine(
            id=row.id,
            title=row.title,
            stopped_by=reason,
            responsible_user_id=row.responsibleUserId,
            responsible_name=names.get(row.responsibleUserId or ""),
            needs_a_new_time=time_has_passed(row),
        )
        for row in rows
        if (reason := why[row.id]) is not None
    ]


async def team_standing(
    user_id: str, organization_id: str, team_id: str
) -> TeamExpertStanding:
    """What *user_id* may do with the team's experts.

    Raises:
        NotFoundError: no such team, or they may not see it.
    """
    standing = await team_expert_standing(user_id, organization_id, team_id)
    if standing is None:
        raise NotFoundError(TEAM_NOT_FOUND)
    return standing
