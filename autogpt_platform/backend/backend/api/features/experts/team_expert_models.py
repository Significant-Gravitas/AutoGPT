"""What the API takes and answers for the experts a team owns."""

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Annotated, Literal, Self

import prisma.models
from prisma.enums import ExpertRoutineSource
from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from backend.api.features.experts.avatar_catalog import is_builtin_avatar_url
from backend.api.features.experts.experts_db import to_model
from backend.api.features.experts.models import (
    EXPERT_AVATAR_URL_MAX_LENGTH,
    MAX_ROUTINE_CRONS,
    WEEKLY_BUDGET_MAX_CREDITS,
    AlreadyThere,
    ExpertBudgetUpdate,
    ExpertSetupStatus,
    ExpertSoulUpdate,
    ExpertWorkflowRef,
    RaisedExpertProfile,
    strip_expert_name,
)
from backend.api.features.experts.routine_responsibility import WhyStopped
from backend.api.features.experts.spend_approval import approval_window, threshold_of
from backend.api.features.experts.team_routine_approvals import (
    ApprovalsRefusal,
    refusal_of,
)
from backend.api.features.orgs.rollout import TeamExpertChats
from backend.copilot.autopilot_mode import AutopilotMode
from backend.data.expert_access import ExpertAccess, TeamExpertStanding
from backend.data.shared_credentials import SharedCredential
from backend.integrations.service_identity import (
    UNKNOWN_MCP_SERVICE,
    ServiceIdentity,
    credential_display_name,
    service_for_credential,
)
from backend.util.cron import MAX_CRON_LENGTH


def _builtin(url: str | None) -> str | None:
    if url is not None and not is_builtin_avatar_url(url):
        raise ValueError("Choose one of the built-in pictures for a team's expert")
    return url


# An upload is private to whoever made it, so the rest of the team couldn't see
# it, and a link would have each teammate's browser call wherever it points.
BuiltinAvatarUrl = Annotated[
    Annotated[str, Field(max_length=EXPERT_AVATAR_URL_MAX_LENGTH)] | None,
    AfterValidator(_builtin),
    Field(description="One of the built-in pictures; null for the default one."),
]


RoutineTitle = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)
]
RoutinePrompt = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20_000)
]
RoutineCron = Annotated[str, StringConstraints(max_length=MAX_CRON_LENGTH)]


class TeamExpertPermissions(BaseModel):
    """What the caller may do with a team's experts."""

    access: Literal["team_admin", "team_member", "view"] = Field(
        description="In the team as its admin or a member, or only looking at it."
    )
    can_manage: bool = Field(description="Hire, change and resume its experts.")
    can_stop: bool = Field(
        description="Pause and archive them, and switch their routines off."
    )
    can_chat: bool = Field(
        default=False, description="Start a chat with one of its experts."
    )
    routines_refused: ApprovalsRefusal | None = Field(
        default=None,
        description="Why the caller can't be responsible for a routine, so that "
        "switching one on, taking it over, changing what it does while it is on and "
        "resuming it are refused: its runs wouldn't start for them, or whether they "
        "would couldn't be read just now. Null when they can, and for someone who "
        "may not manage the experts anyway.",
    )

    @staticmethod
    def of(
        standing: TeamExpertStanding, *, chats: TeamExpertChats = "off"
    ) -> "TeamExpertPermissions":
        """*chats* is whether chats with a team's expert, and runs of its routines, are
        on for them."""
        if standing.access is ExpertAccess.TEAM_ADMIN:
            access = "team_admin"
        elif standing.access is ExpertAccess.TEAM_MEMBER:
            access = "team_member"
        elif standing.access is ExpertAccess.VIEW:
            access = "view"
        else:
            raise ValueError(f"{standing.access} is nobody's in a team")
        return TeamExpertPermissions(
            access=access,
            can_manage=standing.may_manage,
            can_stop=standing.may_stop,
            can_chat=chats == "on" and access != "view",
            routines_refused=refusal_of(chats) if standing.may_manage else None,
        )


class TeamExpertBudgets(BaseModel):
    """The spending limits in force, in credits; null means no limit. Setting a
    weekly one to null puts back the platform's default, and to 0 removes it."""

    weekly: int | None
    daily: int | None
    five_hour: int | None
    approval_threshold: int | None = Field(
        description="After how many credits its paid work waits until someone who "
        "manages the team's experts approves more; null is never. The web app has no "
        "field for it yet."
    )
    approval_window: Literal["week", "day"] = Field(
        default="week",
        description="What `approval_threshold` counts in, for every expert of this "
        "installation: the calendar week, or the day, in UTC.",
    )


class UsedOfALimit(BaseModel):
    used: int | None = Field(
        description="In credits. A part of one counts as a whole, and a reset or a "
        "resume begins at zero again. Null when it can't be read now."
    )
    from_zero_at: datetime = Field(description="When it next begins at zero by itself.")


class TeamExpertLimitsUsed(BaseModel):
    """What the expert has used in the time each limit counts in, whether it has that
    limit or not. The approval threshold counts in the one its `approval_window`
    names."""

    weekly: UsedOfALimit
    daily: UsedOfALimit
    five_hour: UsedOfALimit


class TeamExpertBudgetUpdate(ExpertBudgetUpdate):
    """``approval_threshold``: ``None`` falls back to the platform default, ``0`` lets
    it spend up to its limits without asking."""

    approval_threshold: int | None = Field(
        default=None, ge=0, le=WEEKLY_BUDGET_MAX_CREDITS
    )


class PauseOfTeamExpert(BaseModel):
    """Why the expert is paused, and who paused it. `paused_at` says since when."""

    why: Literal["weekly_budget", "by_hand"]
    used: int | None = Field(
        default=None,
        description="Credits used this week, for one its weekly budget paused.",
    )
    weekly_budget: int | None = Field(
        default=None, description="In credits, for one its weekly budget paused."
    )
    paused_by_user_id: str | None = Field(
        default=None, description="For one paused by hand, if that is on record."
    )
    paused_by_name: str | None = Field(
        default=None,
        description="Null for somebody who gave no name, and once their account is "
        "gone.",
    )
    from_outside_the_team: bool = Field(
        default=False,
        description="The organization's owner or an admin paused it without being in "
        "the team.",
    )


class TeamExpert(BaseModel):
    """An expert a team owns, as everyone who may see the team reads it."""

    id: str
    organization_id: str
    team_id: str
    created_at: datetime
    created_by_user_id: str | None = Field(
        description="Who hired it. Null once their account is erased, and for someone "
        "who only looks at the team."
    )
    source_template_id: str | None
    name: str
    avatar_url: str | None
    color: str
    role: str
    job_title: str | None
    tagline: str | None
    bio: str | None
    categories: list[str]
    identity: str
    voice_preferences: str
    boundaries: str
    soul_version: str = Field(
        description="Changes with its name, identity, voice and boundaries, and with "
        "nothing else. Sent along when saving those, a save that would replace "
        "somebody else's is refused.",
    )
    workflows: list[ExpertWorkflowRef]
    budgets: TeamExpertBudgets | None = Field(
        description="Null for someone who only looks at the team."
    )
    connected_providers: list[str] = Field(
        description="Services it may use now, for their logos; each once."
    )
    autopilot_mode: AutopilotMode | None = Field(
        default=None,
        description="The approval mode new chats with it start on, and the "
        "loosest a member may choose; null is the platform's default.",
    )
    paused_at: datetime | None
    pause: PauseOfTeamExpert | None = Field(
        default=None,
        description="Why, and by whom, while it is paused. Null for someone who only "
        "looks at the team.",
    )
    setup_status: ExpertSetupStatus
    setup_failures: list[str] = Field(
        description="Workflows and routines the hire couldn't install; hiring again "
        "retries them."
    )
    needs_someone_responsible: bool | None = Field(
        default=None,
        description="One of its routines is on and doesn't run until somebody who "
        "manages the team's experts takes it over. Null for someone who only looks at "
        "the team.",
    )

    @staticmethod
    def of(
        row: prisma.models.Expert,
        standing: TeamExpertStanding,
        connected_providers: list[str],
        *,
        needs_someone_responsible: bool,
        pause: PauseOfTeamExpert | None,
        workflow_scopes: Mapping[str, dict[str, list[str]] | None],
    ) -> "TeamExpert":
        """*row*, a team's, with its workflows included, as someone of *standing*
        sees it. Its limits, who hired it, why it is paused and what its routines need
        are for the team, and for the organization's owner and admins, who may stop
        it."""
        if row.organizationId is None or row.teamId is None:
            raise ValueError(f"Expert #{row.id} is not a team's")
        expert = to_model(row)
        only_looks = standing.only_looks
        return TeamExpert(
            id=row.id,
            organization_id=row.organizationId,
            team_id=row.teamId,
            created_at=row.createdAt,
            created_by_user_id=None if only_looks else row.createdByUserId,
            source_template_id=row.sourceTemplateId,
            name=expert.name,
            avatar_url=expert.avatar_url,
            color=expert.color,
            role=expert.role,
            job_title=expert.job_title,
            tagline=expert.tagline,
            bio=expert.bio,
            categories=expert.categories,
            identity=expert.identity,
            voice_preferences=expert.voice_preferences,
            boundaries=expert.boundaries,
            soul_version=soul_version(row),
            workflows=[
                workflow.model_copy(
                    update={"integration_scopes": workflow_scopes.get(workflow.id)}
                )
                for workflow in expert.workflows
            ],
            budgets=(
                None
                if only_looks
                else TeamExpertBudgets(
                    weekly=expert.weekly_budget,
                    daily=expert.daily_budget,
                    five_hour=expert.five_hour_budget,
                    approval_threshold=threshold_of(row),
                    approval_window=approval_window(),
                )
            ),
            connected_providers=connected_providers,
            autopilot_mode=expert.autopilot_mode,
            paused_at=expert.schedules_paused_at,
            pause=None if only_looks else pause,
            setup_status=expert.setup_status,
            setup_failures=expert.setup_failures,
            needs_someone_responsible=(
                None if only_looks else needs_someone_responsible
            ),
        )


def soul_version(row: prisma.models.Expert) -> str:
    return _soul_hash(row.name, row.identity, row.voicePreferences, row.boundaries)


def _soul_hash(*said: str | None) -> str:
    return hashlib.sha256(
        json.dumps([text or "" for text in said]).encode()
    ).hexdigest()


class TeamExpertProfileUpdate(ExpertSoulUpdate):
    soul_version: str | None = Field(
        default=None,
        max_length=64,
        description="The expert's `soul_version` as these texts were written. The save "
        "is refused with 409 if somebody saved others since.",
    )

    @field_validator("soul_version")
    @classmethod
    def one_that_is_empty_is_none(cls, value: str | None) -> str | None:
        return value or None

    def is_saved_in(self, row: prisma.models.Expert) -> bool:
        return soul_version(row) == _soul_hash(
            self.name, self.identity, self.voice_preferences, self.boundaries
        )

    def was_written_on(self, row: prisma.models.Expert) -> bool:
        """Whether its writer saw the texts that *row* has. Yes, if they don't say."""
        return self.soul_version in (None, soul_version(row))


class TeamExpertProfileRefusal(BaseModel):
    """Why nothing was saved."""

    detail: str
    code: Literal["soul_changed"] | None = None


class StoppedRoutine(BaseModel):
    """A routine that is on and doesn't run until somebody who manages the team's
    experts takes it over, or it can run for whoever is responsible."""

    id: str
    title: str
    stopped_by: WhyStopped = Field(description="As in the list of its routines.")
    responsible_user_id: str | None
    responsible_name: str | None = Field(
        description="Null for somebody who gave no name."
    )
    needs_a_new_time: bool = Field(
        description="It was to run a single time, which has passed: taking it over takes "
        "a new one."
    )


class TeamExpertDetail(BaseModel):
    expert: TeamExpert
    limits_used: TeamExpertLimitsUsed | None = Field(
        default=None,
        description="Null, as its limits are, for someone who only looks "
        "at the team.",
    )
    permissions: TeamExpertPermissions
    stopped_routines: list[StoppedRoutine] = Field(
        default=[],
        description="Its routines that are on and don't run, oldest first. Empty for "
        "someone who only looks at the team.",
    )
    waits_for_spend_approval: bool = Field(
        default=False,
        description="It reached the approval threshold: its paid work is refused "
        "until someone who manages the team's experts approves more.",
    )


class TeamExpertWorkflowAdded(TeamExpertDetail):
    workflow_id: str = Field(
        description="Of the expert's workflows, the one that was added or was there."
    )
    already_there: AlreadyThere | None = Field(
        description="The expert had this workflow already, and nothing was added. It "
        "has the version that was asked for, an older or a newer one. Its update in the "
        "library moves the expert to another version.",
    )


class TeamExpertList(BaseModel):
    experts: list[TeamExpert]
    permissions: TeamExpertPermissions


class TeamExpertConnection(BaseModel):
    """A connection a team's expert may use, never with its secret."""

    id: str | None = Field(
        description="Null, as its title is, for someone outside the team."
    )
    title: str | None
    provider: str
    type: str
    service: str
    service_name: str | None
    service_icon: str | None
    owner: Literal["team", "organization"]

    @staticmethod
    def of(shared: SharedCredential, *, named: bool) -> "TeamExpertConnection":
        credential = shared.credentials
        identity = service_for_credential(credential)
        if not named and identity.service.startswith("mcp:"):
            # A server nobody listed is known by its host, which is the team's.
            identity = ServiceIdentity(service=UNKNOWN_MCP_SERVICE)
        return TeamExpertConnection(
            id=credential.id if named else None,
            title=credential_display_name(credential) if named else None,
            provider=str(credential.provider),
            type=str(credential.type),
            service=identity.service,
            service_name=identity.name,
            service_icon=identity.icon,
            owner="team" if shared.team_id else "organization",
        )


class TeamExpertConnectionList(BaseModel):
    connections: list[TeamExpertConnection]
    permissions: TeamExpertPermissions


class GiveTeamExpertConnectionRequest(BaseModel):
    credential_id: str = Field(min_length=1, max_length=128)


# A run missed while nothing asked still happens, once, unless it is older.
LATEST = timedelta(hours=6)


class TeamExpertRoutine(BaseModel):
    """Work a team's expert does on its own, each run in a new chat."""

    id: str
    expert_id: str
    created_at: datetime
    title: str
    prompt: str
    crons: list[str] = Field(
        description="When it repeats, in its time zone. Empty for one that runs "
        "once. One from the roster may say 'H' for the minute, which is picked when "
        "it is switched on."
    )
    timezone: str | None = Field(
        description="The time zone it repeats in: that of whoever set its times. Null "
        "for one that runs once, and for one from the roster until it is switched on."
    )
    run_at: datetime | None = Field(description="When it runs, if only once.")
    ran_at: datetime | None = Field(
        default=None,
        description="When the run for `run_at` started. Null while it hasn't, also when "
        "that time has passed without one, and for a routine that repeats.",
    )
    asks: list[str] = Field(
        description="What it needs to know before it can be switched on. New "
        "instructions or a new time answer it."
    )
    from_roster: bool = Field(
        description="It came with the expert, rather than from the team."
    )
    enabled: bool
    responsible_user_id: str | None = Field(
        description="Who switched it on, or last changed what it does while it was "
        "on. It runs on their usage in the organization. Null while it is off, and "
        "once their account is erased."
    )
    connection_ids: list[str] | None = Field(
        default=None,
        description="Which of the expert's connections its runs may use. Null for "
        "someone outside the team.",
    )
    stopped_by: (
        Literal["nobody_responsible", "not_a_manager", "approvals_off"] | None
    ) = Field(
        default=None,
        description="Why it doesn't run although it is on, in the list: whoever was "
        "responsible has no account any more, or doesn't manage the team's experts "
        "now, or approvals aren't on for them. Switching it on makes the caller "
        "responsible. A run can also be left out for another reason, such as an "
        "organization without a plan. 'approvals_off' also says why one that is off "
        "never ran its single time, which has passed.",
    )
    version: str = Field(
        description="Stands for what it does, when, with which connections, for whom "
        "and whether it is on. "
        "Sent along when switching it on, changing or removing it, that is refused if "
        "any of it has changed."
    )
    notice: str | None = Field(
        default=None,
        description="What whoever switches it on, or takes it over, should know first, "
        "in the list and for those who can.",
    )

    @staticmethod
    def of(row: prisma.models.ExpertRoutine) -> "TeamExpertRoutine":
        if row.expertId is None:
            raise ValueError(f"Routine #{row.id} is not an expert's")
        enabled = _is_on(row)
        return TeamExpertRoutine(
            id=row.id,
            expert_id=row.expertId,
            created_at=row.createdAt,
            title=row.title,
            prompt=row.prompt,
            crons=row.crons,
            timezone=row.timezone,
            run_at=row.runAt,
            ran_at=_ran_at(row),
            asks=row.asks,
            from_roster=row.source == ExpertRoutineSource.TEMPLATE,
            enabled=enabled,
            responsible_user_id=row.responsibleUserId if enabled else None,
            connection_ids=row.connectionIds,
            version=_version(row),
        )


def _ran_at(row: prisma.models.ExpertRoutine) -> datetime | None:
    """A new time that isn't switched on yet leaves the run of the old one on the row.
    One that was given up, for being past `LATEST`, used to get the mark of a run."""
    if row.runAt is None or row.firedAt is None:
        return None
    started_in_time = row.runAt <= row.firedAt <= row.runAt + LATEST
    return row.firedAt if started_in_time else None


def _is_on(row: prisma.models.ExpertRoutine) -> bool:
    return row.enabledAt is not None and row.firedAt is None


def _version(row: prisma.models.ExpertRoutine) -> str:
    # Also whether it is on: a change to one that is moves who is responsible for it.
    shown = [
        row.title,
        row.prompt,
        row.crons,
        row.timezone,
        row.runAt.isoformat() if row.runAt else None,
        sorted(row.connectionIds),
        row.responsibleUserId,
        _is_on(row),
    ]
    if row.firedAt is not None:
        # It has run its single time, so a new one would have it run again.
        shown.append("done")
    return hashlib.sha256(json.dumps(shown).encode()).hexdigest()


class TeamExpertRoutineList(BaseModel):
    routines: list[TeamExpertRoutine]
    permissions: TeamExpertPermissions


class TeamExpertRoutineChanged(BaseModel):
    routine: TeamExpertRoutine
    notice: str | None = Field(
        description="Whose usage it runs on and who can read its runs, where the change "
        "made the caller responsible for it."
    )


class TeamExpertRoutineSwitchedOn(BaseModel):
    routine: TeamExpertRoutine
    notice: str = Field(
        description="Whose usage it runs on, who can read its runs and which connections "
        "they use, to show whoever switched it on."
    )


class TeamExpertRoutineRefusal(BaseModel):
    """Why nothing was done to the routine."""

    detail: str
    code: Literal["routine_changed", "approvals_off", "approvals_unread"] | None = (
        Field(
            default=None,
            description="'routine_changed' when it isn't the `version` that was sent. "
            "'approvals_off' when the caller would become responsible, and its runs only "
            "start where approvals are on for whoever is; 'approvals_unread' when that "
            "couldn't be read, so that it can be tried again.",
        )
    )
    routine: TeamExpertRoutine | None = Field(
        default=None,
        description="With 'routine_changed', the routine as it is now. None if it was removed "
        "in the same moment.",
    )


class SwitchTeamExpertRoutineOnRequest(BaseModel):
    connection_ids: (
        list[Annotated[str, StringConstraints(min_length=1, max_length=128)]] | None
    ) = Field(
        default=None,
        max_length=100,
        description="Which of the expert's connections its runs may use, replacing "
        "those it had. Left out, it keeps them; a new routine has none.",
    )
    version: str | None = Field(
        default=None,
        max_length=64,
        description="The routine's version that was agreed to. It is refused with 409 "
        "if the routine has changed since.",
    )
    run_at: AwareDatetime | None = Field(
        default=None,
        description="A new time for one that runs once, which it needs once its own "
        "has passed. Refused for one that repeats.",
    )


class _RoutineRequest(BaseModel):
    session_mode: Literal["FRESH"] = Field(
        default="FRESH",
        description="A routine of a team's expert starts a new chat for each run.",
    )
    crons: list[RoutineCron] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_ROUTINE_CRONS,
        description="When it repeats: 5-field crons in the caller's time zone, "
        "which it keeps. 'H' for the minute picks one.",
    )
    run_at: AwareDatetime | None = Field(
        default=None, description="When it runs, for one that runs once."
    )

    @model_validator(mode="after")
    def one_kind_of_time(self) -> Self:
        if self.crons is not None and self.run_at is not None:
            raise ValueError("Give times it repeats at or a single time, not both")
        return self


class AddTeamExpertRoutineRequest(_RoutineRequest):
    title: RoutineTitle
    prompt: RoutinePrompt

    @model_validator(mode="after")
    def has_a_time(self) -> Self:
        if self.crons is None and self.run_at is None:
            raise ValueError("Say when it runs: times it repeats at, or a single time")
        return self


class ChangeTeamExpertRoutineRequest(_RoutineRequest):
    """What to change; the rest stays."""

    title: RoutineTitle | None = None
    prompt: RoutinePrompt | None = None
    version: str | None = Field(
        default=None,
        max_length=64,
        description="The routine's version as this change was written. It is refused "
        "with 409 if the routine has changed since.",
    )

    @property
    def changed(self) -> list[str]:
        return [
            name
            for name in ("title", "prompt", "crons", "run_at")
            if getattr(self, name) is not None
        ]

    @property
    def only_renames(self) -> bool:
        return self.changed == ["title"]


class HireForTeamRequest(BaseModel):
    template_id: str = Field(max_length=128)
    name: str | None = Field(
        default=None,
        min_length=1,
        max_length=100,
        description="For a first hire. One the team already has keeps its name.",
    )

    @field_validator("name", mode="before")
    @classmethod
    def strip_name(cls, value: object) -> object:
        return strip_expert_name(value)


class RaiseForTeamRequest(RaisedExpertProfile):
    avatar_url: BuiltinAvatarUrl = None


class TeamExpertAvatarUpdate(BaseModel):
    avatar_url: BuiltinAvatarUrl


class AddTeamExpertWorkflowRequest(BaseModel):
    """One workflow source: a marketplace listing, or one the team owns."""

    store_listing_version_id: str | None = Field(default=None, max_length=128)
    library_agent_id: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def exactly_one_source(self) -> "AddTeamExpertWorkflowRequest":
        if bool(self.store_listing_version_id) == bool(self.library_agent_id):
            raise ValueError(
                "Provide exactly one of store_listing_version_id, library_agent_id"
            )
        return self
