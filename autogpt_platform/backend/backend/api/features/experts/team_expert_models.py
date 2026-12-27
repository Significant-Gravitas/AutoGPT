"""What the API takes and answers for the experts a team owns."""

from datetime import datetime
from typing import Annotated, Literal

import prisma.models
from pydantic import (
    AfterValidator,
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from backend.api.features.experts.avatar_catalog import is_builtin_avatar_url
from backend.api.features.experts.experts_db import to_model
from backend.api.features.experts.models import (
    EXPERT_AVATAR_URL_MAX_LENGTH,
    ExpertSetupStatus,
    ExpertWorkflowRef,
    RaisedExpertProfile,
    strip_expert_name,
)
from backend.copilot.autopilot_mode import AutopilotMode
from backend.data.expert_access import ExpertAccess, TeamExpertStanding
from backend.data.shared_credentials import SharedCredential
from backend.integrations.service_identity import (
    UNKNOWN_MCP_SERVICE,
    ServiceIdentity,
    credential_display_name,
    service_for_credential,
)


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


class TeamExpertPermissions(BaseModel):
    """What the caller may do with a team's experts."""

    access: Literal["team_admin", "team_member", "view"] = Field(
        description="In the team as its admin or a member, or only looking at it."
    )
    can_manage: bool = Field(description="Hire, change and resume its experts.")
    can_stop: bool = Field(description="Pause and archive them.")
    can_chat: bool = Field(
        default=False, description="Start a chat with one of its experts."
    )

    @staticmethod
    def of(
        standing: TeamExpertStanding, *, chats: bool = False
    ) -> "TeamExpertPermissions":
        """*chats* is whether chats with a team's expert are on for them."""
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
            can_chat=chats and access != "view",
        )


class TeamExpertBudgets(BaseModel):
    """The spending limits in force, in credits; null means no limit. Setting a
    weekly one to null puts back the platform's default, and to 0 removes it."""

    weekly: int | None
    daily: int | None
    five_hour: int | None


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
    setup_status: ExpertSetupStatus
    setup_failures: list[str] = Field(
        description="Workflows the hire couldn't install; hiring again retries them."
    )

    @staticmethod
    def of(
        row: prisma.models.Expert,
        standing: TeamExpertStanding,
        connected_providers: list[str],
    ) -> "TeamExpert":
        """*row*, a team's, with its workflows included, as someone of *standing*
        sees it. Its limits and who hired it are for the team, and for the
        organization's owner and admins, who may stop it."""
        if row.organizationId is None or row.teamId is None:
            raise ValueError(f"Expert #{row.id} is not a team's")
        expert = to_model(row)
        only_looks = standing.access is ExpertAccess.VIEW and not standing.may_stop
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
            workflows=expert.workflows,
            budgets=(
                None
                if only_looks
                else TeamExpertBudgets(
                    weekly=expert.weekly_budget,
                    daily=expert.daily_budget,
                    five_hour=expert.five_hour_budget,
                )
            ),
            connected_providers=connected_providers,
            autopilot_mode=expert.autopilot_mode,
            paused_at=expert.schedules_paused_at,
            setup_status=expert.setup_status,
            setup_failures=expert.setup_failures,
        )


class TeamExpertDetail(BaseModel):
    expert: TeamExpert
    permissions: TeamExpertPermissions
    waits_for_spend_approval: bool = Field(
        default=False,
        description="It reached the approval threshold: its paid work is refused "
        "until someone who manages the team's experts approves more.",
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
