"""Pydantic request/response models for workspace management."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from backend.util.text_limits import (
    MAX_DESCRIPTION_LENGTH,
    MAX_ID_LENGTH,
    MAX_NAME_LENGTH,
)

# Who may hire, change, pause and archive the experts a team owns.
ExpertManagers = Literal["ADMINS", "MEMBERS"]


TeamNameTaken = Literal["team_name_taken"]


class TeamRefusal(BaseModel):
    """Why a team can't be made or changed as asked."""

    detail: str
    code: TeamNameTaken | None = Field(
        default=None,
        description="Set when another team has the name; absent for any other reason.",
    )


class CreateTeamRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=MAX_NAME_LENGTH)
    description: str | None = Field(default=None, max_length=MAX_DESCRIPTION_LENGTH)
    join_policy: str = Field("OPEN", max_length=MAX_NAME_LENGTH)  # OPEN or PRIVATE


class UpdateTeamRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=MAX_NAME_LENGTH)
    description: str | None = Field(default=None, max_length=MAX_DESCRIPTION_LENGTH)
    join_policy: str | None = Field(
        default=None, max_length=MAX_NAME_LENGTH
    )  # OPEN or PRIVATE
    expert_managers: ExpertManagers | None = Field(
        default=None,
        description="Who may manage the team's experts: its admins, or all members. "
        "The organization's owner and admins who are in the team always may.",
    )


class TeamAdminResponse(BaseModel):
    user_id: str
    name: str | None
    email: str


class TeamResponse(BaseModel):
    id: str
    name: str
    slug: str | None
    description: str | None
    is_default: bool
    join_policy: str
    org_id: str
    member_count: int
    is_member: bool
    created_at: datetime
    is_team_admin: bool = Field(
        default=False, description="Whether the caller is one of the team's admins."
    )
    expert_managers: ExpertManagers = Field(
        default="ADMINS",
        description="Who may manage the team's experts: its admins, or all members. "
        "The organization's owner and admins who are in the team always may.",
    )
    last_used_at: datetime | None = Field(
        default=None,
        description=(
            "When the caller last used the team, else when they joined it; "
            "null unless they are an active member."
        ),
    )
    workflow_count: int | None = Field(
        default=None,
        description=(
            "How many workflows the team has: for a single team, and in the list with "
            "detail=full; null for a team whose workflows the caller may not view."
        ),
    )
    admins: list[TeamAdminResponse] | None = Field(
        default=None,
        description="With detail=full, for organization owners and admins only.",
    )

    @staticmethod
    def from_db(
        ws,
        member_count: int = 0,
        is_member: bool = False,
        redact_description: bool = False,
        is_team_admin: bool = False,
        last_used_at: datetime | None = None,
    ) -> "TeamResponse":
        # redact_description hides the description of PRIVATE teams an org admin
        # can see for governance but isn't a member of ("governance without
        # surveillance"); name/member_count/join_policy stay visible.
        return TeamResponse(
            id=ws.id,
            name=ws.name,
            slug=ws.slug,
            description=None if redact_description else ws.description,
            is_default=ws.isDefault,
            join_policy=ws.joinPolicy,
            org_id=ws.orgId,
            member_count=member_count,
            is_member=is_member,
            created_at=ws.createdAt,
            is_team_admin=is_team_admin,
            expert_managers=ws.expertManagers,
            last_used_at=last_used_at,
        )


class TeamMemberResponse(BaseModel):
    id: str
    user_id: str
    email: str
    name: str | None
    is_admin: bool
    is_billing_manager: bool
    joined_at: datetime
    added_themselves: bool = Field(
        default=False,
        description="Whether they added themselves to this private team, as the "
        "organization's owner or an admin of it",
    )

    @staticmethod
    def from_db(member) -> "TeamMemberResponse":
        return TeamMemberResponse(
            id=member.id,
            user_id=member.userId,
            email=member.User.email if member.User else "",
            name=member.User.name if member.User else None,
            is_admin=member.isAdmin,
            is_billing_manager=member.isBillingManager,
            joined_at=member.joinedAt,
            added_themselves=member.invitedByUserId == member.userId,
        )


class AddTeamMemberRequest(BaseModel):
    user_id: str = Field(..., max_length=MAX_ID_LENGTH)
    is_admin: bool = False
    is_billing_manager: bool = False


class UpdateTeamMemberRequest(BaseModel):
    is_admin: bool | None = None
    is_billing_manager: bool | None = None
