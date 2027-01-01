"""Pydantic request/response models for organization management."""

import hashlib
import json
from datetime import datetime
from email.utils import getaddresses
from typing import Literal

from prisma.models import OrgCustomerSetup
from pydantic import BaseModel, Field, computed_field, field_validator, model_validator

from backend.api.features.store import media as store_media
from backend.copilot.rate_limit import SubscriptionTier
from backend.data.company_profile import CompanyText
from backend.util.text_limits import (
    MAX_EMAIL_LENGTH,
    MAX_ID_LENGTH,
    MAX_LIST_ENTRIES,
    MAX_NAME_LENGTH,
    IDText,
)

from .computers import MembersComputers, members_computers
from .team_model import TeamResponse

TeamPlanRefusalCode = Literal[
    # Its terms aren't the ones the person was shown.
    "team_plan_changed",
    # It can't start with this organization, or none waits any more.
    "team_plan_not_ready",
]


class CreateOrgRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=MAX_NAME_LENGTH)
    slug: str = Field(
        ...,
        min_length=1,
        max_length=MAX_NAME_LENGTH,
        pattern=r"^[a-z0-9][a-z0-9-]*$",
    )
    description: CompanyText = Field(
        default=None,
        description=(
            "What the company does. Otto and its experts read it in every chat "
            "there. Left out, it is what AutoGPT wrote when it set the customer "
            "up, if anything."
        ),
    )
    for_team_plan: bool = Field(
        default=False,
        description=(
            "Create it only together with the team plan AutoGPT set up for the "
            "caller (`team_plan_waiting`); refused (409) when that can't start."
        ),
    )
    team_plan_version: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "The `version` of the `team_plan_terms` the caller was shown. When the "
            "plan that would start has other terms by now, nothing is created (409)."
        ),
    )


class TeamPlanRefusal(BaseModel):
    """Why no organization was created."""

    detail: str
    code: TeamPlanRefusalCode | None = Field(
        default=None, description="Absent or null when it isn't about the team plan."
    )


class UpdateOrgRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=MAX_NAME_LENGTH)
    slug: str | None = Field(
        None,
        min_length=1,
        max_length=MAX_NAME_LENGTH,
        pattern=r"^[a-z0-9][a-z0-9-]*$",
    )
    description: CompanyText = Field(
        default=None,
        description=(
            "What the company does. Otto and its experts read it in every chat "
            "there. Empty clears it; left out, it stays as it is."
        ),
    )
    # Shared-memory hold buffer toggle. None → leave unchanged. Persisted to
    # Organization.settings["memory"]["holdBuffer"] — the exact key
    # copilot/graphiti/tiers.hold_buffer_enabled reads.
    memory_hold_buffer: bool | None = None
    members_computers_allowed: bool | None = Field(
        default=None,
        description=(
            "Whether members may use their own computers in this team "
            "organization's chats. Left out, it stays as it is."
        ),
    )
    members_screens_allowed: bool | None = Field(
        default=None,
        description=(
            "Whether Otto may see and control the screens of members' computers "
            "there. Left out, it stays as it is."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _pictures_are_uploaded(cls, data: object) -> object:
        """Refused rather than ignored, so a caller doesn't take it for saved."""
        if isinstance(data, dict) and "avatar_url" in data:
            raise ValueError("Upload the organization's picture instead")
        return data


class UpdateOrgData(BaseModel):
    """Structured data object for update_org DB function.

    Only these fields can be updated — no arbitrary dict keys.
    """

    name: str | None = None
    slug: str | None = None
    description: str | None = None
    avatar_url: str | None = None
    memory_hold_buffer: bool | None = None
    members_computers_allowed: bool | None = None
    members_screens_allowed: bool | None = None

    @property
    def about_computers(self) -> bool:
        """Whether it changes what members may do with their own computers."""
        return (
            self.members_computers_allowed is not None
            or self.members_screens_allowed is not None
        )


def settings_dict(settings: object) -> dict:
    """An Organization.settings value as a dict of the caller's own.

    The column can hold a parsed dict or the raw JSON-string form; anything
    unrecognized collapses to an empty dict so a read-modify-write never
    clobbers on malformed input (it just rebuilds from empty).
    """
    if isinstance(settings, str):
        try:
            settings = json.loads(settings)
        except json.JSONDecodeError:
            return {}
    return dict(settings) if isinstance(settings, dict) else {}


def _hold_buffer_from_settings(settings) -> bool:
    """Read ``settings["memory"]["holdBuffer"]``, defaulting to True.

    Mirrors ``copilot/graphiti/tiers.hold_buffer_enabled`` exactly (same key
    path, same default) so the API surfaces the value the shared-write
    governance path actually enforces. Any missing/malformed setting → True
    (the safer, review-gated default).
    """
    memory = settings_dict(settings).get("memory")
    if not isinstance(memory, dict):
        return True
    return bool(memory.get("holdBuffer", True))


def _uploaded_avatar(org_id: str, avatar_url: str | None) -> str | None:
    """The organization's picture if it is one it uploaded
    (`store_media.upload_media`), else None: a stored address that points
    anywhere else is never given out."""
    if avatar_url and store_media.is_org_avatar_path(org_id, avatar_url):
        return avatar_url
    return None


class OrgResponse(BaseModel):
    id: str
    name: str
    slug: str
    avatar_url: str | None
    description: str | None
    is_personal: bool
    member_count: int
    created_at: datetime
    # Reflects Organization.settings["memory"]["holdBuffer"]; True when absent.
    memory_hold_buffer: bool = True
    members_computers_allowed: bool = Field(
        default=True,
        description=(
            "Whether members may use their own computers in this organization's "
            "chats. A personal organization always allows it."
        ),
    )
    members_screens_allowed: bool = Field(
        default=True,
        description=(
            "Whether Otto may see and control the screens of members' computers "
            "there. Never while members_computers_allowed is false."
        ),
    )

    @staticmethod
    def from_db(org, member_count: int) -> "OrgResponse":
        settings = getattr(org, "settings", None)
        computers = (
            MembersComputers()
            if org.isPersonal
            else members_computers(settings_dict(settings))
        )
        return OrgResponse(
            id=org.id,
            name=org.name,
            slug=org.slug,
            avatar_url=_uploaded_avatar(org.id, org.avatarUrl),
            description=org.description,
            is_personal=org.isPersonal,
            member_count=member_count,
            created_at=org.createdAt,
            memory_hold_buffer=_hold_buffer_from_settings(settings),
            members_computers_allowed=computers.computers,
            members_screens_allowed=computers.screens,
        )


class WaitingPlanTerms(BaseModel):
    """What the team plan set up for someone gives, as they may read it: not
    AutoGPT's own note, nor its payment reference."""

    tier: SubscriptionTier
    seats: int
    ends_at: datetime | None = Field(
        description="When it ends; null for a plan that runs on."
    )
    credits: int = Field(
        description="Credits the organization starts with, 100 to a dollar."
    )

    @computed_field(
        description="Changes with any of these terms, and only with them. Sent back as "
        "`team_plan_version` to start the plan as it was shown."
    )
    @property
    def version(self) -> str:
        # Named one by one: what is only shown beside them later is no term.
        said = self.model_dump_json(include={"tier", "seats", "ends_at", "credits"})
        return hashlib.sha256(said.encode()).hexdigest()[:16]

    @staticmethod
    def of(setup: OrgCustomerSetup) -> "WaitingPlanTerms":
        return WaitingPlanTerms(
            tier=SubscriptionTier(setup.planTier),
            seats=setup.seats,
            ends_at=setup.endsAt,
            credits=setup.credits or 0,
        )


class DefaultOrgResponse(OrgResponse):
    """The caller's personal organization, with its default team and what the
    caller may do."""

    default_team: TeamResponse | None = Field(
        default=None,
        description=(
            "The organization's default team, as the workspace list shows it; "
            "null if it has none. Opens a personal account's workspace without "
            "a second request."
        ),
    )
    can_create_organization: bool = Field(
        description=(
            "Whether this account may create a team organization or convert its "
            "personal one. Access inherited from someone else's team "
            "organization doesn't count."
        )
    )
    covering_org_id: str | None = Field(
        default=None,
        description=(
            "The team organization whose plan covers the caller, the one they "
            "joined most recently if several do, when their personal "
            "organization would ask them for a plan (none of their own, "
            "payments on). A device with no workspace saved opens it rather "
            "than that paywall. Null otherwise, and with organizations off."
        ),
    )
    team_plan_ready: bool | None = Field(
        default=False,
        description=(
            "AutoGPT set up a team plan for the caller, which starts when they "
            "create their team organization. Told to every account that may "
            "create one. Null when that couldn't be read."
        ),
    )
    team_plan_waiting: bool | None = Field(
        default=False,
        description=(
            "`team_plan_ready`, for a caller who would otherwise meet the "
            "paywall: no organization's plan covers them and they have none of "
            "their own. The paywall offers the team plan first. Null when that "
            "couldn't be read."
        ),
    )
    team_plan_organization_name: str | None = Field(
        default=None,
        description=(
            "The name that organization has to have, when the plan was set up "
            "for one."
        ),
    )
    team_plan_about: str | None = Field(
        default=None,
        description=(
            "What AutoGPT wrote about the company when it set that plan up, to "
            "start its description from."
        ),
    )
    team_plan_terms: WaitingPlanTerms | None = Field(
        default=None,
        description="What that plan gives; null while none is ready.",
    )


class OrgMemberResponse(BaseModel):
    id: str
    user_id: str
    email: str
    name: str | None
    is_owner: bool
    is_admin: bool
    is_billing_manager: bool
    is_you: bool = Field(
        description="Whether this is the person asking, or the one staff act as."
    )
    joined_at: datetime

    @staticmethod
    def from_db(member, viewer_id: str | None) -> "OrgMemberResponse":
        """*member* as *viewer_id* reads them."""
        return OrgMemberResponse(
            id=member.id,
            user_id=member.userId,
            email=member.User.email if member.User else "",
            name=member.User.name if member.User else None,
            is_owner=member.isOwner,
            is_admin=member.isAdmin,
            is_billing_manager=member.isBillingManager,
            is_you=member.userId == viewer_id,
            joined_at=member.joinedAt,
        )


class UpdateMemberRequest(BaseModel):
    is_admin: bool | None = None
    is_billing_manager: bool | None = None


class TransferOwnershipRequest(BaseModel):
    new_owner_id: str = Field(..., max_length=MAX_ID_LENGTH)


class OrgAliasResponse(BaseModel):
    id: str
    alias_slug: str
    alias_type: str
    created_at: datetime

    @staticmethod
    def from_db(alias) -> "OrgAliasResponse":
        return OrgAliasResponse(
            id=alias.id,
            alias_slug=alias.aliasSlug,
            alias_type=alias.aliasType,
            created_at=alias.createdAt,
        )


class CreateAliasRequest(BaseModel):
    alias_slug: str = Field(
        ...,
        min_length=1,
        max_length=MAX_NAME_LENGTH,
        pattern=r"^[a-z0-9][a-z0-9-]*$",
    )


class CreateInvitationRequest(BaseModel):
    email: str = Field(..., max_length=MAX_EMAIL_LENGTH)
    is_admin: bool = False
    is_billing_manager: bool = False
    team_ids: list[IDText] = Field(default_factory=list, max_length=MAX_LIST_ENTRIES)

    @field_validator("email")
    @classmethod
    def _normalize_email(cls, email: str) -> str:
        # One address, stored lowercase: it goes to the email provider's To
        # field as it is, and the invitee's pending list matches it exactly.
        return one_email_address(email)


def one_email_address(email: str) -> str:
    """*email* trimmed and lowercased, refused unless it is one address."""
    email = email.strip().lower()
    if not email:
        raise ValueError("email must not be blank")
    if not _one_address(email):
        raise ValueError("email must be one email address")
    return email


def _one_address(email: str) -> bool:
    """*email* is one plain address: no list, display name, quoting or line
    break. Any domain, reserved ones such as ``.local`` included, as a
    self-hosted deployment's accounts may use them."""
    local, at, domain = email.partition("@")
    return (
        bool(local and at and domain)
        and "@" not in domain
        and not any(ch.isspace() or ch in ',;<>()[]"\\' for ch in email)
        and getaddresses([email]) == [("", email)]
    )


class InvitedTeam(BaseModel):
    """A team an invitation is for, also to a reader who isn't in it."""

    id: str
    name: str
    is_private: bool


class _Invitation(BaseModel):
    id: str
    email: str
    is_admin: bool
    is_billing_manager: bool
    # token intentionally excluded — only returned on creation
    expires_at: datetime
    created_at: datetime
    team_ids: list[str]


class InvitationResponse(_Invitation):
    """One in the organization's list, which alone says who sent it and names its
    teams."""

    invited_by: str | None = Field(
        default=None,
        description="Who sent it, as the member list names them. Null once their "
        "account is gone.",
    )
    invited_by_user_id: str | None = Field(
        default=None,
        description="Who sent it. Removing them from the organization revokes it.",
    )
    teams: list[InvitedTeam] = Field(
        default_factory=list,
        description="The teams it is for, without those deleted since.",
    )

    @staticmethod
    def from_db(inv) -> "InvitationResponse":
        return InvitationResponse(
            id=inv.id,
            email=inv.email,
            is_admin=inv.isAdmin,
            is_billing_manager=inv.isBillingManager,
            expires_at=inv.expiresAt,
            created_at=inv.createdAt,
            team_ids=inv.teamIds,
            invited_by_user_id=inv.invitedByUserId,
        )


class InvitationCreateResponse(_Invitation):
    """Returned only by create and resend: includes the token, which the
    invitation's link carries."""

    token: str
    email_sent: bool = Field(
        default=False,
        description=(
            "Whether the invitation's link was emailed to its address. When it "
            "wasn't, the link can be shared by hand."
        ),
    )
    join_url: str | None = Field(
        default=None,
        description=(
            "The invitation's link, as its email carries it. None when the "
            "server has no frontend address (FRONTEND_BASE_URL) to build it on."
        ),
    )

    @staticmethod
    def from_db(
        inv, email_sent: bool = False, join_url: str | None = None
    ) -> "InvitationCreateResponse":
        return InvitationCreateResponse(
            id=inv.id,
            email=inv.email,
            is_admin=inv.isAdmin,
            is_billing_manager=inv.isBillingManager,
            token=inv.token,
            expires_at=inv.expiresAt,
            created_at=inv.createdAt,
            team_ids=inv.teamIds,
            email_sent=email_sent,
            join_url=join_url,
        )


class InvitationAcceptResponse(BaseModel):
    orgId: str
    message: str
    invited_by: str | None = Field(
        default=None,
        description=(
            "Who sent the invitation, as the list of one's invitations names "
            "them. None once their account is gone."
        ),
    )


InvitationStatus = Literal["pending", "accepted", "revoked", "expired"]


class InvitationDetailsResponse(BaseModel):
    """An invitation as its link shows it to a signed-in account. An account
    it wasn't sent to gets only the organization's name and, partly hidden,
    the address it went to; the rest is None for it."""

    org_id: str | None = Field(
        description=(
            "None for an account the invitation wasn't sent to, unless it is "
            "already a member of the org."
        )
    )
    org_name: str
    invited_by: str | None = Field(
        description=(
            "Who sent it, as the members list shows them: name, else email. "
            "None once their account is gone, and for an account it wasn't "
            "sent to."
        )
    )
    email: str = Field(
        description=(
            "The address it was sent to; partly hidden unless it is the "
            "signed-in account's."
        )
    )
    email_matches: bool
    status: InvitationStatus | None = Field(
        description="None for an account the invitation wasn't sent to."
    )
    is_member: bool = Field(
        description="Whether the signed-in account is already a member of the org."
    )
    is_admin: bool | None = Field(
        description="None for an account the invitation wasn't sent to."
    )
    is_billing_manager: bool | None = Field(
        description="None for an account the invitation wasn't sent to."
    )
    expires_at: datetime | None = Field(
        description="None for an account the invitation wasn't sent to."
    )


class UserInvitationResponse(BaseModel):
    """Invitation as seen by the INVITEE (GET /invitations/pending).

    Includes the inviting organization's display information. The token stays
    in the invitation's email; the invitee accepts or declines from this list
    by id instead.
    """

    id: str
    org_id: str
    org_name: str
    org_slug: str
    is_admin: bool
    is_billing_manager: bool
    invited_by: str | None = Field(
        default=None,
        description=(
            "Who sent it, as its email and its link name them: name, else email. "
            "None once their account is gone."
        ),
    )
    expires_at: datetime
    created_at: datetime

    @staticmethod
    def from_db(inv, invited_by: str | None) -> "UserInvitationResponse":
        return UserInvitationResponse(
            id=inv.id,
            org_id=inv.orgId,
            org_name=inv.Org.name if inv.Org else "",
            org_slug=inv.Org.slug if inv.Org else "",
            is_admin=inv.isAdmin,
            is_billing_manager=inv.isBillingManager,
            invited_by=invited_by,
            expires_at=inv.expiresAt,
            created_at=inv.createdAt,
        )
