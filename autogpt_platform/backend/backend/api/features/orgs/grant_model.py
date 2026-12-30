"""Pydantic request/response models for agent-graph grants (share-with-team)."""

from datetime import datetime
from enum import Enum

from prisma.enums import GrantCredentialMode
from prisma.models import AgentGraph, AgentGraphGrant
from pydantic import BaseModel, Field

from backend.util.models import GraphVersion
from backend.util.text_limits import MAX_ID_LENGTH, MAX_NAME_LENGTH


class CreateGrantRequest(BaseModel):
    # v1 accepts TEAM only; the field exists so enabling USER/PERSONA later is
    # a validation change, not an API break.
    principal_type: str = Field(default="TEAM", max_length=MAX_NAME_LENGTH)
    principal_id: str = Field(..., min_length=1, max_length=MAX_ID_LENGTH)
    # None pins to the graph's current active version.
    graph_version: GraphVersion | None = None
    # VIEW or EXECUTE
    capability: str = Field(default="EXECUTE", max_length=MAX_NAME_LENGTH)
    # CONSUMER only: whoever runs a shared workflow uses their own connections
    # (SECRT-3068); OWNER is refused.
    credential_mode: str = Field(default="CONSUMER", max_length=MAX_NAME_LENGTH)
    follow_latest: bool = False


class GrantResponse(BaseModel):
    id: str
    agent_graph_id: str
    agent_graph_version: int
    follow_latest: bool
    principal_type: str
    principal_id: str
    capability: str
    credential_mode: str
    org_id: str
    created_by_user_id: str
    created_at: datetime
    may_stop: bool = Field(
        default=True,
        description="Whether the caller may stop it and, if they may share the "
        "workflow, change it",
    )

    @staticmethod
    def from_db(grant, *, may_stop: bool = True) -> "GrantResponse":
        return GrantResponse(
            id=grant.id,
            agent_graph_id=grant.agentGraphId,
            agent_graph_version=grant.agentGraphVersion,
            follow_latest=grant.followLatest,
            principal_type=grant.principalType,
            principal_id=grant.principalId,
            capability=grant.capability,
            # A run uses its runner's connections; a row stored as OWNER
            # before SECRT-3068 runs that way too, so it reads as CONSUMER.
            credential_mode=GrantCredentialMode.CONSUMER,
            org_id=grant.organizationId,
            created_by_user_id=grant.createdByUserId,
            created_at=grant.createdAt,
            may_stop=may_stop,
        )


class CannotShareReason(str, Enum):
    """Why someone may not share a workflow, or change a share of it, as the
    list of its shares reports in `cannot_share_reason`. Seeing or stopping
    its shares is refused only as NOT_ALLOWED."""

    # An organization owner or admin outside the team the workflow lives in.
    JOIN_TEAM = "join_team"
    # The team the workflow lives in was deleted.
    TEAM_DELETED = "team_deleted"
    # Not its maker, an admin of the team that owns it, or an owner or admin.
    NOT_ALLOWED = "not_allowed"


class TeamToJoin(BaseModel):
    """The team a workflow lives in, which the caller joins to share it."""

    id: str
    name: str
    can_join: bool = Field(description="Whether they may join it themselves")


class GrantListResponse(BaseModel):
    """A workflow's shares, and whether the caller may share it."""

    grants: list[GrantResponse]
    may_share: bool = Field(
        description="Whether the caller may share the workflow, or change a share"
    )
    only_own_teams: bool = Field(
        default=False,
        description="Whether they may share it only with teams they are in: they made "
        "it, and aren't one of its team's admins",
    )
    cannot_share_reason: CannotShareReason | None = Field(
        default=None, description="Why the caller may not share it, when they may not"
    )
    team_to_join: TeamToJoin | None = Field(
        default=None,
        description="The workflow's team, when joining it would let them share",
    )


class ReceivedGrantResponse(BaseModel):
    id: str
    agent_graph_id: str
    agent_graph_version: int
    follow_latest: bool
    principal_id: str
    capability: str
    credential_mode: str
    graph_name: str | None
    graph_description: str | None
    created_at: datetime
    shared_by_name: str | None = Field(
        default=None,
        description="Who shared it, as the members list names them; for someone who "
        "has left, only by a name they gave.",
    )
    from_team_id: str | None = Field(
        default=None,
        description="The team that owns it, if the caller may see that team. Null for "
        "a person's own workflow too.",
    )
    from_team_name: str | None = None
    has_external_trigger: bool = Field(
        default=False, description="Whether it starts by itself, from a trigger."
    )

    @staticmethod
    def of(
        grant: AgentGraphGrant,
        graph: AgentGraph | None,
        *,
        shared_by: str | None,
        from_team_id: str | None,
        from_team_name: str | None,
        has_external_trigger: bool,
    ) -> "ReceivedGrantResponse":
        """*graph* is the version *grant* opens."""
        return ReceivedGrantResponse(
            id=grant.id,
            agent_graph_id=grant.agentGraphId,
            agent_graph_version=grant.agentGraphVersion,
            follow_latest=grant.followLatest,
            principal_id=grant.principalId,
            capability=grant.capability,
            credential_mode=GrantCredentialMode.CONSUMER,
            graph_name=graph.name if graph else None,
            graph_description=graph.description if graph else None,
            created_at=grant.createdAt,
            shared_by_name=shared_by,
            from_team_id=from_team_id,
            from_team_name=from_team_name,
            has_external_trigger=has_external_trigger,
        )
