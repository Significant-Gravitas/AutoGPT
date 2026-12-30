"""
V2 External API - Request and Response Models

This module defines all request and response models for the v2 external API.
All models are self-contained and specific to the external API contract.

Route files should import models from here rather than defining them locally.
"""

from __future__ import annotations

from datetime import date as date_
from datetime import datetime, timezone
from enum import Enum
from typing import TYPE_CHECKING, Any, Collection, Literal, Optional, Self, TypeAlias

from pydantic import (
    AwareDatetime,
    BaseModel,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

import backend.blocks._base as block_types
from backend.data.credential_scope import scope_error
from backend.data.model import CredentialsMetaInput
from backend.integrations.providers import ProviderName
from backend.util.models import GraphVersion
from backend.util.text_limits import (
    MAX_CRON_LENGTH,
    MAX_DESCRIPTION_LENGTH,
    MAX_GRAPH_NAME_LENGTH,
    MAX_ID_LENGTH,
    MAX_INSTRUCTIONS_LENGTH,
    MAX_LIST_ENTRIES,
    MAX_NAME_LENGTH,
    MAX_SECRET_LENGTH,
    MAX_SUMMARY_LENGTH,
    MAX_URL_LENGTH,
    UNSAVEABLE_CHARACTER,
    NameText,
    SecretText,
    URLText,
)
from backend.util.timezone_utils import validate_timezone

if TYPE_CHECKING:
    from backend.api.features.graph_executions.review.model import (
        PendingHumanReviewModel,
    )
    from backend.api.features.library.model import LibraryAgent as _LibraryAgent
    from backend.api.features.library.model import (
        LibraryAgentPreset as _LibraryAgentPreset,
    )
    from backend.api.features.library.model import LibraryFolder as _LibraryFolder
    from backend.api.features.library.model import (
        LibraryFolderTree as _LibraryFolderTree,
    )
    from backend.api.features.store.model import (
        CreatorDetails,
    )
    from backend.api.features.store.model import ProfileDetails as _ProfileDetails
    from backend.api.features.store.model import (
        StoreAgent,
        StoreAgentDetails,
        StoreSubmission,
    )
    from backend.data.credit import InvoiceListItem as _InvoiceListItem
    from backend.data.execution import GraphExecutionMeta, GraphExecutionWithNodes
    from backend.data.execution_cost_summary import UserExecutionCostSummary
    from backend.data.graph import Graph as _Graph
    from backend.data.graph import GraphMeta as _GraphMeta
    from backend.data.graph import GraphModel as _GraphModel
    from backend.data.graph import GraphSettings as _GraphSettings
    from backend.data.model import Credentials, UserCreditTransaction
    from backend.executor.scheduler import GraphExecutionJobInfo

# ============================================================================
# Common/Shared Models
# ============================================================================


class TenantedResource(BaseModel):
    """Fields identifying which organization and team a resource belongs to."""

    organization_id: Optional[str] = Field(
        default=None, description="Organization the resource belongs to"
    )
    team_id: Optional[str] = Field(
        default=None,
        description="Team within the organization; null means organization-wide",
    )


class TenantOrganization(BaseModel):
    """The organization a request acts in."""

    id: str
    name: str
    is_personal: bool = Field(
        description="Whether this is the caller's own single-member organization"
    )


class TenantTeam(BaseModel):
    """The team a request acts in, within its organization."""

    id: str
    name: str


class Identity(BaseModel):
    """Who the credentials act as, and where."""

    user_id: str
    email: str
    name: Optional[str] = None
    timezone: str
    organization: TenantOrganization
    team: Optional[TenantTeam] = Field(
        default=None,
        description="Team the request acts in; null means organization-wide",
    )
    scopes: list[str] = Field(description="Permissions granted to these credentials")
    credential_type: Literal["api_key", "oauth"]


# ============================================================================
# Graph Models
# ============================================================================


class GraphLink(BaseModel):
    """A link between two nodes in a graph."""

    id: str
    source_id: str = Field(description="ID of the source node")
    sink_id: str = Field(description="ID of the target node")
    source_name: str = Field(description="Output pin name on source node")
    sink_name: str = Field(description="Input pin name on target node")
    is_static: bool = Field(
        default=False, description="Whether this link provides static data"
    )


class GraphNode(BaseModel):
    """A node in an agent graph."""

    id: str
    block_id: str = Field(description="ID of the block type")
    input_default: dict[str, Any] = Field(
        default_factory=dict, description="Default input values"
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Node metadata (e.g., position)"
    )


class GraphCreateRequest(BaseModel):
    """Graph model for creating or updating an agent graph."""

    name: str = Field(max_length=MAX_GRAPH_NAME_LENGTH, description="Graph name")
    description: str = Field(
        default="", max_length=MAX_INSTRUCTIONS_LENGTH, description="Graph description"
    )
    nodes: list[GraphNode] = Field(description="List of nodes")
    links: list[GraphLink] = Field(description="Links between nodes")
    is_active: bool = Field(default=True, description="Whether this version is active")

    # Postgres text columns cannot store NUL; reject it here so the caller
    # gets a 422 instead of a 500 from the database write.
    @field_validator("name", "description")
    @classmethod
    def _text_must_not_contain_nul(cls, value: str, info: ValidationInfo) -> str:
        if "\x00" in value:
            raise ValueError(f"Workflow {info.field_name} {UNSAVEABLE_CHARACTER}")
        return value

    def to_internal(
        self,
        *,
        id: str,
        version: int,
    ) -> "_Graph":
        from backend.data.graph import Graph as _Graph
        from backend.data.graph import Link as _Link
        from backend.data.graph import Node as _Node

        return _Graph(
            id=id,  # "" triggers UUID generation
            version=version,
            is_active=self.is_active,
            name=self.name,
            description=self.description,
            nodes=[
                _Node(
                    id=node.id,
                    block_id=node.block_id,
                    input_default=node.input_default,
                    metadata=node.metadata,
                )
                for node in self.nodes
            ],
            links=[
                _Link(
                    id=link.id,
                    source_id=link.source_id,
                    sink_id=link.sink_id,
                    source_name=link.source_name,
                    sink_name=link.sink_name,
                    is_static=link.is_static,
                )
                for link in self.links
            ],
        )


class GraphMeta(TenantedResource):
    """Existing agent graph metadata (summary information)."""

    id: str
    version: int
    is_active: bool
    name: str
    description: str
    instructions: str | None
    recommended_schedule_cron: str | None
    created_at: datetime

    forked_from_id: str | None
    forked_from_version: int | None

    @classmethod
    def from_internal(cls, graph: _GraphMeta) -> Self:
        return cls(
            id=graph.id,
            version=graph.version,
            is_active=graph.is_active,
            name=graph.name,
            description=graph.description,
            instructions=graph.instructions,
            recommended_schedule_cron=graph.recommended_schedule_cron,
            created_at=graph.created_at,
            forked_from_id=graph.forked_from_id,
            forked_from_version=graph.forked_from_version,
            organization_id=graph.organization_id,
            team_id=graph.team_id,
        )


class Graph(GraphMeta):
    """Existing agent graph details, including nodes and links."""

    nodes: list[GraphNode]
    links: list[GraphLink]
    input_schema: dict[str, Any] = Field(description="Input schema for the graph")
    output_schema: dict[str, Any] = Field(description="Output schema for the graph")
    credentials_input_schema: dict[str, Any] = Field(
        description="Schema for required credentials"
    )

    @classmethod
    def from_internal(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, graph: _GraphModel
    ) -> Self:
        return cls(
            id=graph.id,
            version=graph.version,
            is_active=graph.is_active,
            name=graph.name,
            description=graph.description,
            instructions=graph.instructions,
            recommended_schedule_cron=graph.recommended_schedule_cron,
            created_at=graph.created_at,
            forked_from_id=graph.forked_from_id,
            forked_from_version=graph.forked_from_version,
            organization_id=graph.organization_id,
            team_id=graph.team_id,
            input_schema=graph.input_schema,
            output_schema=graph.output_schema,
            credentials_input_schema=graph.credentials_input_schema,
            nodes=[
                GraphNode(
                    id=node.id,
                    block_id=node.block_id,
                    input_default=node.input_default,
                    metadata=node.metadata,
                )
                for node in graph.nodes
            ],
            links=[
                GraphLink(
                    id=link.id,
                    source_id=link.source_id,
                    sink_id=link.sink_id,
                    source_name=link.source_name,
                    sink_name=link.sink_name,
                    is_static=link.is_static,
                )
                for link in graph.links
            ],
        )


class GraphSettings(BaseModel):
    """Settings for a graph."""

    human_in_the_loop_safe_mode: Optional[bool] = Field(
        default=None, description="Enable safe mode for human-in-the-loop blocks"
    )

    def to_internal(self) -> "_GraphSettings":
        from backend.data.graph import GraphSettings as _GraphSettings

        settings = _GraphSettings()
        if self.human_in_the_loop_safe_mode is not None:
            settings.human_in_the_loop_safe_mode = self.human_in_the_loop_safe_mode
        return settings


class GraphSetActiveVersionRequest(BaseModel):
    """Request to set the active graph version."""

    active_graph_version: GraphVersion = Field(
        description="Version number to set as active"
    )


# ============================================================================
# Block Models
# ============================================================================


class BlockType(str, Enum):
    """What kind of block this is.

    The internal enum's values are UI labels ("Human In The Loop"); v2 publishes
    identifiers, so its own values are the member names.
    """

    STANDARD = "STANDARD"
    INPUT = "INPUT"
    OUTPUT = "OUTPUT"
    NOTE = "NOTE"
    WEBHOOK = "WEBHOOK"
    WEBHOOK_MANUAL = "WEBHOOK_MANUAL"
    AGENT = "AGENT"
    AI = "AI"
    AYRSHARE = "AYRSHARE"
    HUMAN_IN_THE_LOOP = "HUMAN_IN_THE_LOOP"
    MCP_TOOL = "MCP_TOOL"


class BlockCostType(str, Enum):
    """What a block's cost is charged per."""

    RUN = "run"
    BYTE = "byte"
    SECOND = "second"
    ITEMS = "items"
    COST_USD = "cost_usd"
    TOKENS = "tokens"


class BlockInfo(BaseModel):
    """A building block that can be used in graphs."""

    id: str
    name: str
    description: str
    categories: list["BlockCategoryInfo"]
    contributors: list["BlockContributorInfo"]
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    static_output: bool
    block_type: BlockType
    costs: list["BlockCostInfo"]

    @classmethod
    def from_internal(cls, b: block_types.AnyBlockSchema) -> "BlockInfo":
        from backend.data.credit import get_block_cost

        return cls(
            id=b.id,
            name=b.name,
            description=b.description,
            categories=[
                BlockCategoryInfo(category=c.name, description=c.value)
                for c in b.categories
            ],
            contributors=[BlockContributorInfo(name=c.name) for c in b.contributors],
            input_schema=b.input_schema.jsonschema(),
            output_schema=b.output_schema.jsonschema(),
            static_output=b.static_output,
            block_type=BlockType[b.block_type.name],
            costs=[
                BlockCostInfo(
                    cost_type=BlockCostType(c.cost_type.value),
                    cost_filter=c.cost_filter,
                    cost_cents=c.cost_amount,
                )
                for c in get_block_cost(b)
            ],
        )


class BlockCategoryInfo(BaseModel):
    """A block's category."""

    category: str = Field(description="Category identifier")
    description: str = Field(description="Category description")


class BlockCostInfo(BaseModel):
    """Cost information for a block."""

    cost_type: BlockCostType = Field(description="What the cost is charged per")
    cost_filter: dict[str, Any] = Field(
        description="Partial node input that, if it matches the input "
        "for an execution of this block, applies this cost to it"
    )
    cost_cents: int = Field(description="Cost per {cost_type}, in cents")


class BlockContributorInfo(BaseModel):
    name: str


# ============================================================================
# Schedule Models
# ============================================================================


class AgentRunSchedule(BaseModel):
    """An execution schedule for an agent."""

    id: str
    name: str
    graph_id: str
    graph_version: int
    cron: str = Field(description="Cron expression for the schedule")
    timezone: str = Field(description="Timezone the cron expression is read in")
    inputs: dict[str, Any] = Field(description="Input values for each scheduled run")
    next_run_time: Optional[datetime]

    @classmethod
    def from_internal(cls, job: GraphExecutionJobInfo) -> Self:
        return cls(
            id=job.id,
            name=job.name or "",
            graph_id=job.graph_id,
            graph_version=job.graph_version,
            cron=job.cron,
            timezone=job.timezone,
            inputs=job.input_data,
            next_run_time=(
                datetime.fromisoformat(job.next_run_time) if job.next_run_time else None
            ),
        )


class AgentRunScheduleCreateRequest(BaseModel):
    """Request to create a schedule."""

    graph_id: str = Field(
        max_length=MAX_ID_LENGTH, description="Graph to run on this schedule"
    )
    name: str = Field(
        max_length=MAX_NAME_LENGTH, description="Display name for the schedule"
    )
    cron: str = Field(
        max_length=MAX_CRON_LENGTH,
        description="Cron expression (e.g., '0 9 * * *' for 9am daily)",
    )
    inputs: dict[str, Any] = Field(
        default_factory=dict, description="Input values for each scheduled run"
    )
    credentials_inputs: dict[str, CredentialsMetaInput] = Field(
        default_factory=dict,
        description=(
            "Credentials for each scheduled run, keyed by the `field_name` of each "
            "of the graph's credential requirements"
        ),
    )
    graph_version: Optional[GraphVersion] = Field(
        default=None, description="Graph version (default: active version)"
    )
    timezone: Optional[str] = Field(
        default=None,
        max_length=MAX_NAME_LENGTH,
        description=(
            "Timezone for schedule (e.g., 'America/New_York'). "
            "Defaults to user's timezone."
        ),
    )

    @field_validator("timezone")
    @classmethod
    def _is_a_known_timezone(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not validate_timezone(value):
            raise ValueError(
                f"Unknown timezone '{value}'; use an IANA name such as "
                "'America/New_York'"
            )
        return value


# ============================================================================
# Library Models
# ============================================================================


class TriggerSetupInfo(BaseModel):
    """
    Trigger configuration requirements for agents that support webhook triggers.

    Use `config_schema` and `credentials_input_name` to populate the
    `trigger_config` and `agent_credentials` fields when calling
    ``POST /library/presets/setup-trigger``.
    """

    provider: str = Field(description="Trigger provider (e.g. 'github')")
    config_schema: dict[str, Any] = Field(
        description="JSON Schema for the trigger block's input"
    )
    credentials_input_name: Optional[str] = Field(
        description=(
            "Name of the credentials input field, if the trigger requires credentials"
        )
    )


class LibraryAgent(TenantedResource):
    """An agent in the user's library."""

    id: str
    graph_id: str
    graph_version: int
    name: str
    description: str
    is_favorite: bool
    can_access_graph: bool
    is_latest_version: bool
    image_url: Optional[str]
    creator_name: str
    input_schema: dict[str, Any] = Field(description="Input schema for the agent")
    output_schema: dict[str, Any] = Field(description="Output schema for the agent")
    trigger_setup_info: Optional[TriggerSetupInfo] = Field(
        default=None,
        description="Trigger configuration requirements; "
        "present if the agent has a webhook trigger input",
    )
    recommended_schedule_cron: str | None
    folder_id: Optional[str] = Field(
        default=None, description="ID of the folder this agent is in"
    )
    folder_name: Optional[str] = Field(
        default=None, description="Name of the folder this agent is in"
    )
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_internal(cls, agent: _LibraryAgent) -> Self:
        trigger_info = None
        if agent.trigger_setup_info:
            trigger_info = TriggerSetupInfo(
                provider=agent.trigger_setup_info.provider,
                config_schema=agent.trigger_setup_info.config_schema,
                credentials_input_name=agent.trigger_setup_info.credentials_input_name,
            )

        return cls(
            id=agent.id,
            graph_id=agent.graph_id,
            graph_version=agent.graph_version,
            name=agent.name,
            description=agent.description,
            is_favorite=agent.is_favorite,
            can_access_graph=agent.can_access_graph,
            is_latest_version=agent.is_latest_version,
            image_url=agent.image_url,
            creator_name=agent.creator_name,
            input_schema=agent.input_schema,
            output_schema=agent.output_schema,
            trigger_setup_info=trigger_info,
            recommended_schedule_cron=agent.recommended_schedule_cron,
            folder_id=agent.folder_id,
            organization_id=agent.organization_id,
            team_id=agent.team_id,
            folder_name=agent.folder_name,
            created_at=agent.created_at,
            updated_at=agent.updated_at,
        )


class LibraryAgentUpdateRequest(BaseModel):
    """Request to update a library agent."""

    auto_update_version: Optional[bool] = None
    graph_version: Optional[GraphVersion] = None
    is_favorite: Optional[bool] = None
    is_archived: Optional[bool] = None
    folder_id: Optional[str] = Field(default=None, max_length=MAX_ID_LENGTH)


class AgentRunRequest(BaseModel):
    """Request to execute an agent."""

    inputs: dict[str, Any] = Field(
        default_factory=dict, description="Input values for the agent"
    )
    credentials_inputs: dict[str, CredentialsMetaInput] = Field(
        default_factory=dict,
        description=(
            "Credentials for the agent, keyed by the `field_name` of each of its "
            "credential requirements"
        ),
    )


# ============================================================================
# Library Folder Models
# ============================================================================


class LibraryFolder(TenantedResource):
    """A folder for organizing library agents."""

    id: str
    name: str
    icon: Optional[str]
    color: Optional[str]
    parent_id: Optional[str]
    agent_count: int
    subfolder_count: int
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_internal(cls, f: _LibraryFolder) -> Self:
        return cls(
            id=f.id,
            name=f.name,
            icon=f.icon,
            color=f.color,
            parent_id=f.parent_id,
            agent_count=f.agent_count,
            subfolder_count=f.subfolder_count,
            organization_id=f.organization_id,
            team_id=f.team_id,
            created_at=f.created_at,
            updated_at=f.updated_at,
        )


class LibraryFolderTree(BaseModel):
    """Recursive folder tree node."""

    id: str
    name: str
    icon: Optional[str]
    color: Optional[str]
    agent_count: int
    subfolder_count: int
    children: list["LibraryFolderTree"]

    @classmethod
    def from_internal(cls, f: _LibraryFolderTree) -> Self:
        return cls(
            id=f.id,
            name=f.name,
            icon=f.icon,
            color=f.color,
            agent_count=f.agent_count,
            subfolder_count=f.subfolder_count,
            children=[LibraryFolderTree.from_internal(c) for c in f.children],
        )


class LibraryFolderCreateRequest(BaseModel):
    """Request to create a folder."""

    name: str = Field(min_length=1, max_length=MAX_NAME_LENGTH)
    icon: Optional[str] = Field(default=None, max_length=MAX_NAME_LENGTH)
    color: Optional[str] = Field(
        default=None,
        max_length=7,
        pattern=r"^#[0-9A-Fa-f]{6}$",
        description="Hex color (#RRGGBB)",
    )
    parent_id: Optional[str] = Field(default=None, max_length=MAX_ID_LENGTH)


class LibraryFolderUpdateRequest(BaseModel):
    """Request to update a folder."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=MAX_NAME_LENGTH)
    icon: Optional[str] = Field(default=None, max_length=MAX_NAME_LENGTH)
    color: Optional[str] = Field(
        default=None,
        max_length=7,
        pattern=r"^#[0-9A-Fa-f]{6}$",
        description="Hex color (#RRGGBB)",
    )


class LibraryFolderMoveRequest(BaseModel):
    """Request to move a folder."""

    target_parent_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=MAX_ID_LENGTH,
        description="Target parent folder ID (null = root)",
    )


# ============================================================================
# Preset Models
# ============================================================================


class AgentPreset(TenantedResource):
    """A saved preset configuration for running an agent."""

    id: str
    graph_id: str
    graph_version: int
    name: str
    description: str
    is_active: bool
    inputs: dict[str, Any] = Field(description="The agent's saved input values")
    trigger_config: Optional[dict[str, Any]] = Field(
        default=None,
        description="A webhook trigger's settings, less those in `hidden_inputs`",
    )
    hidden_inputs: list[str] = Field(
        default_factory=list,
        description="A trigger's secret settings that are set but returned only when "
        "it is created. An update that leaves them out of `trigger_config` keeps them",
    )
    webhook_id: Optional[str] = Field(
        default=None,
        description="Webhook ID if this preset is triggered by a webhook",
    )
    webhook_url: Optional[str] = Field(
        default=None,
        description="Where the webhook's events are delivered. For a trigger you "
        "set up by hand in the other service, paste this URL there",
    )
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_internal(cls, p: _LibraryAgentPreset, hide: Collection[str] = ()) -> Self:
        """`hide` names the secret settings a trigger's `trigger_config` leaves out."""
        from backend.api.features.library.model import split_stored_trigger_inputs

        inputs, config = split_stored_trigger_inputs(p.inputs, bool(p.webhook_id))
        hidden = sorted(name for name in hide if config and name in config)
        return cls(
            id=p.id,
            graph_id=p.graph_id,
            graph_version=p.graph_version,
            name=p.name,
            description=p.description,
            is_active=p.is_active,
            inputs=inputs,
            trigger_config=(
                None
                if config is None
                else {k: v for k, v in config.items() if k not in hidden}
            ),
            hidden_inputs=hidden,
            webhook_id=p.webhook_id,
            webhook_url=p.webhook.url if p.webhook else None,
            created_at=p.created_at,
            updated_at=p.updated_at,
            organization_id=p.organization_id,
            team_id=p.team_id,
        )


class AgentPresetCreateRequest(BaseModel):
    """Request to create a preset."""

    graph_id: str = Field(max_length=MAX_ID_LENGTH, description="Graph ID")
    graph_version: GraphVersion = Field(description="Graph version")
    name: str = Field(max_length=MAX_NAME_LENGTH, description="Preset name")
    description: str = Field(
        default="", max_length=MAX_DESCRIPTION_LENGTH, description="Preset description"
    )
    inputs: dict[str, Any] = Field(default_factory=dict, description="Input values")
    credentials_inputs: dict[str, CredentialsMetaInput] = Field(
        default_factory=dict,
        description="Credentials, keyed by the `field_name` of each of the agent's "
        "credential requirements",
    )
    is_active: bool = Field(default=True, description="Whether the preset is active")


class AgentPresetUpdateRequest(BaseModel):
    """Request to update a preset."""

    name: Optional[str] = Field(default=None, max_length=MAX_NAME_LENGTH)
    description: Optional[str] = Field(default=None, max_length=MAX_DESCRIPTION_LENGTH)
    inputs: Optional[dict[str, Any]] = Field(
        default=None, description="Replaces the agent's saved input values"
    )
    trigger_config: Optional[dict[str, Any]] = Field(
        default=None,
        description="Replaces a webhook trigger's settings, re-registering its "
        "webhook. Settings in `hidden_inputs` it leaves out keep their value",
    )
    credentials_inputs: Optional[dict[str, CredentialsMetaInput]] = Field(
        default=None, description="Replaces the saved credentials"
    )
    is_active: Optional[bool] = None


class AgentTriggerSetupRequest(BaseModel):
    """Request to set up a webhook-triggered preset."""

    name: str = Field(max_length=MAX_NAME_LENGTH, description="Preset name")
    description: str = Field(
        default="", max_length=MAX_DESCRIPTION_LENGTH, description="Preset description"
    )
    graph_id: str = Field(max_length=MAX_ID_LENGTH, description="Graph ID")
    graph_version: GraphVersion = Field(description="Graph version")
    trigger_config: dict[str, Any] = Field(description="Trigger block configuration")
    inputs: dict[str, Any] = Field(
        default_factory=dict,
        description="Values for the agent's own inputs, beside its trigger",
    )
    credentials_inputs: dict[str, CredentialsMetaInput] = Field(
        default_factory=dict,
        description="Credentials, keyed by the `field_name` of each of the agent's "
        "credential requirements",
    )


class AgentPresetRunRequest(BaseModel):
    """Request to run an agent preset with optional overrides."""

    inputs: dict[str, Any] = Field(default_factory=dict, description="Input overrides")
    credentials_inputs: dict[str, CredentialsMetaInput] = Field(
        default_factory=dict, description="Credential overrides"
    )


# ============================================================================
# Run Models
# ============================================================================


RunStatus: TypeAlias = Literal[
    "INCOMPLETE", "QUEUED", "RUNNING", "COMPLETED", "TERMINATED", "FAILED", "REVIEW"
]


class CredentialInputInfo(BaseModel):
    """Metadata about a credential input used in a run (no secrets)."""

    id: str
    title: Optional[str] = None
    provider: str
    type: str


class AgentGraphRun(TenantedResource):
    id: str
    graph_id: str
    graph_version: int
    status: RunStatus
    started_at: datetime | None
    ended_at: datetime | None
    inputs: Optional[dict[str, Any]]
    credentials_inputs: Optional[dict[str, CredentialInputInfo]] = Field(
        default=None,
        description="Credential inputs used in this run (metadata only, no secrets)",
    )
    preset_id: Optional[str] = Field(
        default=None, description="Preset ID used for this run"
    )
    is_shared: bool = Field(default=False, description="Whether this run is shared")
    share_token: Optional[str] = Field(
        default=None, description="Share token for public access"
    )
    cost_cents: int = Field(description="Cost in cents")
    duration_seconds: float = Field(description="Wall-clock duration")
    node_exec_count: int = Field(description="Number of nodes executed")
    correctness_score: float | None = Field(
        description=(
            "AI-generated score (0.0-1.0) indicating how well "
            "the execution achieved its intended purpose"
        ),
    )

    @classmethod
    def from_internal(cls, exec: GraphExecutionMeta) -> Self:
        return cls(
            id=exec.id,
            graph_id=exec.graph_id,
            graph_version=exec.graph_version,
            status=exec.status.value,
            started_at=exec.started_at,
            ended_at=exec.ended_at,
            inputs=exec.inputs,
            credentials_inputs=cls._map_credential_inputs(exec),
            preset_id=exec.preset_id,
            is_shared=exec.is_shared,
            share_token=exec.share_token,
            cost_cents=exec.stats.cost if exec.stats else 0,
            duration_seconds=exec.stats.duration if exec.stats else 0,
            node_exec_count=exec.stats.node_exec_count if exec.stats else 0,
            correctness_score=exec.stats.correctness_score if exec.stats else None,
            organization_id=exec.organization_id,
            team_id=exec.team_id,
        )

    @classmethod
    def _map_credential_inputs(
        cls, exec: GraphExecutionMeta
    ) -> dict[str, CredentialInputInfo] | None:
        if not exec.credential_inputs:
            return None
        return {
            k: CredentialInputInfo(
                id=v.id, title=v.title, provider=v.provider, type=v.type
            )
            for k, v in exec.credential_inputs.items()
        }


class AgentGraphRunDetails(AgentGraphRun):
    """Detailed information about a run including outputs and node executions."""

    outputs: Optional[dict[str, list[Any]]]
    node_executions: Optional[list[AgentNodeExecution]] = Field(
        description="Individual node execution results; "
        "may be omitted in case of permission restrictions"
    )

    @classmethod
    def from_internal(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, exec: GraphExecutionWithNodes
    ) -> Self:
        return cls(
            id=exec.id,
            graph_id=exec.graph_id,
            graph_version=exec.graph_version,
            status=exec.status.value,
            started_at=exec.started_at,
            ended_at=exec.ended_at,
            inputs=exec.inputs,
            credentials_inputs=cls._map_credential_inputs(exec),
            preset_id=exec.preset_id,
            is_shared=exec.is_shared,
            share_token=exec.share_token,
            outputs=exec.outputs,
            cost_cents=exec.stats.cost if exec.stats else 0,
            duration_seconds=exec.stats.duration if exec.stats else 0,
            node_exec_count=exec.stats.node_exec_count if exec.stats else 0,
            correctness_score=exec.stats.correctness_score if exec.stats else None,
            organization_id=exec.organization_id,
            team_id=exec.team_id,
            node_executions=[
                AgentNodeExecution(
                    node_id=node.node_id,
                    status=node.status.value,
                    inputs=node.input_data,
                    outputs=node.output_data,
                    started_at=node.start_time,
                    ended_at=node.end_time,
                )
                for node in exec.node_executions
            ],
        )


class AgentNodeExecution(BaseModel):
    """Result of a single node execution within an agent run."""

    node_id: str
    status: RunStatus
    inputs: dict[str, Any] = Field(description="Input values keyed by pin name")
    outputs: dict[str, list[Any]] = Field(
        description="Output values keyed by pin name, each with a list of results",
    )
    started_at: datetime | None
    ended_at: datetime | None


class AgentRunShareResponse(BaseModel):
    """Response after enabling sharing for an agent run."""

    share_url: str = Field(description="Public URL for the shared run")
    share_token: str = Field(description="Unique share token")


# ============================================================================
# Run Review Models (Human-in-the-loop)
# ============================================================================


AgentRunReviewStatus: TypeAlias = Literal["WAITING", "APPROVED", "REJECTED"]


class AgentRunReview(BaseModel):
    """A human-in-the-loop review for an agent run."""

    node_exec_id: str  # primary key for reviews
    run_id: str = Field(description="Graph Execution ID")
    graph_id: str
    graph_version: int
    payload: JsonValue = Field(description="Data to be reviewed")
    instructions: Optional[str] = Field(description="Instructions for the reviewer")
    editable: bool = Field(description="Whether the reviewer can edit the data")
    status: AgentRunReviewStatus
    requested_at: datetime
    reviewed_at: datetime | None
    processed: bool = Field(
        description="Whether the review has been consumed by the execution engine"
    )
    reviewer_comment: str | None

    @classmethod
    def from_internal(cls, review: PendingHumanReviewModel) -> Self:
        # Chat reviews are not run reviews; callers list with graph_runs_only.
        assert review.graph_exec_id and review.graph_id
        assert review.graph_version is not None
        return cls(
            node_exec_id=review.node_exec_id,
            run_id=review.graph_exec_id,
            graph_id=review.graph_id,
            graph_version=review.graph_version,
            payload=review.payload,
            instructions=review.instructions,
            editable=review.editable,
            status=review.status.value,
            requested_at=review.created_at,
            reviewed_at=review.reviewed_at,
            processed=review.processed,
            reviewer_comment=review.review_message,
        )


class AgentRunReviewDecision(BaseModel):
    """Decision for a single review item."""

    node_exec_id: str = Field(description="Node execution ID (review ID)")
    approved: bool = Field(description="Whether to approve the data")
    edited_payload: Optional[JsonValue] = Field(
        default=None, description="Modified payload data (if editing)"
    )
    message: Optional[str] = Field(
        default=None, description="Optional message from reviewer", max_length=2000
    )
    auto_approve_future: bool = Field(
        default=False,
        description=(
            "Approve future reviews from this block automatically. Applies only "
            "when this review is approved, and ignores `edited_payload`."
        ),
    )


class AgentRunReviewsSubmitRequest(BaseModel):
    """Request to submit review responses for all pending reviews of an execution."""

    reviews: list[AgentRunReviewDecision] = Field(
        description="All review decisions for the execution"
    )


class AgentRunReviewsSubmitResponse(BaseModel):
    """Response after submitting reviews."""

    run_id: str
    approved_count: int = Field(description="Number of reviews approved")
    rejected_count: int = Field(description="Number of reviews rejected")


# ============================================================================
# Credit Models
# ============================================================================


class CreditBalance(BaseModel):
    """User's credit balance."""

    balance_cents: int = Field(description="Current credit balance, in cents")


TransactionType: TypeAlias = Literal[
    "TOP_UP", "USAGE", "GRANT", "REFUND", "CARD_CHECK", "SUBSCRIPTION"
]


class CreditTransactionOrigin(BaseModel):
    """Origin context for a credit transaction."""

    graph_id: Optional[str] = Field(
        description="ID of the graph that caused this transaction, if applicable"
    )
    run_id: Optional[str] = Field(
        description="ID of the agent run that caused this transaction, if applicable"
    )


class CreditTransaction(BaseModel):
    """A credit transaction."""

    transaction_key: str
    amount_cents: int = Field(
        description="Transaction amount in cents (positive or negative)"
    )
    type: TransactionType
    transaction_time: datetime
    description: Optional[str]
    origin: Optional[CreditTransactionOrigin] = Field(
        description="Origin context linking this transaction to a graph (execution)",
    )

    @classmethod
    def from_internal(cls, t: UserCreditTransaction) -> Self:
        origin = None
        if t.usage_graph_id or t.usage_execution_id:
            origin = CreditTransactionOrigin(
                graph_id=t.usage_graph_id,
                run_id=t.usage_execution_id,
            )
        return cls(
            transaction_key=t.transaction_key,
            amount_cents=t.amount,
            type=t.transaction_type.value,
            transaction_time=t.transaction_time,
            description=t.description,
            origin=origin,
        )


# ============================================================================
# Subscription Models
# ============================================================================

SubscriptionTierValue: TypeAlias = Literal[
    "NO_TIER", "TRIAL", "BASIC", "PRO", "MAX", "BUSINESS", "ENTERPRISE"
]


class SubscriptionStatus(BaseModel):
    """Current subscription status and tier pricing."""

    tier: SubscriptionTierValue
    monthly_cost_cents: int = Field(description="Current plan cost in cents")
    tier_costs_cents: dict[str, int] = Field(
        description="Available tier → monthly cost in cents"
    )
    tier_costs_yearly_cents: dict[str, int] = Field(
        default_factory=dict,
        description="Available tier → yearly cost in cents",
    )
    billing_cycle: Literal["monthly", "yearly"] = "monthly"
    tier_multipliers: dict[str, float] = Field(
        default_factory=dict,
        description="Tier → rate-limit multiplier",
    )
    proration_credit_cents: int = Field(
        description="Unused portion of current plan available as upgrade credit"
    )
    has_active_stripe_subscription: bool = False
    current_period_end: Optional[datetime] = Field(
        default=None, description="End of the current billing period"
    )
    pending_tier: Optional[SubscriptionTierValue] = None
    pending_tier_effective_at: Optional[datetime] = None
    pending_billing_cycle: Optional[Literal["monthly", "yearly"]] = None


# ============================================================================
# Invoice Models
# ============================================================================


class InvoiceItem(BaseModel):
    """A Stripe invoice."""

    id: str
    number: Optional[str] = None
    created_at: datetime
    total_cents: int = Field(description="Invoice total in cents")
    amount_paid_cents: int = Field(description="Amount settled so far in cents")
    currency: str = "usd"
    status: str
    description: Optional[str] = None
    hosted_invoice_url: Optional[str] = Field(
        default=None, description="Stripe-hosted invoice view URL"
    )
    invoice_pdf_url: Optional[str] = Field(
        default=None, description="Direct PDF download URL"
    )

    @classmethod
    def from_internal(cls, inv: _InvoiceListItem) -> Self:
        return cls(
            id=inv.id,
            number=inv.number,
            created_at=inv.created_at,
            total_cents=inv.total_cents,
            amount_paid_cents=inv.amount_paid_cents,
            currency=inv.currency,
            status=inv.status,
            description=inv.description,
            hosted_invoice_url=inv.hosted_invoice_url,
            invoice_pdf_url=inv.invoice_pdf_url,
        )


# ============================================================================
# Automation Credit Cost Summary Models
# ============================================================================


class AgentAutomationCost(BaseModel):
    """Per-agent automation credit cost aggregation."""

    graph_id: str
    cost_cents: int
    run_count: int


class TopAutomationCostRun(BaseModel):
    """A high-cost run by automation credit spend."""

    run_id: str
    graph_id: str
    cost_cents: int
    started_at: datetime
    status: str
    duration_seconds: float
    node_error_count: int


class DailyAutomationCost(BaseModel):
    """Daily automation credit cost aggregation."""

    date: date_
    cost_cents: int
    run_count: int


class AutomationCostSummary(BaseModel):
    """Aggregated automation credit cost breakdown."""

    total_cents: int
    run_count: int
    billable_run_count: int
    failed_cost_cents: int
    by_agent: list[AgentAutomationCost]
    top_runs: list[TopAutomationCostRun]
    daily: list[DailyAutomationCost]

    @classmethod
    def from_internal(cls, s: UserExecutionCostSummary) -> Self:
        return cls(
            total_cents=s.total_cents,
            run_count=s.run_count,
            billable_run_count=s.billable_run_count,
            failed_cost_cents=s.failed_cost_cents,
            by_agent=[
                AgentAutomationCost(
                    graph_id=a.graph_id,
                    cost_cents=a.cost_cents,
                    run_count=a.run_count,
                )
                for a in s.by_agent
            ],
            top_runs=[
                TopAutomationCostRun(
                    run_id=r.execution_id,
                    graph_id=r.graph_id,
                    cost_cents=r.cost_cents,
                    started_at=r.started_at,
                    status=r.status.value,
                    duration_seconds=r.duration_seconds,
                    node_error_count=r.node_error_count,
                )
                for r in s.top_runs
            ],
            daily=[
                DailyAutomationCost(
                    date=d.date,
                    cost_cents=d.cost_cents,
                    run_count=d.run_count,
                )
                for d in s.daily
            ],
        )


# ============================================================================
# Integration Models
# ============================================================================


CredentialType: TypeAlias = Literal["api_key", "oauth2", "user_password", "host_scoped"]


class CredentialInfo(BaseModel):
    """A user's credential for an integration."""

    id: str
    type: CredentialType
    provider: str = Field(description="Integration provider name")
    title: Optional[str] = Field(description="User-assigned title for this credential")
    username: Optional[str] = Field(
        default=None,
        description="Third-party service username (OAuth2 credentials only)",
    )
    scopes: list[str] = Field(
        description="Permission scopes granted to this credential"
    )
    expires_at: Optional[datetime]
    is_managed: bool = Field(
        description="Provided by the platform; cannot be updated or deleted"
    )

    @classmethod
    def from_internal(cls, cred: Credentials) -> Self:
        scopes: list[str] = []
        expires_at: int | None = None
        username: str | None = None
        if cred.type == "oauth2":
            scopes = cred.scopes
            expires_at = cred.refresh_token_expires_at
            username = cred.username
        elif cred.type == "api_key":
            expires_at = cred.expires_at

        return cls(
            id=cred.id,
            type=cred.type,
            provider=cred.provider,
            title=cred.title,
            username=username,
            scopes=scopes,
            is_managed=cred.is_managed,
            expires_at=(
                datetime.fromtimestamp(expires_at, tz=timezone.utc)
                if expires_at
                else None
            ),
        )


class _CredentialCreateBase(BaseModel):
    provider: str = Field(
        max_length=MAX_NAME_LENGTH,
        description="Provider name (e.g., 'github', 'openai')",
    )
    title: Optional[str] = Field(
        default=None,
        max_length=MAX_NAME_LENGTH,
        description="User-friendly name for this credential",
    )

    @field_validator("provider")
    @classmethod
    def validate_provider(cls, provider: str) -> str:
        return ProviderName(provider).value


class APIKeyCredentialCreateRequest(_CredentialCreateBase):
    """Request to create an API key credential."""

    type: Literal["api_key"]
    api_key: str = Field(max_length=MAX_SECRET_LENGTH)
    expires_at: AwareDatetime | None = Field(
        default=None,
        description=(
            "When the API key expires, as an ISO 8601 timestamp with a time zone. "
            "Must be in the future."
        ),
    )


class UserPasswordCredentialCreateRequest(_CredentialCreateBase):
    """Request to create a username/password credential."""

    type: Literal["user_password"]
    username: str = Field(max_length=MAX_NAME_LENGTH)
    password: str = Field(max_length=MAX_SECRET_LENGTH)
    scope: str | None = Field(
        default=None,
        max_length=MAX_URL_LENGTH,
        description="What this login may be used for, as a URI: "
        "smtp://host[:port] for smtp, postgresql:// mysql:// or mssql:// "
        "host[:port] for database; required for those providers",
    )

    @model_validator(mode="after")
    def validate_scope(self) -> Self:
        if error := scope_error(self.provider, self.scope):
            raise ValueError(error)
        return self


class HostScopedCredentialCreateRequest(_CredentialCreateBase):
    """Request to create a host-scoped credential with custom headers."""

    type: Literal["host_scoped"]
    host: str = Field(
        max_length=MAX_URL_LENGTH,
        description=(
            "Host pattern to match against request URLs. "
            "Supports exact hosts (api.example.com), wildcard subdomains "
            "(*.example.com), and optional port (api.example.com:8080)"
        ),
    )
    headers: dict[NameText, SecretText] = Field(
        max_length=MAX_LIST_ENTRIES,
        description="Key-value header map to add to matching requests",
    )

    @field_validator("host")
    @classmethod
    def validate_host(cls, v: str) -> str:
        """
        Validates that `host` is a pattern compatible with
        `HostScopedCredentials.matches_url()`, which supports exact hosts,
        `*.wildcard` subdomains, and optional ports.
        """
        import ipaddress
        import re

        from urllib3.util import parse_url

        v = v.strip()
        if not v:
            raise ValueError("host must not be empty")

        try:
            parsed = parse_url(v)
        except Exception:
            # parse_url can't handle bare IPv6 like "::1";
            # check if it's a valid IP before rejecting
            try:
                ipaddress.ip_address(v.strip("[]"))
                return v
            except ValueError:
                pass
            raise ValueError(f"Invalid host pattern: {v}")

        # If a full URL was given, extract just the host part
        if parsed.scheme:
            raise ValueError(
                f"host must be a host pattern, not a URL: "
                f"omit the scheme ({parsed.scheme}://)"
            )
        if parsed.path and parsed.path != "/":
            raise ValueError("host must be a host pattern without a path component")

        # Validate the hostname portion (with optional *. prefix)
        hostname = parsed.hostname or v.split(":")[0]

        # Allow IPv4 and IPv6 addresses (matches_url handles them via exact match)
        bare = hostname.strip("[]")  # strip brackets from [::1]-style IPv6
        try:
            ipaddress.ip_address(bare)
            return v  # valid IP, skip domain validation
        except ValueError:
            pass

        if hostname.startswith("*."):
            domain = hostname[2:]
        else:
            domain = hostname

        # Domain validation: labels separated by dots, no empty labels
        if not re.match(
            r"^[a-zA-Z0-9]([a-zA-Z0-9-]*[a-zA-Z0-9])?(\.[a-zA-Z0-9]([a-zA-Z0-9-]*[a-zA-Z0-9])?)*$",
            domain,
        ):
            raise ValueError(
                f"Invalid hostname: {hostname}. "
                "Expected a domain like api.example.com, *.example.com, "
                "or an IP address"
            )

        return v


CredentialCreateRequest = (
    APIKeyCredentialCreateRequest
    | UserPasswordCredentialCreateRequest
    | HostScopedCredentialCreateRequest
)


class CredentialRequirement(BaseModel):
    """A credential requirement for an agent (graph)."""

    field_name: str = Field(
        description="Key to supply this credential under in `credentials_inputs`"
    )
    provider: str = Field(description="Required provider name")
    supported_types: list[CredentialType] = Field(
        description="Credential types this requirement accepts"
    )
    required_scopes: list[str] = Field(
        description="Scopes an OAuth credential must carry to satisfy this"
    )
    matching_credentials: list[CredentialInfo] = Field(
        description="User's credentials that match this requirement",
    )


# ============================================================================
# File Workspace Models
# ============================================================================


class WorkspaceFileInfo(BaseModel):
    """Metadata for a file in the user's workspace."""

    id: str
    name: str
    path: str
    mime_type: str
    size_bytes: int = Field(description="File size in bytes")
    created_at: datetime
    updated_at: datetime


class UploadWorkspaceFileResponse(WorkspaceFileInfo):
    """Response after uploading a file to the user's workspace."""

    file_uri: str = Field(
        description="URI to reference the uploaded file in agent file inputs"
    )


# ============================================================================
# Marketplace Models
# ============================================================================


class MarketplaceAgent(BaseModel):
    """An agent available in the marketplace."""

    slug: str
    name: str
    description: str
    sub_heading: str
    creator: str
    creator_avatar: str
    runs: int = Field(description="Number of times this agent has been run")
    rating: float = Field(description="Average rating")
    image_url: Optional[str]

    @classmethod
    def from_internal(cls, agent: StoreAgent) -> Self:
        return cls(
            slug=agent.slug,
            name=agent.agent_name,
            description=agent.description,
            sub_heading=agent.sub_heading,
            creator=agent.creator,
            creator_avatar=agent.creator_avatar,
            runs=agent.runs,
            rating=agent.rating,
            image_url=agent.agent_image or None,
        )


class MarketplaceAgentDetails(MarketplaceAgent):
    """Detailed information about a marketplace agent."""

    store_listing_version_id: str
    versions: list[int] = Field(
        description="Available store listing versions (sequential; != graph version)",
    )
    instructions: Optional[str]
    categories: list[str]
    image_urls: list[str]
    video_url: Optional[str]
    agent_output_demo_url: str
    recommended_schedule_cron: Optional[str]
    graph_id: str
    graph_versions: list[int]
    last_updated: datetime

    @classmethod
    def from_internal(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, agent: StoreAgentDetails
    ) -> Self:
        return cls(
            store_listing_version_id=agent.store_listing_version_id,
            slug=agent.slug,
            versions=[int(v) for v in agent.versions],
            name=agent.agent_name,
            description=agent.description,
            sub_heading=agent.sub_heading,
            instructions=agent.instructions,
            creator=agent.creator,
            creator_avatar=agent.creator_avatar,
            categories=agent.categories,
            runs=agent.runs,
            rating=agent.rating,
            image_url=agent.agent_image[0] if agent.agent_image else None,
            image_urls=agent.agent_image,
            video_url=agent.agent_video or None,
            agent_output_demo_url=agent.agent_output_demo,
            recommended_schedule_cron=agent.recommended_schedule_cron or None,
            graph_id=agent.graph_id,
            graph_versions=[int(v) for v in agent.graph_versions],
            last_updated=agent.last_updated,
        )


class MarketplaceUserProfile(BaseModel):
    """User's marketplace profile."""

    name: str
    username: str
    description: str
    links: list[str]
    avatar_url: Optional[str]
    is_featured: bool

    @classmethod
    def from_internal(cls, profile: _ProfileDetails) -> Self:
        return cls(
            name=profile.name,
            username=profile.username,
            description=profile.description,
            links=profile.links,
            avatar_url=profile.avatar_url,
            is_featured=profile.is_featured,
        )


class MarketplaceUserProfileUpdateRequest(BaseModel):
    """Request to partially update marketplace profile."""

    name: Optional[str] = Field(
        default=None, max_length=MAX_NAME_LENGTH, description="Display name"
    )
    username: Optional[str] = Field(
        default=None, max_length=MAX_NAME_LENGTH, description="Unique username"
    )
    description: Optional[str] = Field(
        default=None, max_length=MAX_DESCRIPTION_LENGTH, description="Bio/description"
    )
    links: Optional[list[URLText]] = Field(
        default=None, max_length=MAX_LIST_ENTRIES, description="Profile links"
    )
    avatar_url: Optional[str] = Field(
        default=None, max_length=MAX_URL_LENGTH, description="Avatar image URL"
    )


class MarketplaceCreatorDetails(MarketplaceUserProfile):
    """Profile + stats for a creator on the marketplace."""

    num_agents: int
    agent_runs: int
    agent_rating: float
    top_categories: list[str]

    @classmethod
    def from_internal(  # pyright: ignore[reportIncompatibleMethodOverride]
        cls, creator: CreatorDetails
    ) -> Self:
        return cls(
            name=creator.name,
            username=creator.username,
            avatar_url=creator.avatar_url,
            description=creator.description,
            links=creator.links,
            is_featured=creator.is_featured,
            num_agents=creator.num_agents,
            agent_runs=creator.agent_runs,
            agent_rating=creator.agent_rating,
            top_categories=creator.top_categories,
        )


SubmissionStatus: TypeAlias = Literal["DRAFT", "PENDING", "APPROVED", "REJECTED"]


class MarketplaceAgentSubmission(BaseModel):
    """A marketplace submission."""

    listing_id: str
    listing_version_id: str
    listing_version: int
    graph_id: str
    graph_version: int
    slug: str
    name: str
    sub_heading: str
    description: str
    instructions: Optional[str]
    categories: list[str]
    image_urls: list[str]
    video_url: Optional[str]
    agent_output_demo_url: Optional[str]
    changes_summary: Optional[str] = Field(
        description="Summary of changes in this version"
    )

    submitted_at: Optional[datetime]
    submission_status: SubmissionStatus
    submission_reviewed_at: datetime | None
    submission_review_comments: Optional[str] = Field(
        description="Comments by the admin who reviewed the submission"
    )

    # Aggregated stats
    run_count: int
    user_review_count: int
    user_review_avg_rating: float

    @classmethod
    def from_internal(cls, sub: StoreSubmission) -> Self:
        return cls(
            listing_id=sub.listing_id,
            listing_version_id=sub.listing_version_id,
            listing_version=sub.listing_version,
            graph_id=sub.graph_id,
            graph_version=sub.graph_version,
            slug=sub.slug,
            name=sub.name,
            sub_heading=sub.sub_heading,
            description=sub.description,
            instructions=sub.instructions,
            categories=sub.categories,
            image_urls=sub.image_urls,
            video_url=sub.video_url,
            agent_output_demo_url=sub.agent_output_demo_url,
            changes_summary=sub.changes_summary,
            submitted_at=sub.submitted_at,
            submission_status=sub.status.value,
            submission_reviewed_at=sub.reviewed_at,
            submission_review_comments=sub.review_comments,
            run_count=sub.run_count,
            user_review_count=sub.review_count,
            user_review_avg_rating=sub.review_avg_rating,
        )


class MarketplaceAgentSubmissionCreateRequest(BaseModel):
    """Request to create a marketplace submission."""

    graph_id: str = Field(
        max_length=MAX_ID_LENGTH, description="ID of the graph to submit"
    )
    graph_version: GraphVersion = Field(description="Version of the graph to submit")
    name: str = Field(
        max_length=MAX_NAME_LENGTH, description="Display name for the agent"
    )
    slug: str = Field(max_length=MAX_NAME_LENGTH, description="URL-friendly identifier")
    description: str = Field(
        max_length=MAX_DESCRIPTION_LENGTH, description="Full description"
    )
    sub_heading: str = Field(max_length=MAX_NAME_LENGTH, description="Short tagline")
    image_urls: list[URLText] = Field(default_factory=list, max_length=MAX_LIST_ENTRIES)
    video_url: Optional[str] = Field(default=None, max_length=MAX_URL_LENGTH)
    agent_output_demo_url: Optional[str] = Field(
        default=None, max_length=MAX_URL_LENGTH
    )
    categories: list[NameText] = Field(
        default_factory=list, max_length=MAX_LIST_ENTRIES
    )
    instructions: Optional[str] = Field(
        default=None,
        max_length=MAX_INSTRUCTIONS_LENGTH,
        description="Usage instructions",
    )
    changes_summary: Optional[str] = Field(
        default="Initial Submission",
        max_length=MAX_SUMMARY_LENGTH,
        description="Summary of changes",
    )
    recommended_schedule_cron: Optional[str] = Field(
        default=None,
        max_length=MAX_CRON_LENGTH,
        description="Recommended cron schedule",
    )


class MarketplaceAgentSubmissionEditRequest(BaseModel):
    """The full replacement listing for a submission.

    Every field is written, so this is the whole listing, not a patch: the
    defaulted fields blanked a listing's description, images and categories for
    any caller that sent only the field it meant to change.
    """

    name: str = Field(max_length=MAX_NAME_LENGTH, description="Agent display name")
    sub_heading: str = Field(max_length=MAX_NAME_LENGTH, description="Short tagline")
    description: str = Field(
        max_length=MAX_DESCRIPTION_LENGTH, description="Full description"
    )
    image_urls: list[URLText] = Field(
        max_length=MAX_LIST_ENTRIES, description="Image URLs"
    )
    video_url: Optional[str] = Field(
        default=None, max_length=MAX_URL_LENGTH, description="Demo video URL"
    )
    agent_output_demo_url: Optional[str] = Field(
        default=None,
        max_length=MAX_URL_LENGTH,
        description="Agent output demo URL",
    )
    categories: list[NameText] = Field(
        max_length=MAX_LIST_ENTRIES, description="Categories"
    )
    changes_summary: Optional[str] = Field(
        default="Update submission",
        max_length=MAX_SUMMARY_LENGTH,
        description="Summary of changes",
    )
    recommended_schedule_cron: Optional[str] = Field(
        default=None,
        max_length=MAX_CRON_LENGTH,
        description="Recommended cron schedule",
    )
    instructions: Optional[str] = Field(
        default=None,
        max_length=MAX_INSTRUCTIONS_LENGTH,
        description="Usage instructions",
    )


class MarketplaceMediaUploadResponse(BaseModel):
    """Response after uploading media."""

    url: str = Field(description="Public URL of the uploaded media")


class SearchContentType(str, Enum):
    """What a v2 caller may search over.

    Chat sessions are searchable internally but have no v2 surface and no scope
    that could grant them, so they are not a value this API accepts.
    """

    STORE_AGENT = "STORE_AGENT"
    BLOCK = "BLOCK"
    INTEGRATION = "INTEGRATION"
    DOCUMENTATION = "DOCUMENTATION"
    LIBRARY_AGENT = "LIBRARY_AGENT"
    WORKSPACE_FILE = "WORKSPACE_FILE"


class MarketplaceSearchResult(BaseModel):
    """A single search result from marketplace search."""

    content_type: SearchContentType
    content_id: str
    searchable_text: str
    metadata: Optional[dict]
    updated_at: Optional[datetime]
    combined_score: Optional[float]
