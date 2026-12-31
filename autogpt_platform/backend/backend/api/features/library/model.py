import datetime
import logging
from collections.abc import Container
from enum import Enum
from typing import TYPE_CHECKING, Any, Optional

import prisma.enums
import prisma.models
import pydantic

from backend.data import ownership
from backend.data.graph import (
    NODE_INPUT_MASK_PREFIX,
    GraphModel,
    GraphSettings,
    GraphTriggerInfo,
    graph_model_reusing_sub_graph_models,
)
from backend.data.includes import MAX_NODE_INPUT_OUTPUT_FETCH
from backend.data.model import (
    CredentialsMetaInput,
    GraphInput,
    is_credentials_field_name,
)
from backend.util.json import loads as json_loads
from backend.util.models import GraphVersion, Pagination
from backend.util.text_limits import (
    MAX_DESCRIPTION_LENGTH,
    MAX_ID_LENGTH,
    MAX_NAME_LENGTH,
    IDText,
)

if TYPE_CHECKING:
    from backend.data.integrations import WebhookWithoutSecrets

logger = logging.getLogger(__name__)


def node_input_mask_key(node_id: str) -> str:
    """Per-node key under which a triggered preset stores that node's input mask
    (the trigger config), nested alongside the regular graph inputs.

    Shared by preset setup/update (``triggers.py``), webhook execution
    (``_execute_webhook_preset_trigger``), and version migration
    (``migrate_webhook_presets_to_new_version``) so all sites agree on the
    format; the data migration mirrors it in SQL. Lives here (not in
    ``triggers.py``) so ``db.py`` can use it without an import cycle.

    Keyed on the node id's first UUID segment, which is collision-free only
    because a graph has at most one trigger node.
    """
    return f"{NODE_INPUT_MASK_PREFIX}{node_id.split('-')[0]}"


def split_trigger_inputs(
    inputs: GraphInput, trigger_node_id: str
) -> tuple[GraphInput, Any]:
    """Split a triggered preset's inputs into ``(graph_inputs, trigger_config)``.

    A legacy flat preset the boot backfill has not converted yet has no mask
    key: all of its inputs are trigger config, as they were before the mask.
    """
    graph_inputs = dict(inputs)
    mask_key = node_input_mask_key(trigger_node_id)
    if mask_key not in graph_inputs:
        return {}, graph_inputs
    return graph_inputs, graph_inputs.pop(mask_key)


def split_stored_trigger_inputs(
    inputs: GraphInput, attached: bool
) -> tuple[GraphInput, GraphInput | None]:
    """``(graph_inputs, trigger_config)`` for a reader without the preset's graph;
    ``None`` for a preset with no trigger. A preset ``attached`` to a webhook
    with no mask key is a legacy flat one: all of its inputs are trigger config.
    """
    graph_inputs = dict(inputs)
    if key := stored_trigger_mask_key(inputs):
        return graph_inputs, graph_inputs.pop(key)
    if attached:
        return {}, graph_inputs
    return graph_inputs, None


def stored_trigger_mask_key(inputs: GraphInput) -> str | None:
    """The key a triggered preset's trigger config is stored under, if any."""
    return next(
        (key for key, value in inputs.items() if is_trigger_config_entry(key, value)),
        None,
    )


def preset_trigger_configs(inputs: GraphInput) -> list[GraphInput]:
    """Every candidate trigger config of a triggered preset, for a reader without
    its graph: each object under a mask-prefixed key, since a graph input may use
    the prefix too. A legacy flat preset is all trigger config.
    """
    if not any(k.startswith(NODE_INPUT_MASK_PREFIX) for k in inputs):
        return [inputs]
    return [v for k, v in inputs.items() if is_trigger_config_entry(k, v)]


def is_trigger_config_entry(key: str, value: object) -> bool:
    """Whether a stored input reads as a trigger config; trigger setup and
    reconfigure refuse a graph input that does, so a preset holds one."""
    return key.startswith(NODE_INPUT_MASK_PREFIX) and isinstance(value, dict)


class LibraryAgentStatus(str, Enum):
    COMPLETED = "COMPLETED"
    HEALTHY = "HEALTHY"
    WAITING = "WAITING"
    ERROR = "ERROR"


# === Folder Models ===


class LibraryFolder(pydantic.BaseModel):
    """Represents a folder for organizing library agents."""

    id: str
    user_id: str
    name: str
    icon: str | None = None
    color: str | None = None
    parent_id: str | None = None
    created_at: datetime.datetime
    updated_at: datetime.datetime
    agent_count: int = 0  # Direct agents in folder
    subfolder_count: int = 0  # Direct child folders
    organization_id: str | None = None
    team_id: str | None = None

    @staticmethod
    def from_db(
        folder: prisma.models.LibraryFolder,
        agent_count: int = 0,
        subfolder_count: int = 0,
    ) -> "LibraryFolder":
        """Factory method that constructs a LibraryFolder from a Prisma model."""
        return LibraryFolder(
            id=folder.id,
            user_id=folder.userId,
            name=folder.name,
            icon=folder.icon,
            color=folder.color,
            parent_id=folder.parentId,
            created_at=folder.createdAt,
            updated_at=folder.updatedAt,
            agent_count=agent_count,
            subfolder_count=subfolder_count,
            organization_id=folder.organizationId,
            team_id=folder.teamId,
        )


class LibraryFolderTree(LibraryFolder):
    """Folder with nested children for tree view."""

    children: list["LibraryFolderTree"] = []


class FolderCreateRequest(pydantic.BaseModel):
    """Request model for creating a folder."""

    name: str = pydantic.Field(..., min_length=1, max_length=MAX_NAME_LENGTH)
    icon: str | None = pydantic.Field(default=None, max_length=MAX_NAME_LENGTH)
    color: str | None = pydantic.Field(
        None,
        max_length=7,
        pattern=r"^#[0-9A-Fa-f]{6}$",
        description="Hex color code (#RRGGBB)",
    )
    parent_id: str | None = pydantic.Field(default=None, max_length=MAX_ID_LENGTH)


class FolderUpdateRequest(pydantic.BaseModel):
    """Request model for updating a folder."""

    name: str | None = pydantic.Field(
        default=None, min_length=1, max_length=MAX_NAME_LENGTH
    )
    icon: str | None = pydantic.Field(default=None, max_length=MAX_NAME_LENGTH)
    color: str | None = pydantic.Field(
        None,
        max_length=7,
        pattern=r"^#[0-9A-Fa-f]{6}$",
        description="Hex color code (#RRGGBB)",
    )


class FolderMoveRequest(pydantic.BaseModel):
    """Request model for moving a folder to a new parent."""

    # None = move to root
    target_parent_id: str | None = pydantic.Field(
        default=None, max_length=MAX_ID_LENGTH
    )


class BulkMoveAgentsRequest(pydantic.BaseModel):
    """Request model for moving multiple agents to a folder."""

    agent_ids: list[IDText]
    # None = move to root
    folder_id: str | None = pydantic.Field(default=None, max_length=MAX_ID_LENGTH)


class FolderListResponse(pydantic.BaseModel):
    """Response schema for a list of folders."""

    folders: list[LibraryFolder]
    pagination: Pagination


class FolderTreeResponse(pydantic.BaseModel):
    """Response schema for folder tree structure."""

    tree: list[LibraryFolderTree]


class MarketplaceListingCreator(pydantic.BaseModel):
    """Creator information for a marketplace listing."""

    name: str
    id: str
    slug: str


class MarketplaceListing(pydantic.BaseModel):
    """Marketplace listing information for a library agent."""

    id: str
    name: str
    slug: str
    creator: MarketplaceListingCreator


def library_display_name(stored_name: str | None, graph_name: str | None) -> str:
    """Return a Library entry's display name.

    A stored name wins, even when it is intentionally empty. Only a missing
    snapshot falls back to the graph's name.
    """
    if stored_name is not None:
        return stored_name
    return graph_name or ""


class LibraryAgentRef(pydantic.BaseModel):
    """Just enough of a library agent to label and deep-link a run.

    Includes only the linked graph (for its name). No schedules or nodes,
    unlike :class:`LibraryAgent`. Used where a caller only needs to turn a set
    of graph ids into display names and links.
    """

    # None for a teammate's own, which only they may open: it names the workflow.
    id: str | None
    graph_id: str
    name: str
    organization_id: str | None = None
    team_id: str | None = None
    # The agent's own picture, so a surface listing runs can show the agent
    # instead of a generic glyph.
    image_url: str | None = None
    # A removed agent still names its past runs; it just cannot be linked.
    is_deleted: bool = False


class RecentExecution(pydantic.BaseModel):
    """Summary of a recent execution for quality assessment.

    Used by the LLM to understand the agent's recent performance with specific examples
    rather than just aggregate statistics.
    """

    status: str
    correctness_score: float | None = None
    activity_summary: str | None = None


class ScheduleInfo(pydantic.BaseModel):
    """Each graph's earliest next run, and whether the scheduler answered.

    ``available=False`` means the schedules are unknown, not absent.
    """

    next_runs: dict[str | tuple[str, int, str | None, str | None], str] = (
        pydantic.Field(default_factory=dict)
    )
    available: bool = True


def parse_settings(settings: dict | str | None) -> GraphSettings:
    """Parse settings from database, handling both dict and string formats."""
    if settings is None:
        return GraphSettings()
    try:
        if isinstance(settings, str):
            settings = json_loads(settings)
        return GraphSettings.model_validate(settings)
    except Exception:
        return GraphSettings()


class LibraryAgent(pydantic.BaseModel):
    """
    Represents an agent in the library, including metadata for display and
    user interaction within the system.
    """

    id: str
    graph_id: str
    graph_version: int

    image_url: str | None

    creator_name: str
    creator_image_url: str

    status: LibraryAgentStatus

    created_at: datetime.datetime
    updated_at: datetime.datetime
    last_run_at: datetime.datetime | None = None

    name: str
    description: str
    instructions: str | None = None

    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    credentials_input_schema: dict[str, Any] | None = pydantic.Field(
        description="Input schema for credentials required by the agent",
    )

    has_external_trigger: bool = pydantic.Field(
        description="Whether the agent has an external trigger (e.g. webhook) node"
    )
    has_human_in_the_loop: bool = pydantic.Field(
        description="Whether the agent has human-in-the-loop blocks"
    )
    trigger_setup_info: Optional[GraphTriggerInfo] = None

    new_output: bool
    execution_count: int = 0
    success_rate: float | None = None
    avg_correctness_score: float | None = None
    recent_executions: list[RecentExecution] = pydantic.Field(
        default_factory=list,
        description="List of recent executions with status, score, and summary",
    )
    can_access_graph: bool = pydantic.Field(
        description="Indicates whether the same user owns the corresponding graph"
    )
    is_latest_version: bool
    is_favorite: bool
    folder_id: str | None = None
    folder_name: str | None = None  # Denormalized for display

    organization_id: str | None = None
    team_id: str | None = None
    owner_type: prisma.enums.OwnerType = pydantic.Field(
        default=prisma.enums.OwnerType.USER,
        description="Who owns the entry: its person, its team, or its organization",
    )
    can_delete: bool | None = pydantic.Field(
        default=None,
        description="Whether the reader may delete it; null where it wasn't checked",
    )

    is_hidden: bool = False

    recommended_schedule_cron: str | None = None
    is_scheduled: bool = pydantic.Field(
        default=False,
        description="Whether this agent has active execution schedules",
    )
    next_scheduled_run: str | None = pydantic.Field(
        default=None,
        description="ISO 8601 timestamp of the next scheduled run, if any",
    )
    schedule_info_unavailable: bool = pydantic.Field(
        default=False,
        description=(
            "The scheduler didn't answer, so is_scheduled and next_scheduled_run "
            "are unknown rather than false"
        ),
    )
    settings: GraphSettings = pydantic.Field(default_factory=GraphSettings)
    marketplace_listing: Optional["MarketplaceListing"] = None
    store_listing_version_id: str | None = None

    @staticmethod
    def from_db(
        agent: prisma.models.LibraryAgent,
        sub_graphs: Optional[list[prisma.models.AgentGraph]] = None,
        store_listing: Optional[prisma.models.StoreListing] = None,
        execution_count_override: Optional[int] = None,
        schedule_info: Optional[ScheduleInfo] = None,
        store_listing_version_id: Optional[str] = None,
        graph: Optional[GraphModel] = None,
        can_delete: Optional[bool] = None,
        reader_id: Optional[str] = None,
        usable_sign_ins: Container[str] = frozenset(),
    ) -> "LibraryAgent":
        """
        Factory method that constructs a LibraryAgent from a Prisma LibraryAgent
        model instance. A caller reading several agents passes `graph`, built by
        `graph_model_reusing_sub_graph_models`, instead of `sub_graphs`. That graph
        must already be this reader's view of it: the picked files are cleared
        while it is built, not here. Without it, `reader_id`, the entry's own
        person unless given, sees the files of their own workflow and those picked
        with one of their `usable_sign_ins`; in an entry no person owns, only these.
        """
        if not agent.AgentGraph:
            raise ValueError("Associated Agent record is required.")
        next_runs = schedule_info.next_runs if schedule_info else {}

        with_sub_graphs = graph is not None or sub_graphs is not None
        if graph is None:
            # Built by the same rule a batch read uses, so one decision covers
            # the workflow and each of its sub-workflows: whoever does not own
            # one sees none of the files picked in it, nor the credentials
            # embedded in them. That is the case for someone else's agent in
            # this user's library, e.g. one from the marketplace.
            graph = graph_model_reusing_sub_graph_models(
                agent.AgentGraph,
                sub_graphs or [],
                {},
                (
                    None
                    if ownership.is_shared(agent.ownerType)
                    else reader_id or agent.userId
                ),
                keep_ids=usable_sign_ins,
            )
        elif (graph.id, graph.version) != (
            agent.agentGraphId,
            agent.agentGraphVersion,
        ):
            # Every field below is read off `graph`, so the wrong one would
            # describe another workflow under this agent's name.
            raise ValueError("The graph passed is not this library agent's graph")

        created_at = agent.createdAt

        agent_updated_at = agent.AgentGraph.updatedAt
        lib_agent_updated_at = agent.updatedAt

        updated_at = (
            max(agent_updated_at, lib_agent_updated_at)
            if agent_updated_at
            else lib_agent_updated_at
        )

        creator_name = "Unknown"
        creator_image_url = ""
        if agent.Creator:
            creator_name = agent.Creator.name or "Unknown"
            creator_image_url = agent.Creator.avatarUrl or ""

        week_ago = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
            days=7
        )
        executions = agent.AgentGraph.Executions or []
        status_result = _calculate_agent_status(executions, week_ago)
        status = status_result.status
        new_output = status_result.new_output

        execution_count = (
            execution_count_override
            if execution_count_override is not None
            else len(executions)
        )
        success_rate: float | None = None
        avg_correctness_score: float | None = None
        if executions and execution_count > 0:
            success_count = sum(
                1
                for e in executions
                if e.executionStatus == prisma.enums.AgentExecutionStatus.COMPLETED
            )
            # Over the included runs, not the total: an override counts runs
            # the include never loaded, so their outcomes are unknown here.
            success_rate = (success_count / len(executions)) * 100

            correctness_scores = []
            for e in executions:
                if e.stats and isinstance(e.stats, dict):
                    score = e.stats.get("correctness_score")
                    if score is not None and isinstance(score, (int, float)):
                        correctness_scores.append(float(score))
            if correctness_scores:
                avg_correctness_score = sum(correctness_scores) / len(
                    correctness_scores
                )

        recent_executions: list[RecentExecution] = []
        for e in executions:
            exec_score: float | None = None
            exec_summary: str | None = None
            if e.stats and isinstance(e.stats, dict):
                score = e.stats.get("correctness_score")
                if score is not None and isinstance(score, (int, float)):
                    exec_score = float(score)
                summary = e.stats.get("activity_status")
                if summary is not None and isinstance(summary, str):
                    exec_summary = summary
            exec_status = (
                e.executionStatus.value
                if hasattr(e.executionStatus, "value")
                else str(e.executionStatus)
            )
            recent_executions.append(
                RecentExecution(
                    status=exec_status,
                    correctness_score=exec_score,
                    activity_summary=exec_summary,
                )
            )

        can_access_graph = agent.AgentGraph.userId == agent.userId
        is_latest_version = True

        active_listing = store_listing.ActiveVersion if store_listing else None
        creator_profile = store_listing.CreatorProfile if store_listing else None
        marketplace_listing_info = (
            MarketplaceListing(
                id=store_listing.id,
                name=active_listing.name,
                slug=store_listing.slug,
                creator=MarketplaceListingCreator(
                    name=creator_profile.name,
                    id=creator_profile.id,
                    slug=creator_profile.username,
                ),
            )
            if store_listing
            and active_listing
            and creator_profile
            and not store_listing.isDeleted
            else None
        )

        schedule_scope_key = (
            agent.agentGraphId,
            agent.agentGraphVersion,
            agent.organizationId,
            agent.teamId,
        )
        next_scheduled_run = (
            next_runs.get(schedule_scope_key) or next_runs.get(agent.agentGraphId)
            if schedule_info
            else None
        )

        return LibraryAgent(
            id=agent.id,
            graph_id=agent.agentGraphId,
            graph_version=agent.agentGraphVersion,
            image_url=agent.imageUrl,
            creator_name=creator_name,
            creator_image_url=creator_image_url,
            status=status,
            created_at=created_at,
            updated_at=updated_at,
            last_run_at=agent.lastRunAt,
            # Prefer the marketplace title/description snapshotted at download
            # time; fall back to the graph's own values for user-created agents
            # (which have no snapshot). `is not None` so an intentionally empty
            # published value is preserved rather than replaced by the graph's.
            name=library_display_name(agent.name, graph.name),
            description=(
                agent.description
                if agent.description is not None
                else graph.description
            ),
            instructions=graph.instructions,
            input_schema=graph.input_schema,
            output_schema=graph.output_schema,
            credentials_input_schema=(
                graph.credentials_input_schema if with_sub_graphs else None
            ),
            has_external_trigger=graph.has_external_trigger,
            has_human_in_the_loop=graph.has_human_in_the_loop,
            trigger_setup_info=graph.trigger_setup_info,
            new_output=new_output,
            execution_count=execution_count,
            success_rate=success_rate,
            avg_correctness_score=avg_correctness_score,
            recent_executions=recent_executions,
            can_access_graph=can_access_graph,
            is_latest_version=is_latest_version,
            is_favorite=agent.isFavorite,
            is_hidden=agent.isHidden,
            folder_id=agent.folderId,
            folder_name=agent.Folder.name if agent.Folder else None,
            organization_id=agent.organizationId,
            team_id=agent.teamId,
            owner_type=agent.ownerType,
            can_delete=can_delete,
            recommended_schedule_cron=agent.AgentGraph.recommendedScheduleCron,
            is_scheduled=next_scheduled_run is not None,
            next_scheduled_run=next_scheduled_run,
            settings=parse_settings(agent.settings),
            schedule_info_unavailable=bool(
                schedule_info and not schedule_info.available
            ),
            marketplace_listing=marketplace_listing_info,
            store_listing_version_id=store_listing_version_id,
        )


class AgentStatusResult(pydantic.BaseModel):
    status: LibraryAgentStatus
    new_output: bool


def _calculate_agent_status(
    executions: list[prisma.models.AgentGraphExecution],
    recent_threshold: datetime.datetime,
) -> AgentStatusResult:
    """
    Helper function to determine the overall agent status and whether there
    is new output (i.e., completed runs within the recent threshold).

    :param executions: A list of AgentGraphExecution objects.
    :param recent_threshold: A datetime; any execution after this indicates new output.
    :return: (AgentStatus, new_output_flag)
    """

    if not executions:
        return AgentStatusResult(status=LibraryAgentStatus.COMPLETED, new_output=False)

    status_counts = {status: 0 for status in prisma.enums.AgentExecutionStatus}
    new_output = False

    for execution in executions:
        if execution.createdAt >= recent_threshold:
            if execution.executionStatus == prisma.enums.AgentExecutionStatus.COMPLETED:
                new_output = True
        status_counts[execution.executionStatus] += 1

    if status_counts[prisma.enums.AgentExecutionStatus.FAILED] > 0:
        return AgentStatusResult(status=LibraryAgentStatus.ERROR, new_output=new_output)
    elif status_counts[prisma.enums.AgentExecutionStatus.QUEUED] > 0:
        return AgentStatusResult(
            status=LibraryAgentStatus.WAITING, new_output=new_output
        )
    elif status_counts[prisma.enums.AgentExecutionStatus.RUNNING] > 0:
        return AgentStatusResult(
            status=LibraryAgentStatus.HEALTHY, new_output=new_output
        )
    else:
        return AgentStatusResult(
            status=LibraryAgentStatus.COMPLETED, new_output=new_output
        )


class LibraryAgentResponse(pydantic.BaseModel):
    """Response schema for a list of library agents and pagination info."""

    agents: list[LibraryAgent]
    pagination: Pagination


class LibraryAgentPresetCreatable(pydantic.BaseModel):
    """
    Request model used when creating a new preset for a library agent.

    A preset's webhook is never caller-specified here; webhook-triggered presets
    are created through ``POST /presets/setup-trigger``, which provisions a
    webhook owned by the caller server-side.
    """

    graph_id: str
    graph_version: GraphVersion

    inputs: GraphInput
    credentials: dict[str, CredentialsMetaInput]

    name: str
    description: str

    is_active: bool = True


class LibraryAgentPresetCreatableFromGraphExecution(pydantic.BaseModel):
    """
    Request model used when creating a new preset for a library agent.
    """

    graph_execution_id: str = pydantic.Field(..., max_length=MAX_ID_LENGTH)

    name: str = pydantic.Field(..., max_length=MAX_NAME_LENGTH)
    description: str = pydantic.Field(..., max_length=MAX_DESCRIPTION_LENGTH)

    is_active: bool = True


class LibraryAgentPresetUpdatable(pydantic.BaseModel):
    """
    Request model used when updating a preset for a library agent.
    """

    inputs: Optional[GraphInput] = None
    credentials: Optional[dict[str, CredentialsMetaInput]] = None

    name: Optional[str] = pydantic.Field(default=None, max_length=MAX_NAME_LENGTH)
    description: Optional[str] = pydantic.Field(
        default=None, max_length=MAX_DESCRIPTION_LENGTH
    )

    is_active: Optional[bool] = None


class TriggeredPresetSetupRequest(pydantic.BaseModel):
    name: str = pydantic.Field(..., max_length=MAX_NAME_LENGTH)
    description: str = pydantic.Field(default="", max_length=MAX_DESCRIPTION_LENGTH)

    graph_id: str = pydantic.Field(..., max_length=MAX_ID_LENGTH)
    graph_version: GraphVersion

    trigger_config: dict[str, Any]
    constant_inputs: dict[str, Any] = pydantic.Field(
        default_factory=dict, description="Regular graph input values"
    )
    agent_credentials: dict[str, CredentialsMetaInput] = pydantic.Field(
        default_factory=dict
    )


class LibraryAgentPreset(LibraryAgentPresetCreatable):
    """Represents a preset configuration for a library agent."""

    id: str
    user_id: str
    created_at: datetime.datetime
    updated_at: datetime.datetime

    # Resource-follows-parent tenancy: presets are tagged with the parent
    # graph's org/team at creation. Executions of the preset attribute to
    # THIS org/team, not the caller's active header context.
    organization_id: str | None = None
    team_id: str | None = None

    # Read-only in responses; set server-side via the setup-trigger flow only.
    webhook_id: Optional[str] = None
    webhook: "WebhookWithoutSecrets | None"

    # Expert attribution, resolved server-side at creation; every run this
    # preset fires inherits it.
    expert_id: Optional[str] = None

    @classmethod
    def from_db(cls, preset: prisma.models.AgentPreset) -> "LibraryAgentPreset":
        from backend.data.integrations import WebhookWithoutSecrets

        if preset.InputPresets is None:
            raise ValueError("InputPresets must be included in AgentPreset query")
        if preset.webhookId and preset.Webhook is None:
            raise ValueError(
                "Webhook must be included in AgentPreset query when webhookId is set"
            )

        if len(preset.InputPresets) >= MAX_NODE_INPUT_OUTPUT_FETCH:
            logger.warning(
                f"Preset {preset.id} InputPresets rows hit "
                "MAX_NODE_INPUT_OUTPUT_FETCH cap; result may be truncated"
            )

        input_data: GraphInput = {}
        input_credentials: dict[str, CredentialsMetaInput] = {}

        for preset_input in preset.InputPresets:
            if not is_credentials_field_name(preset_input.name):
                input_data[preset_input.name] = preset_input.data
            else:
                input_credentials[preset_input.name] = (
                    CredentialsMetaInput.model_validate(preset_input.data)
                )

        return cls(
            id=preset.id,
            user_id=preset.userId,
            created_at=preset.createdAt,
            updated_at=preset.updatedAt,
            graph_id=preset.agentGraphId,
            graph_version=preset.agentGraphVersion,
            name=preset.name,
            description=preset.description,
            is_active=preset.isActive,
            inputs=input_data,
            credentials=input_credentials,
            organization_id=preset.organizationId,
            team_id=preset.teamId,
            webhook_id=preset.webhookId,
            webhook=(
                WebhookWithoutSecrets.from_db(preset.Webhook)
                if preset.Webhook
                else None
            ),
            expert_id=preset.expertId,
        )


class LibraryAgentPresetResponse(pydantic.BaseModel):
    """Response schema for a list of agent presets and pagination info."""

    presets: list[LibraryAgentPreset]
    pagination: Pagination


class SkippedWebhookPreset(pydantic.BaseModel):
    """A webhook preset that was left pinned to its old version because the
    newly activated version swaps or reconfigures the trigger block. The user
    needs to reconfigure the trigger on the new version for it to fire."""

    id: str
    name: str
    pinned_version: int


class WebhookPresetMigrationResult(pydantic.BaseModel):
    """Outcome of migrating webhook-attached presets to a new graph version."""

    migrated_count: int = 0
    skipped_presets: list[SkippedWebhookPreset] = pydantic.Field(default_factory=list)


class LibraryAgentSort(str, Enum):
    """Possible sort options for sorting library agents."""

    CREATED_AT = "createdAt"
    UPDATED_AT = "updatedAt"
    LAST_RUN = "lastRunAt"


class LibraryAgentUpdateRequest(pydantic.BaseModel):
    """
    Schema for updating a library agent via PUT.

    Includes flags for auto-updating version, marking as favorite,
    archiving, or deleting.
    """

    auto_update_version: Optional[bool] = pydantic.Field(
        default=None, description="Auto-update the agent version"
    )
    graph_version: Optional[GraphVersion] = pydantic.Field(
        default=None, description="Specific graph version to update to"
    )
    is_favorite: Optional[bool] = pydantic.Field(
        default=None, description="Mark the agent as a favorite"
    )
    is_archived: Optional[bool] = pydantic.Field(
        default=None, description="Archive the agent"
    )
    is_hidden: Optional[bool] = pydantic.Field(
        default=None,
        description="Whether to hide the agent from the library listing",
    )
    settings: Optional[GraphSettings] = pydantic.Field(
        default=None, description="User-specific settings for this library agent"
    )
    folder_id: Optional[str] = pydantic.Field(
        default=None,
        max_length=MAX_ID_LENGTH,
        description="Folder ID to move agent to (None to move to root)",
    )
