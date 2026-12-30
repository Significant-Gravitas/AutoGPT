import asyncio
import logging
import uuid
from collections import Counter, defaultdict
from collections.abc import Collection, Container, Iterable, Mapping, Sequence
from datetime import datetime, timezone
from itertools import chain
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Final,
    Literal,
    Optional,
    Self,
    cast,
    get_args,
)

from autogpt_libs.auth.permissions import TeamAccess
from prisma import Prisma
from prisma.enums import (
    GrantCapability,
    OrgMemberStatus,
    OwnerType,
    SubmissionStatus,
)
from prisma.errors import ForeignKeyViolationError
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    AgentNode,
    AgentNodeExecutionInputOutput,
    AgentNodeLink,
    AgentPreset,
    ExpertWorkflow,
    LibraryAgent,
    Organization,
    OrgMember,
    StoreListingVersion,
)
from prisma.types import (
    AgentGraphCreateInput,
    AgentGraphInclude,
    AgentGraphOrderByInput,
    AgentGraphWhereInput,
    AgentNodeCreateInput,
    AgentNodeLinkCreateInput,
    LibraryAgentOrderByInput,
    LibraryAgentWhereInput,
)
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PrivateAttr,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    field_validator,
)
from pydantic.fields import computed_field

from backend.blocks import get_block, get_block_definition, get_blocks
from backend.blocks._base import Block, BlockSchemaInput, BlockType, EmptySchema
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.blocks.own_model_lists import own_model_replacements
from backend.data import ownership
from backend.data.grants import grant_covers_version, resolve_graph_grants
from backend.data.llm_registry.llm_models import (
    LEGACY_MODEL_MAPPINGS,
    LLMModel,
    is_llm_model_field,
)
from backend.data.personal_scope import canonical_personal_scope, personal_org_ids
from backend.data.tenancy import (
    agent_graph_attachment_barriers,
    get_user_team_ids,
    tenancy_for_new_row,
    visibility_filter,
)
from backend.integrations.picked_files import usable_sign_ins
from backend.integrations.providers import ProviderName
from backend.util import type as type_utils
from backend.util.cron import normalize_recommended_schedule
from backend.util.exceptions import (
    BlockDisabledError,
    GraphInUseError,
    GraphNotAccessibleError,
    GraphNotInLibraryError,
    GraphValidationError,
    NotAuthorizedError,
    NotFoundError,
    SubGraphsTooLargeError,
)
from backend.util.json import SafeJson, dumps
from backend.util.models import GraphVersion, Pagination
from backend.util.request import parse_url
from backend.util.text import split_camelcase
from backend.util.text_limits import (
    MAX_GRAPH_NAME_LENGTH,
    MAX_INSTRUCTIONS_LENGTH,
    MAX_LIST_ENTRIES,
    UNSAVEABLE_CHARACTER,
)

from .block import BlockInput
from .db import BaseDbModel, execute_raw_with_schema, query_raw_with_schema, transaction
from .dynamic_fields import (
    DICT_SPLIT,
    assert_safe_pin_name,
    is_tool_pin,
    sanitize_pin_name,
)
from .includes import AGENT_GRAPH_INCLUDE, AGENT_NODE_INCLUDE, MAX_GRAPH_VERSIONS_FETCH
from .model import CredentialsFieldInfo, CredentialsMetaInput, is_credentials_field_name

if TYPE_CHECKING:
    from backend.blocks._base import AnyBlockSchema

    from .execution import NodesInputMasks

logger = logging.getLogger(__name__)

SUB_WORKFLOW_RUNS_ITSELF = (
    "A workflow can't run itself as a sub-workflow, directly or through other "
    "workflows"
)


class GraphSettings(BaseModel):
    # Use Annotated with BeforeValidator to coerce None to default values.
    # This handles cases where the database has null values for these fields.
    model_config = {"extra": "ignore"}

    human_in_the_loop_safe_mode: Annotated[
        bool, BeforeValidator(lambda v: v if v is not None else True)
    ] = True
    builder_chat_session_id: str | None = None


class Link(BaseDbModel):
    source_id: str
    sink_id: str
    source_name: str
    sink_name: str
    is_static: bool = False

    @staticmethod
    def from_db(link: AgentNodeLink):
        return Link(
            id=link.id,
            source_name=link.sourceName,
            source_id=link.agentNodeSourceId,
            sink_name=link.sinkName,
            sink_id=link.agentNodeSinkId,
            is_static=link.isStatic,
        )

    @property
    def ends(self) -> tuple[str, str, str, str]:
        """The two pins the link connects; links with the same ends are
        duplicates of each other."""
        return (self.source_id, self.source_name, self.sink_id, self.sink_name)

    def __hash__(self):
        return hash(
            (self.id, self.source_id, self.sink_id, self.source_name, self.sink_name)
        )


def dedupe_links(links: Iterable[Link]) -> list[Link]:
    """Keeps the first link for each pair of ends, in order; it is static if
    any of its duplicates is."""
    unique: dict[tuple[str, str, str, str], Link] = {}
    for link in links:
        kept = unique.setdefault(link.ends, link)
        if link.is_static and not kept.is_static:
            unique[link.ends] = kept.model_copy(update={"is_static": True})
    return list(unique.values())


class Node(BaseDbModel):
    block_id: str
    input_default: BlockInput = Field(  # dict[input_name, default_value]
        default_factory=dict
    )
    metadata: dict[str, Any] = Field(default_factory=dict)
    input_links: list[Link] = Field(default_factory=list)
    output_links: list[Link] = Field(default_factory=list)

    @property
    def credentials_optional(self) -> bool:
        """
        Whether credentials are optional for this node.
        When True and credentials are not configured, the node will be skipped
        during execution rather than causing a validation error.
        """
        return self.metadata.get("credentials_optional", False)

    @property
    def block(self) -> "AnyBlockSchema | _UnknownBlockBase":
        """The node's block, shared with every other node of it: read what it
        declares, never run it (see `new_block`). UnknownBlock if deleted."""
        return self._block_or_placeholder(get_block_definition(self.block_id))

    def new_block(self) -> "AnyBlockSchema | _UnknownBlockBase":
        """A block instance of the node's own, to run it with."""
        return self._block_or_placeholder(get_block(self.block_id))

    def _block_or_placeholder(
        self, block: "AnyBlockSchema | None"
    ) -> "AnyBlockSchema | _UnknownBlockBase":
        if not block:
            # Log warning but don't raise exception - return a placeholder block for deleted blocks
            logger.warning(
                f"Block #{self.block_id} does not exist for Node #{self.id} (deleted/missing block), using UnknownBlock"
            )
            return _UnknownBlockBase(self.block_id)
        return block

    def stripped_for_export(self, *, keep_picked_files: bool = False) -> Self:
        """
        Returns a copy of the node with non-transferable input values removed:
        - fields the block schema declares as a `CredentialsMetaInput`
          (point at the original owner's credentials store; importers must
          wire up their own)
        - fields the block schema marks with `secret: true` via
          `SchemaField(secret=True)` (block-author-declared sensitive values)
        - files picked with an auto-credentials picker (e.g. a GoogleDriveFile),
          which name the owner's file and embed their `_credentials_id`. These
          are nulled rather than removed: an explicit None tells the executor the
          file was cleared, so importers and forks pick their own. Kept with
          *keep_picked_files*, for a reader whose own files these are by now
          (see `get_graph`).
        - a sub-agent node's `user_id`, which `reassign_ids` stamps with the
          owner's id on save and stamps again with the importer's. It is
          blanked rather than removed: the field is required, and the agent
          generator validates an edited copy before its save stamps the id.
        """
        stripped_node = self.model_copy(deep=True)

        if self.block_id == AgentExecutorBlock().id:
            stripped_node.input_default["user_id"] = ""

        if stripped_node.input_default:
            for field_name in self.block.input_schema.get_credentials_fields():
                stripped_node.input_default.pop(field_name, None)

            schema_props = self.block.input_schema.jsonschema().get("properties", {})
            for field_name, field_schema in schema_props.items():
                if (
                    isinstance(field_schema, dict)
                    and field_schema.get("secret", False) is True
                ):
                    stripped_node.input_default.pop(field_name, None)

            if not keep_picked_files:
                for field_name in _auto_credentials_field_names(self):
                    if field_name in stripped_node.input_default:
                        stripped_node.input_default[field_name] = None
                for place in picked_files(self):
                    put_file(stripped_node, place, None)

        return stripped_node


class NodeModel(Node):
    graph_id: str
    graph_version: int

    webhook_id: Optional[str] = None
    # webhook: Optional["Webhook"] = None  # deprecated

    @staticmethod
    def from_db(node: AgentNode, for_export: bool = False) -> "NodeModel":
        input_default = type_utils.convert(node.constantInput, BlockInput)
        # A node saved on a model its block's own list no longer offers reads
        # as the model it runs, so the builder shows, and saves, that one.
        if moved := own_model_replacements(node.agentBlockId, input_default):
            input_default = {**input_default, **moved}
        if block := get_block_definition(node.agentBlockId):
            input_default = block.input_schema.fill_omitted_input(input_default)
        obj = NodeModel(
            id=node.id,
            block_id=node.agentBlockId,
            input_default=input_default,
            metadata=type_utils.convert(node.metadata, dict[str, Any]),
            graph_id=node.agentGraphId,
            graph_version=node.agentGraphVersion,
            webhook_id=node.webhookId,
        )
        obj.input_links = dedupe_links(Link.from_db(link) for link in node.Input or [])
        obj.output_links = dedupe_links(
            Link.from_db(link) for link in node.Output or []
        )
        if for_export:
            return obj.stripped_for_export()
        return obj

    def is_triggered_by_event_type(self, event_type: str) -> bool:
        return self.block.is_triggered_by_event_type(self.input_default, event_type)

    def stripped_for_export(self, *, keep_picked_files: bool = False) -> Self:
        """`Node.stripped_for_export`, and also drops `webhook_id` (points at
        the original owner's webhook subscription)."""
        stripped_node = super().stripped_for_export(keep_picked_files=keep_picked_files)
        stripped_node.webhook_id = None
        return stripped_node


def _without_copied_defaults(node: Node) -> BlockInput:
    """What is stored of a node's input. A step that runs another workflow has a copy of
    that one's input schema, which is stored without the files picked as defaults there:
    they show, and run, by that workflow's own (`picked_files`)."""
    schema = node.input_default.get("input_schema")
    if node.block_id != AgentExecutorBlock().id or not isinstance(schema, dict):
        return node.input_default
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return node.input_default
    kept = {
        name: (
            {key: value for key, value in field.items() if key != "default"}
            if isinstance(field, dict)
            and isinstance(field.get("default"), dict)
            and "_credentials_id" in field["default"]
            else field
        )
        for name, field in properties.items()
    }
    return {**node.input_default, "input_schema": {**schema, "properties": kept}}


# Where a picked file stands in a step's input: the input's name or, in a step that runs
# another workflow, the way to that one's input.
FilePlace = tuple[str, ...]


def picked_files(node: Node) -> dict[FilePlace, dict[str, Any]]:
    """The files picked in a step, by where each stands."""
    return _files_in(node.block_id, node.input_default)


def _files_in(
    block_id: str, input_default: Mapping[str, Any]
) -> dict[FilePlace, dict[str, Any]]:
    holders: list[tuple[FilePlace, Mapping[str, Any]]] = []
    if any(map(_is_picked_file, input_default.values())):
        fields = _picked_file_fields(block_id, input_default)
        holders.append(((), {name: input_default.get(name) for name in fields}))
    if "graph_id" in input_default and block_id == AgentExecutorBlock().id:
        # Its form is the other workflow's, so no field of its own says which of its
        # values was picked. A run ignores masks saved in it, but they can be read.
        masks = input_default.get("nodes_input_masks")
        for way, holder in (
            (("inputs",), input_default.get("inputs")),
            *(
                (("nodes_input_masks", str(node_id)), mask)
                for node_id, mask in (masks if isinstance(masks, dict) else {}).items()
            ),
        ):
            if isinstance(holder, dict):
                holders.append((way, holder))
    return {
        (*way, name): value
        for way, holder in holders
        for name, value in holder.items()
        if _is_picked_file(value)
    }


def _is_picked_file(value: Any) -> bool:
    return isinstance(value, dict) and "_credentials_id" in value


def put_file(node: Node, place: FilePlace, file: dict[str, Any] | None) -> None:
    """Put *file* in the step's input at *place*, or take out what is there. What is
    taken out of another workflow's input isn't given to it at all, so that one's own
    default applies, or its run asks for a file."""
    holder = node.input_default
    for key in place[:-1]:
        inner = holder.get(key)
        holder[key] = dict(inner) if isinstance(inner, dict) else {}
        holder = holder[key]
    if file is None and len(place) > 1:
        holder.pop(place[-1], None)
    else:
        holder[place[-1]] = file


def value_at(node: Node, place: FilePlace) -> Any:
    value: Any = node.input_default
    for key in place:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _auto_credentials_field_names(node: Node) -> list[str]:
    return _picked_file_fields(node.block_id, node.input_default)


def _picked_file_fields(block_id: str, input_default: Mapping[str, Any]) -> list[str]:
    """Inputs of a node's block that hold a picked file: the auto-credentials
    picker fields its schema declares, plus any input typed as a file carrying
    `_credentials_id`. The second covers the default of an agent's Google Drive
    file input, whose picker is only declared per node."""
    block = get_block_definition(block_id)
    if block is None:
        # The block was removed, so no schema says which inputs are pickers.
        # Treat any value that embeds a `_credentials_id` as one, so a picked
        # file doesn't slip through exports and non-owner reads.
        return [
            field_name
            for field_name, value in input_default.items()
            if isinstance(value, dict) and "_credentials_id" in value
        ]
    input_schema = block.input_schema
    declared = [
        info["field_name"]
        for info in input_schema.get_auto_credentials_fields().values()
    ]
    typed = [
        field_name
        for field_name, field in input_schema.model_fields.items()
        if field_name not in declared and _holds_picked_file(field.annotation)
    ]
    return declared + typed


def _holds_picked_file(annotation: Any) -> bool:
    """Whether a field of this type holds a picked file: a model with a
    `_credentials_id` field, like GoogleDriveFile, or an Optional of one."""
    return any(
        isinstance(candidate, type)
        and issubclass(candidate, BaseModel)
        and any(
            field.alias == "_credentials_id"
            for field in candidate.model_fields.values()
        )
        for candidate in (annotation, *get_args(annotation))
    )


# Checked at the save rather than on the model, because `GraphMeta` and
# `GraphModel` read stored rows through it.
GRAPH_TEXT_MAX_LENGTHS = {
    "name": MAX_GRAPH_NAME_LENGTH,
    "description": MAX_INSTRUCTIONS_LENGTH,
    "instructions": MAX_INSTRUCTIONS_LENGTH,
}

# Each sub-graph a save carries is written, and gets a library entry, on its own.
MAX_SUB_GRAPHS_PER_SAVE = MAX_LIST_ENTRIES


class GraphBaseMeta(BaseDbModel):
    """
    Shared base for `GraphMeta` and `BaseGraph`, with core graph metadata fields.
    """

    version: GraphVersion = 1
    is_active: bool = True
    name: str
    description: str
    instructions: str | None = None
    recommended_schedule_cron: str | None = None
    forked_from_id: str | None = None
    forked_from_version: GraphVersion | None = None

    # Unlike the length bound above, this can live on the model: Postgres
    # text columns cannot store NUL, so no stored row read through
    # `GraphMeta`/`GraphModel` can carry one. Rejecting it here turns a
    # create/update into a 422 instead of a 500 from the database.
    # `instructions` is left out: a save doesn't write it.
    @field_validator("name", "description")
    @classmethod
    def _text_must_not_contain_nul(cls, value: str, info: ValidationInfo) -> str:
        if "\x00" in value:
            raise ValueError(f"Workflow {info.field_name} {UNSAVEABLE_CHARACTER}")
        return value


class _SharedSubGraphMemo(BaseModel):
    """What the graphs that share one sub-graph model derive from its nodes."""

    # The sub-graph's entries of `aggregate_credentials_inputs`'s
    # `node_credential_data` and `node_required_map`.
    credentials_inputs: (
        tuple[list[tuple[CredentialsFieldInfo, tuple[str, str]]], dict[str, bool]]
        | None
    ) = None
    # What the walk raised, re-raised for the next graph sharing this sub-graph,
    # so it gets the cause rather than a generic refusal.
    credentials_inputs_error: Exception | None = None

    model_config = ConfigDict(arbitrary_types_allowed=True)


class BaseGraph(GraphBaseMeta):
    """
    Graph with nodes, links, and computed I/O schema fields.

    Used to represent sub-graphs within a `Graph`. Contains the full graph
    structure including nodes and links, plus computed fields for schemas
    and trigger info. Does NOT include user_id or created_at (see GraphModel).
    """

    nodes: list[Node] = Field(default_factory=list)
    links: list[Link] = Field(default_factory=list)
    # Set on a sub-graph model several graphs share (`graph_model_reusing_sub_graph_models`).
    _shared_memo: _SharedSubGraphMemo | None = PrivateAttr(default=None)

    @computed_field
    @property
    def input_schema(self) -> dict[str, Any]:
        return self._generate_schema(
            *(
                (block.input_schema, node.input_default)
                for node in self.nodes
                if (block := node.block).block_type == BlockType.INPUT
                and issubclass(block.input_schema, AgentInputBlock.Input)
            )
        )

    @computed_field
    @property
    def output_schema(self) -> dict[str, Any]:
        return self._generate_schema(
            *(
                (block.input_schema, node.input_default)
                for node in self.nodes
                if (block := node.block).block_type == BlockType.OUTPUT
                and issubclass(block.input_schema, AgentOutputBlock.Input)
            )
        )

    @computed_field
    @property
    def has_external_trigger(self) -> bool:
        return self.webhook_input_node is not None

    @computed_field
    @property
    def has_human_in_the_loop(self) -> bool:
        return any(
            node.block_id
            for node in self.nodes
            if node.block.block_type == BlockType.HUMAN_IN_THE_LOOP
        )

    @property
    def webhook_input_node(self) -> Node | None:
        return next(
            (
                node
                for node in self.nodes
                if node.block.block_type
                in (BlockType.WEBHOOK, BlockType.WEBHOOK_MANUAL)
            ),
            None,
        )

    @computed_field
    @property
    def trigger_setup_info(self) -> "GraphTriggerInfo | None":
        if not (
            self.webhook_input_node
            and (trigger_block := self.webhook_input_node.block).webhook_config
        ):
            return None

        return GraphTriggerInfo(
            provider=trigger_block.webhook_config.provider,
            config_schema={
                **(json_schema := trigger_block.input_schema.jsonschema()),
                "properties": {
                    pn: sub_schema
                    for pn, sub_schema in json_schema["properties"].items()
                    if not is_credentials_field_name(pn)
                },
                "required": [
                    pn
                    for pn in json_schema.get("required", [])
                    if not is_credentials_field_name(pn)
                ],
            },
            credentials_input_name=next(
                iter(trigger_block.input_schema.get_credentials_fields()), None
            ),
        )

    @staticmethod
    def _generate_schema(
        *props: tuple[type[AgentInputBlock.Input] | type[AgentOutputBlock.Input], dict],
    ) -> dict[str, Any]:
        schema_fields: list[AgentInputBlock.Input | AgentOutputBlock.Input] = []
        for type_class, input_default in props:
            # An input or output without a name isn't part of the graph's
            # interface yet; validate_graph reports the missing name.
            if not str(input_default.get("name") or "").strip():
                continue
            try:
                schema_fields.append(type_class.model_construct(**input_default))
            except Exception as e:
                logger.error(f"Invalid {type_class}: {input_default}, {e}")

        try:
            return {
                "type": "object",
                "properties": {
                    p.name: {
                        **{
                            k: v
                            for k, v in p.generate_schema().items()
                            if k not in ["description", "default", "secret"]
                        },
                        "secret": False,
                        "advanced": p.advanced and p.is_optional(),
                        "title": p.title or p.name,
                        **({"description": p.description} if p.description else {}),
                        **({"default": p.value} if p.value is not None else {}),
                    }
                    for p in schema_fields
                },
                "required": [p.name for p in schema_fields if not p.is_optional()],
            }
        except AttributeError as e:
            raise ValueError(str(e)) from e

    def _own_credentials_inputs(
        self,
    ) -> tuple[list[tuple[CredentialsFieldInfo, tuple[str, str]]], dict[str, bool]]:
        """This graph's own nodes' credentials fields, and which of them are
        required. `aggregate_credentials_inputs` walks this once per graph and
        remembers the result, or the error, on a shared sub-graph's memo."""
        credential_data: list[tuple[CredentialsFieldInfo, tuple[str, str]]] = []
        required_map: dict[str, bool] = {}

        linked_inputs = {
            (link.sink_id, sanitize_pin_name(link.sink_name)) for link in self.links
        }

        for node in self.nodes:
            # Conditional credential fields can have a schema default while
            # still requiring credentials for the currently selected route.
            block_required = node.block.input_schema.get_required_fields()
            required_map[node.id] = False
            # An MCP Tool step's credential is its server's, which often needs
            # none. The step runs without one and says when its server wants
            # one, so a run never has to name one.
            credentials_optional = (
                node.credentials_optional or node.block.block_type == BlockType.MCP_TOOL
            )

            for (
                field_name,
                field_info,
            ) in node.block.input_schema.get_credentials_fields_info().items():
                discriminator = field_info.discriminator
                if not discriminator:
                    if not credentials_optional and field_name in block_required:
                        required_map[node.id] = True
                    credential_data.append((field_info, (node.id, field_name)))
                    continue

                discriminator_is_linked = (
                    node.id,
                    sanitize_pin_name(discriminator),
                ) in linked_inputs
                # An upstream link overrides the saved/default value at
                # runtime, so its value is unknown during aggregation.
                discriminator_value = (
                    None
                    if discriminator_is_linked
                    else node.input_default.get(discriminator)
                )
                if (
                    discriminator_value is None
                    and field_info.discriminator_type_mapping
                    and not discriminator_is_linked
                ):
                    # The node hasn't pinned the discriminator, but the
                    # executor will: it builds `input_schema(**input_default)`,
                    # so pydantic fills the schema default. Resolve it the
                    # same way here.
                    #
                    # Only when the credential TYPE depends on the
                    # discriminator. There the un-discriminated union is a
                    # cross-product that asserts pairs which don't exist
                    # (e.g. codex+api_key, openai+oauth2). For mapping-only
                    # discriminators the type set is a singleton, so the
                    # union is faithful and is left alone — its slot key is
                    # what persisted preset/schedule credentials are keyed by.
                    discriminator_value = _mappable_discriminator_default(
                        node.block.input_schema, field_info
                    )

                required_discriminator_value = discriminator_value
                if required_discriminator_value is None and not discriminator_is_linked:
                    required_discriminator_value = (
                        node.block.input_schema.get_field_schema(discriminator).get(
                            "default"
                        )
                    )
                if not credentials_optional and (
                    field_name in block_required
                    or (
                        discriminator_is_linked
                        and bool(field_info.credential_free_discriminator_values)
                        and any(
                            field_info.requires_credentials(value)
                            for value in field_info.discriminator_mapping or {}
                        )
                    )
                    or (
                        required_discriminator_value is not None
                        and field_info.requires_credentials(
                            required_discriminator_value
                        )
                    )
                ):
                    required_map[node.id] = True

                if discriminator_value is None:
                    credential_data.append((field_info, (node.id, field_name)))
                    continue

                # A selection that needs no credential contributes no slot.
                # Discriminating on it would raise, and this runs inside a
                # computed_field where that breaks schema generation for
                # the whole graph.
                #
                # Only for an optional field. A *required* credential whose
                # discriminator maps to nothing is not "credit-funded", it
                # is broken — a node pinned to a since-removed LLM model
                # lands here, and `discriminate()` raising is what produces
                # the actionable "Model 'X' is not supported. It may have
                # been deprecated." Skipping instead would drop the slot
                # silently and the run form would never ask for the key.
                if field_name not in block_required and not (
                    field_info.requires_credentials(discriminator_value)
                ):
                    continue

                discriminated_info = field_info.discriminate(discriminator_value)
                discriminated_info.discriminator_values.add(discriminator_value)

                credential_data.append((discriminated_info, (node.id, field_name)))

        return credential_data, required_map


class GraphTriggerInfo(BaseModel):
    provider: ProviderName
    config_schema: dict[str, Any] = Field(
        description="Input schema for the trigger block"
    )
    credentials_input_name: Optional[str]


def unknown_inputs(
    input_schema: dict[str, Any], inputs: Mapping[str, Any]
) -> list[str]:
    """Names in `inputs` that a graph's `input_schema` has no input for."""
    return sorted(inputs.keys() - input_schema.get("properties", {}).keys())


def missing_inputs(
    input_schema: dict[str, Any], inputs: Mapping[str, Any]
) -> list[str]:
    """Required inputs of a graph's `input_schema` that `inputs` omits or sets to null."""
    return sorted(
        name for name in input_schema.get("required", []) if inputs.get(name) is None
    )


class Graph(BaseGraph):
    """Creatable graph model used in API create/update endpoints."""

    sub_graphs: list[BaseGraph] = Field(default_factory=list)  # Flattened sub-graphs


class GraphMeta(GraphBaseMeta):
    """
    Lightweight graph metadata model representing an existing graph from the database,
    for use in listings and summaries.

    Lacks `GraphModel`'s nodes, links, and expensive computed fields.
    Use for list endpoints where full graph data is not needed and performance matters.
    """

    id: str  # type: ignore
    version: int  # type: ignore
    # The owning person; None when its team or organization owns it.
    user_id: str | None
    owner_type: OwnerType = OwnerType.USER
    # Who saved this version; kept when they leave a shared workflow's team.
    created_by_user_id: str | None = None
    created_at: datetime
    # Org/team tenancy from the graph row. Resources bound to a graph
    # (webhooks, presets) inherit THIS tenant, not the caller's active org.
    organization_id: str | None = None
    team_id: str | None = None

    @property
    def owner_key(self) -> str:
        """Its owner as `ownership.owner_key` names it."""
        return ownership.owner_key(
            self.owner_type, self.user_id, self.organization_id, self.team_id
        )

    @classmethod
    def from_db(cls, graph: "AgentGraph") -> Self:
        return cls(
            id=graph.id,
            version=graph.version,
            is_active=graph.isActive,
            name=graph.name or "",
            description=graph.description or "",
            instructions=graph.instructions,
            recommended_schedule_cron=graph.recommendedScheduleCron,
            forked_from_id=graph.forkedFromId,
            forked_from_version=graph.forkedFromVersion,
            user_id=graph.userId,
            owner_type=graph.ownerType,
            created_by_user_id=graph.createdByUserId,
            created_at=graph.createdAt,
            organization_id=graph.organizationId,
            team_id=graph.teamId,
        )


def _mappable_discriminator_default(
    input_schema: type[BlockSchemaInput],
    field_info: CredentialsFieldInfo,
) -> Any:
    """The discriminator's schema default, or None if it can't discriminate.

    Read from the serialized schema rather than the model field so the value is
    a plain JSON scalar matching `discriminator_mapping` keys instead of a
    Python enum member. Returns None unless the default is actually present in
    the mapping, because `discriminate()` raises on unknown values and this
    runs inside a computed_field where raising would break schema generation.
    """
    discriminator = field_info.discriminator
    mapping = field_info.discriminator_mapping
    if not discriminator or not mapping:
        return None

    # `.get`, not indexing: a schema with no properties at all would raise
    # here, and this runs inside a computed_field where that breaks schema
    # generation for the whole graph — the failure mode this helper's
    # None-returning contract exists to avoid.
    properties = input_schema.jsonschema().get("properties", {})
    field_schema = properties.get(discriminator, {})
    default = field_schema.get("default")
    return default if default in mapping else None


def _refuses_platform_credentials(
    nodes: Mapping[str, Node], node_field_pairs: Iterable[tuple[str, str]]
) -> bool:
    """Whether a step behind an aggregated credentials field refuses the
    platform's shared keys, by the check graph validation makes on the step's
    saved inputs. The run form and schedule dialog then keep the field off the
    platform's key, as the builder does from the block's own schema."""
    return any(
        (node := nodes.get(node_id)) is not None
        and node.block.refuses_platform_credentials_for(node.input_default)
        for node_id, _ in node_field_pairs
    )


class GraphModel(Graph, GraphMeta):
    """
    Full graph model representing an existing graph from the database.

    This is the primary model for working with persisted graphs. Includes all
    graph data (nodes, links, sub_graphs) plus user ownership and timestamps.
    Provides computed fields (input_schema, output_schema, etc.) used during
    set-up (frontend) and execution (backend).

    Inherits from:
    - `Graph`: provides structure (nodes, links, sub_graphs) and computed schemas
    - `GraphMeta`: provides user_id, created_at for database records
    """

    nodes: list[NodeModel] = Field(default_factory=list)  # type: ignore

    @property
    def starting_nodes(self) -> list[NodeModel]:
        outbound_nodes = {link.sink_id for link in self.links}
        input_nodes = {
            node.id for node in self.nodes if node.block.block_type == BlockType.INPUT
        }
        return [
            node
            for node in self.nodes
            if node.id not in outbound_nodes or node.id in input_nodes
        ]

    @property
    def webhook_input_node(self) -> NodeModel | None:  # type: ignore
        return cast(NodeModel, super().webhook_input_node)

    @computed_field
    @property
    def credentials_input_schema(self) -> dict[str, Any]:
        graph_credentials_inputs = self.regular_credentials_inputs
        logger.debug(
            f"Combined credentials input fields for graph #{self.id} ({self.name}): "
            f"{graph_credentials_inputs}"
        )

        self._warn_uncombined_credentials_inputs(graph_credentials_inputs)

        # Build JSON schema directly to avoid expensive create_model + validation overhead
        properties = {}
        required_fields = []
        nodes_by_id = {
            node.id: node for graph in (self, *self.sub_graphs) for node in graph.nodes
        }

        for agg_field_key, (
            field_info,
            node_field_pairs,
            is_required,
        ) in graph_credentials_inputs.items():
            providers = list(field_info.provider)
            cred_types = list(field_info.supported_types)

            field_schema: dict[str, Any] = {
                "credentials_provider": providers,
                "credentials_types": cred_types,
                "type": "object",
                "properties": {
                    "id": {"title": "Id", "type": "string"},
                    "title": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "title": "Title",
                    },
                    "provider": {
                        "title": "Provider",
                        "type": "string",
                        **(
                            {"enum": providers}
                            if len(providers) > 1
                            else {"const": providers[0]}
                        ),
                    },
                    "type": {
                        "title": "Type",
                        "type": "string",
                        **(
                            {"enum": cred_types}
                            if len(cred_types) > 1
                            else {"const": cred_types[0]}
                        ),
                    },
                },
                "required": ["id", "provider", "type"],
            }

            # Add a descriptive display title when URL-based discriminator values
            # are present (e.g. "mcp.sentry.dev" instead of just "Mcp")
            if (
                field_info.discriminator
                and not field_info.discriminator_mapping
                and field_info.discriminator_values
            ):
                hostnames = sorted(
                    parse_url(str(v)).netloc for v in field_info.discriminator_values
                )
                field_schema["display_name"] = ", ".join(hostnames)

            # Add other (optional) field info items
            field_schema.update(
                field_info.model_dump(
                    by_alias=True,
                    exclude_defaults=True,
                    exclude={"provider", "supported_types"},  # already included above
                )
            )
            if _refuses_platform_credentials(nodes_by_id, node_field_pairs):
                field_schema["refuses_platform_credentials"] = True

            # Ensure field schema is well-formed
            CredentialsMetaInput.validate_credentials_field_schema(
                field_schema, agg_field_key
            )

            properties[agg_field_key] = field_schema
            if is_required:
                required_fields.append(agg_field_key)

        return {
            "type": "object",
            "properties": properties,
            "required": required_fields,
        }

    def _warn_uncombined_credentials_inputs(
        self,
        graph_credentials_inputs: dict[
            str, tuple[CredentialsFieldInfo, set[tuple[str, str]], bool]
        ],
    ) -> None:
        """Warn if same-provider credentials inputs can't be combined (= bad UX).

        Inputs are grouped by provider, and each provider with more than one
        input is warned about once.
        """
        by_provider: defaultdict[
            frozenset, list[tuple[CredentialsFieldInfo, set[tuple[str, str]]]]
        ] = defaultdict(list)
        for field, keys, _ in graph_credentials_inputs.values():
            by_provider[field.provider].append((field, keys))

        for provider, fields in by_provider.items():
            if len(fields) < 2:
                continue
            if ProviderName.HTTP in provider:
                continue
            # MCP credentials are intentionally split by server URL
            if ProviderName.MCP in provider:
                continue

            # If this happens, that means a block implementation probably needs
            # to be updated.
            logger.warning(
                "Multiple combined credentials fields "
                f"for provider {provider} "
                f"on graph #{self.id} ({self.name}); "
                f"fields: {' <> '.join(str(field) for field, _ in fields)}; "
                f"keys: {' <> '.join(str(keys) for _, keys in fields)}."
            )

    def aggregate_credentials_inputs(
        self,
    ) -> dict[str, tuple[CredentialsFieldInfo, set[tuple[str, str]], bool]]:
        """
        Returns:
            dict[aggregated_field_key, tuple(
                CredentialsFieldInfo: A spec for one aggregated credentials field
                    (now includes discriminator_values from matching nodes)
                set[(node_id, field_name)]: Node credentials fields that are
                    compatible with this aggregated field spec
                bool: True if the field is required (any node has credentials_optional=False)
            )]
        """
        # First collect all credential field data with input defaults
        # Track (field_info, (node_id, field_name), is_required) for each credential field
        node_credential_data: list[tuple[CredentialsFieldInfo, tuple[str, str]]] = []
        node_required_map: dict[str, bool] = {}  # node_id -> is_required

        for graph in [self] + self.sub_graphs:
            memo = graph._shared_memo
            if memo is not None and memo.credentials_inputs is not None:
                credential_data, required_map = memo.credentials_inputs
            else:
                # A graph sharing this sub-graph is told what the walk raised;
                # the traceback is cleared because each raise appends a frame.
                if memo is not None and memo.credentials_inputs_error is not None:
                    raise memo.credentials_inputs_error.with_traceback(None)
                try:
                    credential_data, required_map = graph._own_credentials_inputs()
                except Exception as error:
                    if memo is not None:
                        memo.credentials_inputs_error = error
                    raise
                if memo is not None:
                    memo.credentials_inputs = (credential_data, required_map)
            node_credential_data.extend(credential_data)
            node_required_map.update(required_map)

        # Combine credential field info (this will merge discriminator_values automatically)
        combined = CredentialsFieldInfo.combine(*node_credential_data)

        # Add is_required flag to each aggregated field
        # A field is required if ANY node using it has credentials_optional=False
        return {
            key: (
                field_info,
                node_field_pairs,
                any(
                    node_required_map.get(node_id, True)
                    for node_id, _ in node_field_pairs
                ),
            )
            for key, (field_info, node_field_pairs) in combined.items()
        }

    @property
    def regular_credentials_inputs(
        self,
    ) -> dict[str, tuple[CredentialsFieldInfo, set[tuple[str, str]], bool]]:
        """Credentials that need explicit user mapping (CredentialsMetaInput fields)."""
        return {
            k: v
            for k, v in self.aggregate_credentials_inputs().items()
            if not v[0].is_auto_credential
        }

    def reassign_ids(
        self,
        user_id: str,
        reassign_graph_id: bool = False,
        new_graph_id: str | None = None,
    ) -> dict[str, str]:
        """
        Reassigns all IDs in the graph to new UUIDs.
        This method can be used before storing a new graph to the database.
        Returns each new node ID mapped to the node ID it replaced.
        With *reassign_graph_id*, the graph takes *new_graph_id* when given.
        """
        if reassign_graph_id:
            graph_id_map = {
                self.id: new_graph_id or str(uuid.uuid4()),
                **{sub_graph.id: str(uuid.uuid4()) for sub_graph in self.sub_graphs},
            }
        else:
            graph_id_map = {}

        replaced_node_ids = self._reassign_ids(self, user_id, graph_id_map)
        for sub_graph in self.sub_graphs:
            replaced_node_ids |= self._reassign_ids(sub_graph, user_id, graph_id_map)
        return replaced_node_ids

    @staticmethod
    def _reassign_ids(
        graph: BaseGraph,
        user_id: str,
        graph_id_map: dict[str, str],
    ) -> dict[str, str]:
        # Reassign Graph ID
        if graph.id in graph_id_map:
            graph.id = graph_id_map[graph.id]

        # Reassign Node IDs
        id_map = {node.id: str(uuid.uuid4()) for node in graph.nodes}
        for node in graph.nodes:
            node.id = id_map[node.id]

        # Reassign Link IDs
        for link in graph.links:
            if link.source_id in id_map:
                link.source_id = id_map[link.source_id]
            if link.sink_id in id_map:
                link.sink_id = id_map[link.sink_id]

        # Reassign User IDs for agent blocks
        for node in graph.nodes:
            if node.block_id != AgentExecutorBlock().id:
                continue
            node.input_default["user_id"] = user_id
            node.input_default.setdefault("inputs", {})
            if (
                graph_id := node.input_default.get("graph_id")
            ) and graph_id in graph_id_map:
                node.input_default["graph_id"] = graph_id_map[graph_id]

        return {new_id: old_id for old_id, new_id in id_map.items()}

    def clear_auto_credentials(
        self, keep_ids: Container[str] = frozenset()
    ) -> list[tuple[Node, str, Any]]:
        """
        Null every picked file (see `auto_credentials_refs`) whose embedded
        `_credentials_id` is not in `keep_ids`, in this graph and its sub-graphs,
        and return the cleared ones in the shape `auto_credentials_refs` uses.

        A save keeps the saving user's own (see `before_graph_activate`), and a
        read by someone who doesn't own the graph keeps none (see `get_graph`).
        Exports, forks and copies strip picked files in
        `NodeModel.stripped_for_export`. The whole field is nulled, not just the
        key, because a file object without a `_credentials_id` is rejected by
        the auto-credentials check in `_validate_graph`.
        """
        cleared = [
            (node, place, credentials_id)
            for node, place, credentials_id in self._picked_file_refs()
            if not (isinstance(credentials_id, str) and credentials_id in keep_ids)
        ]
        for node, place, _ in cleared:
            put_file(node, place, None)
        return [(node, ".".join(place), id) for node, place, id in cleared]

    def picked_sign_ins(self) -> set[str]:
        """The sign-ins the files picked in it were picked with."""
        return {id for _, _, id in self.auto_credentials_refs() if isinstance(id, str)}

    def auto_credentials_refs(self) -> list[tuple[Node, str, Any]]:
        """Files picked into auto-credentials inputs (e.g. a GoogleDriveFile), in
        this graph and its sub-graphs, as (node, input name, embedded
        `_credentials_id`), one handed to another workflow as `inputs.<name>`.
        Other inputs are left alone even when they happen to hold a
        `_credentials_id` key."""
        return [(node, ".".join(p), id) for node, p, id in self._picked_file_refs()]

    def _picked_file_refs(self) -> list[tuple[Node, FilePlace, Any]]:
        return [
            (node, place, file["_credentials_id"])
            for graph in (self, *self.sub_graphs)
            for node in graph.nodes
            for place, file in picked_files(node).items()
        ]

    def validate_graph(
        self,
        for_run: bool = False,
        nodes_input_masks: Optional["NodesInputMasks"] = None,
    ):
        """
        Validate graph structure and raise `ValueError` on issues.
        For structured error reporting, use `validate_graph_get_errors`.
        """
        self._validate_graph(self, for_run, nodes_input_masks)
        for sub_graph in self.sub_graphs:
            self._validate_graph(sub_graph, for_run, nodes_input_masks)
        if cycle_errors := self._sub_workflow_cycle_errors():
            raise GraphValidationError(
                SUB_WORKFLOW_RUNS_ITSELF, node_errors=cycle_errors
            )

    @staticmethod
    def _validate_graph(
        graph: BaseGraph,
        for_run: bool = False,
        nodes_input_masks: Optional["NodesInputMasks"] = None,
    ) -> None:
        errors = GraphModel._validate_graph_get_errors(
            graph, for_run, nodes_input_masks
        )
        if errors:
            raise GraphValidationError(
                _describe_node_errors(graph, errors), node_errors=errors
            )

    def validate_graph_get_errors(
        self,
        for_run: bool = False,
        nodes_input_masks: Optional["NodesInputMasks"] = None,
    ) -> dict[str, dict[str, str]]:
        """
        Validate graph and return structured errors per node.

        Returns: dict[node_id, dict[field_name, error_message]]
        """
        errors = {
            **self._validate_graph_get_errors(self, for_run, nodes_input_masks),
            **{
                node_id: error
                for sub_graph in self.sub_graphs
                for node_id, error in self._validate_graph_get_errors(
                    sub_graph, for_run, nodes_input_masks
                ).items()
            },
        }
        for node_id, cycle_error in self._sub_workflow_cycle_errors().items():
            errors[node_id] = {**errors.get(node_id, {}), **cycle_error}
        return errors

    def _sub_workflow_cycle_errors(self) -> dict[str, dict[str, str]]:
        """Sub-workflow nodes that would start a workflow already running in
        their chain, so that it starts itself again without end.

        Chains follow the version each node names, through this graph and the
        sub-graphs it was saved or loaded with. A version not among them is
        checked when its run starts (see `backend.executor.nesting`).
        """
        agent_block_id = AgentExecutorBlock().id
        calls: dict[tuple[str, int], list[tuple[str, str, Any]]] = {
            (graph.id, graph.version): [
                (node.id, target, node.input_default.get("graph_version"))
                for node in graph.nodes
                if node.block_id == agent_block_id
                and isinstance(target := node.input_default.get("graph_id"), str)
                and target
            ]
            for graph in (*self.sub_graphs, self)
        }
        above = _workflows_above(calls, (self.id, self.version))
        return {
            node_id: {"graph_id": SUB_WORKFLOW_RUNS_ITSELF}
            for graph_key, node_calls in calls.items()
            for node_id, target, _ in node_calls
            if target in above.get(graph_key, set())
        }

    @staticmethod
    def _validate_graph_get_errors(
        graph: BaseGraph,
        for_run: bool = False,
        nodes_input_masks: Optional["NodesInputMasks"] = None,
    ) -> dict[str, dict[str, str]]:
        """
        Validate graph and return structured errors per node.

        Returns: dict[node_id, dict[field_name, error_message]]
        """
        # First, check for structural issues with the graph
        try:
            GraphModel._validate_graph_structure(graph)
        except ValueError:
            # If structural validation fails, we can't provide per-node errors
            # so we re-raise as is
            raise

        # Collect errors per node
        node_errors: dict[str, dict[str, str]] = defaultdict(dict)

        # Validate tool orchestrator nodes
        nodes_block = {
            node.id: block
            for node in graph.nodes
            if (block := get_block_definition(node.block_id)) is not None
        }

        input_links: dict[str, list[Link]] = defaultdict(list)

        for link in graph.links:
            input_links[link.sink_id].append(link)

        # Nodes: required fields are filled or connected and dependencies are satisfied
        for node in graph.nodes:
            if (block := nodes_block.get(node.id)) is None:
                # For invalid blocks, we still raise immediately as this is a structural issue
                raise ValueError(f"Invalid block {node.block_id} for node #{node.id}")

            if block.disabled:
                raise BlockDisabledError(
                    block.disabled_message(), block_id=node.block_id
                )

            node_input_mask = (
                nodes_input_masks.get(node.id, {}) if nodes_input_masks else {}
            )
            provided_inputs = set(
                [
                    sanitize_pin_name(name)
                    for name, value in node.input_default.items()
                    if not _is_blank_io_name(block, name, value)
                ]
                + [
                    sanitize_pin_name(link.sink_name)
                    for link in input_links.get(node.id, [])
                ]
                + ([name for name in node_input_mask] if node_input_mask else [])
            )
            if block.block_type == BlockType.MCP_TOOL:
                provided_inputs |= _linked_tool_arguments(
                    node, input_links.get(node.id, [])
                )
            InputSchema = block.input_schema

            for name in (required_fields := InputSchema.get_required_fields()):
                if (
                    name not in provided_inputs
                    # Checking availability of credentials is done by ExecutionManager
                    and name not in InputSchema.get_credentials_fields()
                    # Validate only I/O nodes, or validate everything when executing
                    and (
                        for_run
                        or block.block_type
                        in [
                            BlockType.INPUT,
                            BlockType.OUTPUT,
                            BlockType.AGENT,
                        ]
                    )
                ):
                    node_errors[node.id][name] = "This field is required"

                if (
                    block.block_type == BlockType.INPUT
                    and (input_key := node.input_default.get("name"))
                    and is_credentials_field_name(input_key)
                ):
                    node_errors[node.id]["name"] = (
                        f"'{input_key}' is a reserved input name: "
                        "'credentials' and `*_credentials` are reserved"
                    )

            # Check custom block-level validation (e.g., MCP dynamic tool arguments).
            # Blocks can override get_missing_input to report additional missing fields
            # beyond the standard top-level required fields.
            if for_run:
                credential_fields = InputSchema.get_credentials_fields()
                custom_missing = InputSchema.get_missing_input(node.input_default)
                for field_name in custom_missing:
                    if (
                        field_name not in provided_inputs
                        and field_name not in credential_fields
                    ):
                        node_errors[node.id][field_name] = "This field is required"

                # Validate field-level JSON-schema bound constraints
                # (minimum/maximum/exclusiveMinimum/exclusiveMaximum and
                # minLength/maxLength/minItems/maxItems — i.e. the keywords
                # ``get_field_errors`` surfaces, see ``_INLINE_FIELD_ERROR_KEYWORDS``)
                # so violations surface inline on the offending field via the
                # same ``node_errors`` path used by structural checks. Skip
                # fields whose value comes from an upstream link — the runtime
                # value is unknown here, and the saved ``input_default`` for a
                # linked field may be a placeholder.
                linked_field_names = {
                    sanitize_pin_name(link.sink_name)
                    for link in input_links.get(node.id, [])
                }
                field_data = {
                    k: v
                    for k, v in {**node.input_default, **node_input_mask}.items()
                    if sanitize_pin_name(k) not in linked_field_names
                }
                for field_name, message in InputSchema.get_field_errors(
                    field_data
                ).items():
                    if field_name not in node_errors[node.id]:
                        node_errors[node.id][field_name] = message

            # Get input schema properties and check dependencies
            input_fields = InputSchema.model_fields

            def has_value(node: Node, name: str):
                return (
                    (
                        name in node.input_default
                        and node.input_default[name] is not None
                        and str(node.input_default[name]).strip() != ""
                    )
                    or (name in input_fields and input_fields[name].default is not None)
                    or (
                        name in node_input_mask
                        and node_input_mask[name] is not None
                        and str(node_input_mask[name]).strip() != ""
                    )
                )

            # Validate auto-credentials fields (e.g. GoogleDriveFileField).
            # Blocks with auto-credentials fields expect an *object* whose
            # embedded `_credentials_id` carries the user's credential at
            # run time — that field is only populated by a provider-specific
            # picker (e.g. the Google Drive picker for google-drive-picker
            # format). Hardcoding a bare ID or a partial object into
            # `input_default` produces an agent that either fails save-time
            # schema validation (bare string rejected by pydantic) or passes
            # it but crashes at execution time because
            # `_acquire_auto_credentials` has no `_credentials_id` to resolve.
            # Catch the anti-pattern for any auto-credentials field; tailor
            # the remediation text to whichever format is declared so that
            # future auto-credentials pickers don't inherit a stale hint.
            for kwarg_name, info in InputSchema.get_auto_credentials_fields().items():
                field_name = info["field_name"]
                field_schema = InputSchema.get_field_schema(field_name)

                # An upstream link will supply the value at run time — fine.
                has_incoming = any(
                    sanitize_pin_name(link.sink_name) == sanitize_pin_name(field_name)
                    for link in input_links.get(node.id, [])
                )
                if has_incoming:
                    continue

                value = node.input_default.get(field_name)
                if value is None or value == "":
                    # Nothing set and nothing linked. Existing required-field
                    # check above already handles the "required but missing"
                    # case; we don't double-report here.
                    continue

                picker_format = field_schema.get("format")
                if picker_format == "google-drive-picker":
                    remediation = (
                        f"Add an AgentGoogleDriveFileInputBlock node to the "
                        f"workflow and link its 'result' output to "
                        f"{field_name!r} instead. That block renders a "
                        f"Google Drive picker at run time so whoever runs "
                        f"the workflow supplies their own credentials via the "
                        f"picked file."
                    )
                else:
                    # Generic fallback for any future auto-credentials format
                    # we haven't written specific guidance for yet.
                    remediation = (
                        f"This field expects a picker-populated object "
                        f"containing a '_credentials_id'. Wire the matching "
                        f"input block for this provider into {field_name!r} "
                        f"so whoever runs the workflow supplies their own "
                        f"credentials at run time."
                    )

                if isinstance(value, str):
                    node_errors[node.id][field_name] = (
                        f"{field_name!r} was set to a bare string ID. This "
                        f"field expects an object carrying the user's "
                        f"credentials; a hardcoded ID can't authenticate. "
                        f"{remediation}"
                    )
                    continue

                if isinstance(value, dict) and not value.get("_credentials_id"):
                    node_errors[node.id][field_name] = (
                        f"{field_name!r} is hardcoded without credentials "
                        f"(no '_credentials_id'). This field needs the "
                        f"user's OAuth credential, which is only populated "
                        f"by the picker. {remediation}"
                    )
                    continue

                # Catch-all: any other type (int, bool, list, ...) falls
                # through both isinstance checks today and reaches
                # `_acquire_auto_credentials` at execute time, where
                # ``.get("_credentials_id")`` on a non-dict raises
                # AttributeError. Surface a clean error here instead.
                if not isinstance(value, (str, dict)):
                    node_errors[node.id][field_name] = (
                        f"{field_name!r} is set to a {type(value).__name__} "
                        f"value ({value!r}). This field expects an object "
                        f"carrying the user's credentials. {remediation}"
                    )
                    continue

            # Validate dependencies between fields
            for field_name in input_fields.keys():
                field_json_schema = InputSchema.get_field_schema(field_name)

                dependencies: list[str] = []

                # Check regular field dependencies (only pre graph execution)
                if for_run:
                    dependencies.extend(field_json_schema.get("depends_on", []))

                field_is_required = field_name in required_fields

                # Require presence of credentials discriminator.
                # The `discriminator` is either the name of a sibling field (str),
                # or an object that discriminates between possible types for this field:
                # {"propertyName": prop_name, "mapping": {prop_value: sub_schema}}
                #
                # Skipped only when both the credentials field and the
                # discriminator are optional, which is exactly the shape of a
                # node saved before the discriminator was added: it carries a
                # credential and no discriminator value. Erroring on it made
                # every such graph unsaveable, unrunnable and unimportable —
                # naming a field their exported JSON does not contain — while
                # the block itself already defines what "unset" means.
                #
                # `has_value` treats any field with a schema default as set
                # (a required field's default is `PydanticUndefined`, which is
                # not None), so in practice this check only ever fires for a
                # discriminator declared `default=None`. The kept branch is
                # therefore defensive: a *required* credential whose provider
                # cannot be determined is unresolvable, and no block declares
                # that shape today.
                if (
                    (discriminator := field_json_schema.get("discriminator"))
                    and isinstance(discriminator, str)
                    and (field_is_required or discriminator in required_fields)
                ):
                    dependencies.append(discriminator)

                if not dependencies:
                    continue

                field_has_value = has_value(node, field_name)
                # Check for missing dependencies when dependent field is present
                missing_deps = [dep for dep in dependencies if not has_value(node, dep)]
                if missing_deps and (field_has_value or field_is_required):
                    node_errors[node.id][
                        field_name
                    ] = f"Requires {', '.join(missing_deps)} to be set"

        return node_errors

    @staticmethod
    def _validate_graph_structure(graph: BaseGraph):
        """Validate graph structure (links, connections, etc.)"""
        node_map = {v.id: v for v in graph.nodes}

        def is_static_output_block(nid: str) -> bool:
            return node_map[nid].block.static_output

        # Links: links are connected and the connected pin data type are compatible.
        for link in graph.links:
            source = (link.source_id, link.source_name)
            sink = (link.sink_id, link.sink_name)
            prefix = f"Link {source} <-> {sink}"

            for i, (node_id, name) in enumerate([source, sink]):
                node = node_map.get(node_id)
                if not node:
                    raise ValueError(
                        f"{prefix}, {node_id} is invalid node id, available nodes: {node_map.keys()}"
                    )

                block = get_block_definition(node.block_id)
                if not block:
                    blocks = {v().id: v().name for v in get_blocks().values()}
                    raise ValueError(
                        f"{prefix}, {node.block_id} is invalid block id, available blocks: {blocks}"
                    )

                sanitized_name = sanitize_pin_name(name)
                vals = node.input_default
                tool_arguments: dict[str, Any] = {}
                if i == 0:
                    fields = (
                        block.output_schema.get_fields()
                        if block.block_type not in [BlockType.AGENT]
                        else vals.get("output_schema", {}).get("properties", {}).keys()
                    )
                else:
                    fields = (
                        block.input_schema.get_fields()
                        if block.block_type not in [BlockType.AGENT]
                        else vals.get("input_schema", {}).get("properties", {}).keys()
                    )
                    if block.block_type == BlockType.MCP_TOOL:
                        # Tool arguments: the executor folds them into tool_arguments.
                        properties = _tool_properties(vals)
                        if properties is None:
                            raise ValueError(
                                f"{prefix}, tool_input_schema is not an object"
                            )
                        # Looked up, not merged into `fields`: a copy per link
                        # would cost links x arguments.
                        tool_arguments = properties
                if (
                    sanitized_name not in fields
                    and sanitized_name not in tool_arguments
                    and not is_tool_pin(name)
                ):
                    if tool_arguments:
                        fields = {*fields, *tool_arguments}
                    fields_msg = f"Allowed fields: {fields}"
                    raise ValueError(f"{prefix}, `{name}` invalid, {fields_msg}")

            if is_static_output_block(link.source_id):
                link.is_static = True  # Each value block output should be static.

    @classmethod
    def from_db(  # type: ignore[reportIncompatibleMethodOverride]
        cls,
        graph: AgentGraph,
        for_export: bool = False,
        sub_graphs: list[AgentGraph] | None = None,
    ) -> Self:
        return cls(
            id=graph.id,
            user_id=graph.userId if not for_export else "",
            owner_type=graph.ownerType,
            created_by_user_id=graph.createdByUserId if not for_export else None,
            version=graph.version,
            forked_from_id=graph.forkedFromId,
            forked_from_version=graph.forkedFromVersion,
            created_at=graph.createdAt,
            is_active=graph.isActive,
            name=graph.name or "",
            description=graph.description or "",
            instructions=graph.instructions,
            recommended_schedule_cron=graph.recommendedScheduleCron,
            organization_id=graph.organizationId if not for_export else None,
            team_id=graph.teamId if not for_export else None,
            nodes=[NodeModel.from_db(node, for_export) for node in graph.Nodes or []],
            links=dedupe_links(
                Link.from_db(link)
                for node in graph.Nodes or []
                for link in (node.Input or []) + (node.Output or [])
            ),
            sub_graphs=[
                GraphModel.from_db(sub_graph, for_export)
                for sub_graph in sub_graphs or []
            ],
        )

    def hide_nodes(self) -> "GraphModelWithoutNodes":
        """
        Returns a copy of the `GraphModel` with nodes, links, and sub-graphs hidden
        (excluded from serialization). They are still present in the model instance
        so all computed fields (e.g. `credentials_input_schema`) still work.
        """
        return GraphModelWithoutNodes.model_validate(self, from_attributes=True)

    def owned_as(self, saved: GraphMeta) -> Self:
        """This graph with the owner and place *saved*, its stored version,
        has. A graph built from a request only knows who sent it; who owns it
        and where it lives are decided as it is saved."""
        return self.model_copy(
            update={
                "user_id": saved.user_id,
                "owner_type": saved.owner_type,
                "created_by_user_id": saved.created_by_user_id,
                "created_at": saved.created_at,
                "organization_id": saved.organization_id,
                "team_id": saved.team_id,
            }
        )

    def shared_copy(
        self,
        stripped_sub_graphs: dict[int, BaseGraph] | None = None,
        *,
        keep_picked_files: bool = False,
    ) -> Self:
        """A copy safe to show someone who doesn't own this graph.

        Every node, sub-graphs' included, is stripped the way an export strips
        it (`stripped_for_export`), and the owner's identity is blanked, as
        `from_db(..., for_export=True)` does. It works on an already-loaded
        model, so a route can decide by ownership once it knows the owner.
        Internal callers that act on the owner's behalf (presets, triggers, the
        executor) keep reading the full graph. Copies of several graphs that
        share sub-graph models pass one *stripped_sub_graphs* to strip each once.
        *keep_picked_files* is for a graph that was read for this very reader, which
        has only the files they may see (`get_graph`).
        """
        return self.model_copy(
            update={
                "user_id": "",
                "created_by_user_id": None,
                "organization_id": None,
                "team_id": None,
                "nodes": [
                    node.stripped_for_export(keep_picked_files=keep_picked_files)
                    for node in self.nodes
                ],
                # Sub-graphs serialize without their owner's ids only because
                # they are typed `BaseGraph`, which has no such fields.
                "sub_graphs": [
                    _stripped_sub_graph(
                        sub_graph, stripped_sub_graphs, keep_picked_files
                    )
                    for sub_graph in self.sub_graphs
                ],
            }
        )


def _stripped_sub_graph(
    sub_graph: BaseGraph,
    stripped_sub_graphs: dict[int, BaseGraph] | None,
    keep_picked_files: bool,
) -> BaseGraph:
    """*sub_graph* as a reader who owns none of it sees it, reusing the copy
    made for it in *stripped_sub_graphs*. That mapping is keyed by `id()`, so it
    must not outlive the models it was built from, or a later object reusing an
    address would be served the wrong copy; one read's scope is the intent.
    """
    if stripped_sub_graphs is not None and (
        copy := stripped_sub_graphs.get(id(sub_graph))
    ):
        return copy
    copy = sub_graph.model_copy(
        update={
            "nodes": [
                node.stripped_for_export(keep_picked_files=keep_picked_files)
                for node in sub_graph.nodes
            ]
        }
    )
    shared = sub_graph._shared_memo is not None
    # The memo describes the unstripped nodes, so the copy starts its own.
    copy._shared_memo = _SharedSubGraphMemo() if shared else None
    if stripped_sub_graphs is not None and shared:
        stripped_sub_graphs[id(sub_graph)] = copy
    return copy


def _describe_node_errors(
    graph: BaseGraph, node_errors: Mapping[str, Mapping[str, str]]
) -> str:
    """The first problem in the builder's words, e.g. "Agent Output › Name:
    This field is required", and how many more there are."""
    nodes = {node.id: node for node in graph.nodes}
    problems = [
        f"{_node_title(nodes[node_id])} › {_field_title(nodes[node_id], field)}: "
        f"{error}"
        for node_id, field_errors in node_errors.items()
        for field, error in field_errors.items()
    ]
    if len(problems) > 1:
        return f"{problems[0]} (and {len(problems) - 1} more)"
    return problems[0]


def _workflows_above(
    calls: Mapping[tuple[str, int], Sequence[tuple[str, str, Any]]],
    top: tuple[str, int],
) -> dict[tuple[str, int], set[str]]:
    """For each (graph id, version) a run of `top` reaches, the ids of the
    graphs some chain from `top` runs on the way to it, its own included.
    `calls` holds each graph's (node id, graph id, version) sub-workflow
    calls; a call to a version not in it, or to a version that is not a
    number, reaches nothing further."""
    callees = {
        caller: {
            (graph_id, version)
            for _, graph_id, version in node_calls
            if isinstance(version, int) and (graph_id, version) in calls
        }
        for caller, node_calls in calls.items()
    }
    reached = _reachable(callees, top)
    callers: dict[tuple[str, int], set[tuple[str, int]]] = defaultdict(set)
    for caller in reached:
        for callee in callees[caller]:
            callers[callee].add(caller)
    return {
        graph: {graph_id for graph_id, _ in _reachable(callers, graph)}
        for graph in reached
    }


def _reachable(
    edges: Mapping[tuple[str, int], Collection[tuple[str, int]]],
    start: tuple[str, int],
) -> set[tuple[str, int]]:
    seen = {start}
    pending = [start]
    while pending:
        for follower in edges.get(pending.pop(), ()):
            if follower not in seen:
                seen.add(follower)
                pending.append(follower)
    return seen


def _is_blank_io_name(block: "AnyBlockSchema", field: str, value: Any) -> bool:
    """An input or output named "" has no name, and the graph's interface needs
    one; one wired in from a link still counts."""
    return (
        field == "name"
        and block.block_type in (BlockType.INPUT, BlockType.OUTPUT)
        and not str(value or "").strip()
    )


def _linked_tool_arguments(node: Node, links: list[Link]) -> set[str]:
    """The MCP tool arguments that `tool_arguments_#_<argument>` links feed. A
    tool that declares its own `tool_arguments` takes them there, as one value."""
    if "tool_arguments" in (_tool_properties(node.input_default) or {}):
        return set()
    prefix = f"tool_arguments{DICT_SPLIT}"
    return {
        sanitize_pin_name(link.sink_name.removeprefix(prefix))
        for link in links
        if link.sink_name.startswith(prefix)
    }


def _tool_properties(node_input: BlockInput) -> dict[str, Any] | None:
    """An MCP tool node's argument schemas, or None if its schema is malformed."""
    schema = node_input.get("tool_input_schema") or {}
    properties = schema.get("properties") or {} if isinstance(schema, dict) else None
    return properties if isinstance(properties, dict) else None


def _node_title(node: Node) -> str:
    if customized_name := node.metadata.get("customized_name"):
        return str(customized_name)
    return split_camelcase(node.block.name.removesuffix("Block"))


def _field_title(node: Node, field: str) -> str:
    properties = node.block.input_schema.jsonschema().get("properties", {})
    return properties.get(field, {}).get("title") or field


class GraphModelWithoutNodes(GraphModel):
    """
    GraphModel variant that excludes nodes, links, and sub-graphs from serialization.

    Used in contexts like the store where exposing internal graph structure
    is not desired. Inherits all computed fields from GraphModel but marks
    nodes and links as excluded from JSON output.
    """

    nodes: list[NodeModel] = Field(default_factory=list, exclude=True)
    links: list[Link] = Field(default_factory=list, exclude=True)

    sub_graphs: list[BaseGraph] = Field(default_factory=list, exclude=True)


# --------------------- CRUD functions --------------------- #


async def get_node(node_id: str) -> NodeModel:
    """⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints."""
    node = await AgentNode.prisma().find_unique_or_raise(
        where={"id": node_id},
        include=AGENT_NODE_INCLUDE,
    )
    return NodeModel.from_db(node)


async def set_node_webhook(node_id: str, webhook_id: str | None) -> NodeModel:
    """⚠️ No `user_id` check: DO NOT USE without check in user-facing endpoints."""
    node = await AgentNode.prisma().update(
        where={"id": node_id},
        data=(
            {"Webhook": {"connect": {"id": webhook_id}}}
            if webhook_id
            else {"Webhook": {"disconnect": True}}
        ),
        include=AGENT_NODE_INCLUDE,
    )
    if not node:
        raise ValueError(f"Node #{node_id} not found")
    return NodeModel.from_db(node)


async def list_graphs_paginated(
    user_id: str,
    page: int = 1,
    page_size: int = 25,
    filter_by: Literal["active"] | None = "active",
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> tuple[list[GraphMeta], Pagination]:
    """
    Retrieves paginated graph metadata objects.

    Args:
        user_id: The ID of the user that owns the graphs.
        page: Page number (1-based).
        page_size: Number of graphs per page.
        filter_by: An optional filter to either select graphs.
        organization_id: Active org from a membership-verified
            RequestContext. When set, org/team visibility rules apply
            (own + org-home + member-team graphs); when None, plain
            personal ownership.

    Returns:
        list[GraphMeta]: List of graph info objects.
        Pagination: Pagination information.
    """
    if organization_id is not None:
        team_ids = await get_user_team_ids(user_id, organization_id)
        where_clause = cast(
            AgentGraphWhereInput,
            visibility_filter(
                user_id,
                organization_id,
                team_ids,
                team_id_restriction=team_id_restriction,
            ),
        )
    else:
        where_clause: AgentGraphWhereInput = {"userId": user_id}

    if filter_by == "active":
        where_clause["isActive"] = True

    offset = (page - 1) * page_size
    total_count, graphs = await asyncio.gather(
        AgentGraph.prisma().count(where=where_clause),
        AgentGraph.prisma().find_many(
            where=where_clause,
            distinct=["id"],
            order={"version": "desc"},
            skip=offset,
            take=page_size,
        ),
    )
    total_pages = (total_count + page_size - 1) // page_size

    graph_models = [GraphMeta.from_db(graph) for graph in graphs]

    return graph_models, Pagination(
        total_items=total_count,
        total_pages=total_pages,
        current_page=page,
        page_size=page_size,
    )


async def get_graph_metadata(
    graph_id: str, version: int | None = None
) -> GraphMeta | None:
    where_clause: AgentGraphWhereInput = {
        "id": graph_id,
    }

    if version is not None:
        where_clause["version"] = version

    graph = await AgentGraph.prisma().find_first(
        where=where_clause,
        order=_active_else_newest_order(version),
    )

    if not graph:
        return None

    return GraphMeta.from_db(graph)


async def owned_graph_exists_exact_scope(
    graph_id: str,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> bool:
    graph = await AgentGraph.prisma().find_first(
        where={
            "id": graph_id,
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
        }
    )
    return graph is not None


async def get_copied_graph_ids(graph_ids: list[str]) -> list[str]:
    """The ids in ``graph_ids`` with any version copied from another graph."""
    # A version saved in the builder drops ``forkedFromId``, so the latest
    # version alone can't tell a copy from an original.
    copies = await AgentGraph.prisma().find_many(
        where={"id": {"in": graph_ids}, "forkedFromId": {"not": None}},
        distinct=["id"],
    )
    return [copy.id for copy in copies]


async def get_graph(
    graph_id: str,
    version: int | None,
    user_id: str | None,
    *,
    for_export: bool = False,
    include_subgraphs: bool = False,
    skip_access_check: bool = False,
    team_id: str | None = None,
    organization_id: str | None = None,
    caller_team_ids: list[str] | None = None,
) -> GraphModel | None:
    """
    Retrieves a graph from the DB.
    Defaults to the version with `is_active` if `version` is not passed, or
    the newest version if none is active. A non-owner reading through their
    library gets the newest submitted version in their library instead.

    Access: the caller owns it, or has that exact version in their library
    AND that version was submitted to the marketplace. Neither half of the
    latter suffices alone.

    With ``organization_id`` (from a membership-verified RequestContext),
    org/team visibility rules apply — a member can open any graph the
    list endpoints show them (own + org-home + member-team graphs).
    ``caller_team_ids``: the caller's teams there (`get_user_team_ids`), read
    earlier in the same request, which then stand for the caller's teams as
    of that read; read here otherwise. Pass them only where that can't let a
    change slip by: while the request holds its scope's shared live-tenancy
    locks (`backend.data.tenancy`), which every team membership change waits
    for, so none committed since; or in a view, which writes nothing, so a
    change committed since shows in the request's next read, as with a view
    whose scope's locks were let go after its check. Never for a read a write
    acts on without those locks held.

    ``skip_access_check=True`` is for callers that authorized the read
    themselves: the executor, and the marketplace install/download paths,
    which validate the StoreListingVersion instead.

    See also: `get_graph_as_admin()`, which bypasses this check entirely for
    admin-only routes.

    Returns `None` if the record is not found or not accessible.
    """
    graph = None
    team_ids: list[str] = []

    # Only search graph directly on owned graph (or access check is skipped)
    if skip_access_check or user_id is not None or team_id is not None:
        graph_where_clause: AgentGraphWhereInput = {
            "id": graph_id,
        }
        if version is not None:
            graph_where_clause["version"] = version
        # Scope to the caller's identity. teamId is a separate FK and only
        # adds to the predicate when set.
        if not skip_access_check:
            if organization_id is not None and user_id is not None:
                team_ids = (
                    await get_user_team_ids(user_id, organization_id)
                    if caller_team_ids is None
                    else caller_team_ids
                )
                graph_where_clause["AND"] = [
                    cast(
                        AgentGraphWhereInput,
                        visibility_filter(
                            user_id,
                            organization_id,
                            team_ids,
                            team_id_restriction=team_id,
                        ),
                    )
                ]
            elif user_id is not None:
                graph_where_clause["userId"] = user_id
            if team_id is not None:
                graph_where_clause["teamId"] = team_id

        graph = await AgentGraph.prisma().find_first(
            where=graph_where_clause,
            include=AGENT_GRAPH_INCLUDE,
            order=_active_else_newest_order(version),
        )

    # The only non-owner path. A store listing on its own must not grant
    # access, so there is deliberately no marketplace lookup beside this one.
    # validate_graph_execution_permissions() reuses this same filter, so
    # execute can never be looser than read. See the invariant note there.
    if graph is None and user_id is not None and not skip_access_check:
        library_agent = await LibraryAgent.prisma().find_first(
            where=graph_in_library_filter(
                user_id,
                graph_id,
                version,
                organization_id=organization_id,
                team_ids=team_ids if organization_id is not None else [],
                team_id_restriction=team_id,
                personal_organization_ids=(
                    await personal_org_ids(user_id) if organization_id is None else None
                ),
            ),
            include={"AgentGraph": {"include": AGENT_GRAPH_INCLUDE}},
            order={"agentGraphVersion": "desc"},
        )
        if library_agent and library_agent.AgentGraph:
            graph = library_agent.AgentGraph
        # The caller's own workflow is found only in its own org, library included.
        if (
            graph is not None
            and organization_id is not None
            and graph.userId == user_id
            and graph.organizationId != organization_id
        ):
            graph = None

    # Fall back to a team grant (share-with-team): pinned grants open exactly
    # the pinned version; followLatest grants open the current active version.
    if graph is None and user_id is not None:
        grants = await resolve_graph_grants(
            user_id,
            graph_id,
            capability=GrantCapability.VIEW,
            organization_id=organization_id,
            team_id_restriction=team_id,
        )
        if version is not None:
            grants = [grant for grant in grants if grant_covers_version(grant, version)]
        for grant in grants:
            # Constrain to the grant's org: a followLatest grant must not
            # follow a graph that has since moved to a different organization.
            grant_where: AgentGraphWhereInput = {
                "id": graph_id,
                "organizationId": grant.organizationId,
            }
            if grant.followLatest:
                grant_where["isActive"] = True
            else:
                grant_where["version"] = grant.agentGraphVersion
            candidate = await AgentGraph.prisma().find_first(
                where=grant_where,
                include=AGENT_GRAPH_INCLUDE,
                order={"version": "desc"},
            )
            if candidate is not None and version in (None, candidate.version):
                graph = candidate
                break

    if graph is None:
        return None

    if include_subgraphs or for_export:
        sub_graphs = await get_sub_graphs(graph)
        graph_model = GraphModel.from_db(
            graph=graph,
            sub_graphs=sub_graphs,
            for_export=for_export,
        )
    else:
        graph_model = GraphModel.from_db(graph, for_export)

    if user_id is not None and not skip_access_check and graph.userId != user_id:
        # The files picked in a workflow, and the credentials embedded in them, are
        # for its owner and whoever may use the sign-in they were picked with, not for
        # whoever saved the version: a save keeps files its saver isn't shown.
        # Marketplace readers and other teammates pick their own.
        # A failed check fails the read: the builder saves back what it was given.
        graph_model.clear_auto_credentials(
            keep_ids=await usable_sign_ins(
                user_id, organization_id, graph_model.picked_sign_ins()
            )
        )
    return graph_model


# PENDING is included so admin review can open a not-yet-approved submission
# from the reviewer's library. A deleted listing still counts as once-submitted.
SUBMITTED_TO_MARKETPLACE: Final = (
    SubmissionStatus.PENDING,
    SubmissionStatus.APPROVED,
    SubmissionStatus.REJECTED,
)
_SUBMITTED_STATUSES: Final = list(SUBMITTED_TO_MARKETPLACE)


def graph_in_library_filter(
    user_id: str,
    graph_id: str,
    version: int | None,
    *,
    organization_id: str | None = None,
    team_ids: list[str] | None = None,
    team_id_restriction: str | None = None,
    personal_organization_ids: list[str] | None = None,
) -> LibraryAgentWhereInput:
    """Non-owner read access: version in the user's library AND submitted.

    Theirs is also any entry a team of theirs owns, such as the one it keeps for a
    marketplace workflow its experts have. Their membership is part of the query: a
    caller that names a team hasn't always checked it.

    With no ``organization_id``, the entry must be in one of
    ``personal_organization_ids``: every entry carries an organization, and a
    caller naming none reaches the person's personal one, where their entries
    from before organizations are.

    One joined query, not two: `AgentGraph` here is the exact `(id, version)`
    pair, so separate queries could match the library row and the submission
    on different versions when `version is None`.
    """
    where: LibraryAgentWhereInput = {
        "OR": [{"userId": user_id}, _entry_of_a_team_of_theirs(user_id)],
        "agentGraphId": graph_id,
        # Archiving hides an agent, it does not revoke it; isDeleted is the
        # membership signal.
        "isDeleted": False,
        "AgentGraph": {
            "is": {
                "StoreListingVersions": {
                    # agentGraphId is redundant -- the relation already pins
                    # (id, version) -- but it gives the subquery an indexed
                    # predicate instead of a scan over every listing version.
                    "some": {
                        "agentGraphId": graph_id,
                        "submissionStatus": {"in": _SUBMITTED_STATUSES},
                    }
                }
            }
        },
    }
    if version is not None:
        where["agentGraphVersion"] = version
    if organization_id is not None:
        where["AND"] = [
            cast(
                LibraryAgentWhereInput,
                visibility_filter(
                    user_id,
                    organization_id,
                    team_ids or [],
                    team_id_restriction=team_id_restriction,
                ),
            )
        ]
    else:
        where["organizationId"] = {"in": personal_organization_ids or []}
    return where


def _entry_of_a_team_of_theirs(user_id: str) -> LibraryAgentWhereInput:
    return {
        "userId": None,
        "ownerType": OwnerType.TEAM,
        "Team": {
            "is": {
                "archivedAt": None,
                "Members": {
                    "some": {"userId": user_id, "status": OrgMemberStatus.ACTIVE}
                },
                "Org": {
                    "is": {
                        "deletedAt": None,
                        "Members": {
                            "some": {
                                "userId": user_id,
                                "status": OrgMemberStatus.ACTIVE,
                            }
                        },
                    }
                },
            }
        },
    }


async def get_store_listed_graphs(graph_ids: list[str]) -> dict[str, GraphModel]:
    """Batch-fetch multiple store-listed graphs by their IDs.

    The APPROVED-listing filter below *is* the authorization: an approved
    listing is public, so no per-caller permission check is applied.

    Args:
        graph_ids: List of graph IDs to fetch

    Returns:
        Dict mapping graph_id to GraphModel for graphs with approved store listings
    """
    if not graph_ids:
        return {}

    store_listings = await StoreListingVersion.prisma().find_many(
        where={
            "agentGraphId": {"in": list(graph_ids)},
            "submissionStatus": SubmissionStatus.APPROVED,
            "isDeleted": False,
            "isAvailable": True,
            "StoreListing": {"is": {"isDeleted": False}},
        },
        include={"AgentGraph": {"include": AGENT_GRAPH_INCLUDE}},
        distinct=["agentGraphId"],
        order={"agentGraphVersion": "desc"},
    )

    graphs = {
        listing.agentGraphId: GraphModel.from_db(listing.AgentGraph)
        for listing in store_listings
        if listing.AgentGraph
    }
    for graph in graphs.values():
        # Public reads never carry the publisher's picked files.
        graph.clear_auto_credentials()
    return graphs


async def get_graph_at_version(
    graph_id: str, version: int, *, client: Prisma | None
) -> GraphModel | None:
    """The graph at exactly *version*, with no access check: `get_graph` with
    `skip_access_check=True`, on *client*. Not exposed over RPC."""
    graph = await AgentGraph.prisma(client).find_first(
        where={"id": graph_id, "version": version},
        include=AGENT_GRAPH_INCLUDE,
    )
    return GraphModel.from_db(graph) if graph else None


async def get_graph_as_admin(
    graph_id: str,
    version: int | None = None,
    user_id: str | None = None,
    for_export: bool = False,
    client: Prisma | None = None,
) -> GraphModel | None:
    """
    Intentionally parallels the get_graph but should only be used for admin tasks, because can return any graph that's been submitted
    Retrieves a graph from the DB.
    Defaults to the version with `is_active` if `version` is not passed, or
    the newest version if none is active.

    Returns `None` if the record is not found.
    """
    logger.warning(f"Getting {graph_id=} {version=} as ADMIN {user_id=} {for_export=}")
    where_clause: AgentGraphWhereInput = {
        "id": graph_id,
    }

    if version is not None:
        where_clause["version"] = version

    graph = await AgentGraph.prisma(client).find_first(
        where=where_clause,
        include=AGENT_GRAPH_INCLUDE,
        order=_active_else_newest_order(version),
    )

    # Admin access bypasses ownership and marketplace checks — route-level
    # auth already ensures only admins can call this function.
    if graph is None:
        return None

    if for_export:
        sub_graphs = await get_sub_graphs(graph, client=client)
        return GraphModel.from_db(
            graph=graph,
            sub_graphs=sub_graphs,
            for_export=for_export,
        )

    return GraphModel.from_db(graph, for_export)


def _active_else_newest_order(
    version: int | None,
) -> AgentGraphOrderByInput | list[AgentGraphOrderByInput]:
    """`order` for an owner/admin `AgentGraph` lookup by id.

    With no version pinned this resolves to the active version, else the
    newest one, so a graph with no active version still resolves rather
    than 404ing. The non-owner library path deliberately picks the newest
    submitted version instead (see `get_graph()`).
    """
    if version is None:
        return [{"isActive": "desc"}, {"version": "desc"}]
    return {"version": "desc"}


async def get_sub_graphs(
    graph: AgentGraph, client: Prisma | None = None
) -> list[AgentGraph]:
    """All sub-graphs of a given graph, recursively, flattened into a list.

    Raises `SubGraphsTooLargeError` when they are past what one read may load.
    """
    by_position = await get_sub_graphs_of_each([graph], client=client)
    if 0 not in by_position:
        raise SubGraphsTooLargeError(_too_large())
    return by_position[0]


async def get_sub_graphs_of_each(
    graphs: Sequence[AgentGraph],
    client: Prisma | None = None,
    include: AgentGraphInclude = AGENT_GRAPH_INCLUDE,
) -> dict[int, list[AgentGraph]]:
    """
    Each graph's sub-graphs, recursively, flattened, in the order of `graphs`.
    Fetched breadth-first with one DB query per level of depth for all `graphs`
    together, so a sub-graph they share (e.g. across versions) is fetched once.

    Keyed by each graph's position in `graphs`. A graph past what one read may
    load is ABSENT, decided before the level that would pass the bound is
    fetched and reported once; the rest are still there, because each graph is
    bounded as a read of it alone would be. The absence is a missing key, not a
    `None`, which `GraphModel.from_db` already reads as "not loaded". A caller
    reading one graph uses `get_sub_graphs`, which raises
    `SubGraphsTooLargeError` for it.
    """
    agent_block_id = AgentExecutorBlock().id
    budgets = [SubGraphBudget(user_id=g.userId, graph_id=g.id) for g in graphs]
    refused: set[int] = set()
    counted: list[set[SubGraphRef]] = [set() for _ in graphs]
    sizes: dict[SubGraphRef, SubGraphSize] = {}
    fetched: dict[SubGraphRef, AgentGraph] = {}
    found = [{graph.id: graph} for graph in graphs]
    frontiers = [[graph] for graph in graphs]

    while any(frontiers):
        levels = [
            list(
                dict.fromkeys(
                    ref
                    # A sub-graph counts only if the root graph's owner owns it,
                    # in the root graph's own organization and team
                    for ref in (
                        (
                            graph_id,
                            graph_version,
                            root.userId,
                            root.organizationId,
                            root.teamId,
                        )
                        for graph in frontier
                        for graph_id, graph_version in _sub_graph_refs(
                            graph, agent_block_id
                        )
                    )
                    if ref[0] not in reached and ref not in done
                )
            )
            for root, frontier, reached, done in zip(graphs, frontiers, found, counted)
        ]
        # Counted by name first, so a level past the bound is never measured.
        for i, (budget, level) in enumerate(zip(budgets, levels)):
            if i in refused:
                continue
            try:
                budget.count_names(len(level))
            except SubGraphsTooLargeError:
                refused.add(i)
                levels[i], frontiers[i] = [], []
        if unsized := {ref for level in levels for ref in level} - sizes.keys():
            sizes.update(await _sub_graph_sizes(unsized, client))
        for i, (budget, level, done) in enumerate(zip(budgets, levels, counted)):
            if i in refused:
                continue
            stored = [ref for ref in level if ref in sizes]
            try:
                budget.take(sizes[ref] for ref in stored)
            except SubGraphsTooLargeError:
                refused.add(i)
                levels[i], frontiers[i] = [], []
                continue
            done.update(stored)

        named = {ref for level in levels for ref in level if ref in sizes}
        if missing := named - fetched.keys():
            rows = await AgentGraph.prisma(client).find_many(
                where={
                    "OR": [
                        {
                            "id": graph_id,
                            "version": graph_version,
                            "userId": user_id,
                            "organizationId": organization_id,
                            "teamId": team_id,
                        }
                        for graph_id, graph_version, user_id, organization_id, team_id in missing
                    ]
                },
                include=include,
            )
            fetched.update(
                {
                    (
                        row.id,
                        row.version,
                        row.userId,
                        row.organizationId,
                        row.teamId,
                    ): row
                    for row in rows
                }
            )

        for i, level in enumerate(levels):
            # Walk every version a level references, as get_sub_graphs always
            # has; the result still keeps one graph per id.
            frontiers[i] = list(
                {
                    ref: graph
                    for ref in level
                    if (graph := fetched.get(ref)) and graph.id not in found[i]
                }.values()
            )
            found[i].update({graph.id: graph for graph in frontiers[i]})

    return {
        i: [g for g in sub_graphs.values() if g.id != root.id]
        for i, (root, sub_graphs) in enumerate(zip(graphs, found))
        if i not in refused
    }


async def foreign_sub_graph_refs(graph: AgentGraph) -> list[tuple[str, int]]:
    """The sub-graph versions that *graph* runs, directly or through its owner's
    own sub-graphs, that are neither its owner's nor published in the
    marketplace. *graph* needs its `Nodes`.

    `get_sub_graphs()` drops such references silently, which suits reading a
    graph, but a graph that is shared runs them as whoever runs it.
    """
    agent_block_id = AgentExecutorBlock().id
    budget = SubGraphBudget(user_id=graph.userId, graph_id=graph.id)
    seen = {(graph.id, graph.version)}
    frontier = [graph]
    foreign: set[tuple[str, int]] = set()
    while frontier:
        refs = {ref for g in frontier for ref in _sub_graph_refs(g, agent_block_id)}
        refs -= seen
        if not refs:
            break
        seen |= refs
        budget.count_names(len(refs))
        sizes = await _sub_graph_sizes(
            (
                (graph_id, version, graph.userId, None, None)
                for graph_id, version in refs
            ),
            placed=False,
        )
        budget.take(sizes.values())
        frontier = await AgentGraph.prisma().find_many(
            where={
                "OR": [
                    {"id": graph_id, "version": version, "userId": graph.userId}
                    for graph_id, version in refs
                ]
            },
            include={"Nodes": {"where": {"agentBlockId": agent_block_id}}},
        )
        foreign |= refs - {(g.id, g.version) for g in frontier}
    if not foreign:
        return []
    published = await StoreListingVersion.prisma().find_many(
        where={
            "OR": [
                {"agentGraphId": graph_id, "agentGraphVersion": version}
                for graph_id, version in foreign
            ],
            "submissionStatus": SubmissionStatus.APPROVED,
            "isDeleted": False,
        }
    )
    return sorted(foreign - {(v.agentGraphId, v.agentGraphVersion) for v in published})


# How much of a workflow's sub-workflows one read may load, so that reading a
# workflow costs an amount known before anything is fetched. A single workflow
# is bounded by `max_request_body_mb` when it is saved; this bounds the tree.
MAX_SUB_GRAPHS = 200
# Nodes and links together.
MAX_SUB_GRAPH_ROWS = 10_000
# Node inputs and metadata, and link pin names, as stored.
MAX_SUB_GRAPH_BYTES = 10 * 1024 * 1024


def _too_large() -> str:
    """The refusal, built from the limits in force rather than at import."""
    return (
        "This workflow's sub-workflows are too large to load together: at most "
        f"{MAX_SUB_GRAPHS} sub-workflows, {MAX_SUB_GRAPH_ROWS:,} blocks and "
        f"connections, and {MAX_SUB_GRAPH_BYTES // 2**20} MB of block settings "
        "and connection names."
    )


_LIMIT_HIT = "A read hit the sub-workflow bound"

# A stored graph version, with the owner, organization and team a read looks
# it up in. A team's or organization's own graph has no owner.
SubGraphRef = tuple[str, int, str | None, str | None, str | None]


class SubGraphSize(BaseModel):
    nodes: int
    links: int
    bytes: int


class SubGraphBudget(BaseModel):
    """What one read has taken of the sub-graphs it loads, for one graph. A
    team's or organization's own graph has no owner (*user_id* None)."""

    user_id: str | None
    graph_id: str
    graphs: int = 0
    rows: int = 0
    bytes: int = 0

    def count_names(self, count: int) -> None:
        """Refuse *count* more sub-graphs by name, before they are measured."""
        if self.graphs + count > MAX_SUB_GRAPHS:
            self._refuse("sub_graphs", self.graphs + count, MAX_SUB_GRAPHS)

    def take(self, sizes: Iterable[SubGraphSize]) -> None:
        """Count *sizes* in, and refuse them if they do not fit."""
        for size in sizes:
            self.graphs += 1
            self.rows += size.nodes + size.links
            self.bytes += size.bytes
        if self.rows > MAX_SUB_GRAPH_ROWS:
            self._refuse("sub_graph_rows", self.rows, MAX_SUB_GRAPH_ROWS)
        if self.bytes > MAX_SUB_GRAPH_BYTES:
            self._refuse("sub_graph_bytes", self.bytes, MAX_SUB_GRAPH_BYTES)

    def _refuse(self, limit: str, measured: int, cap: int) -> None:
        # ERROR is the only level Sentry's LoggingIntegration makes an event of,
        # and a limit a user can hit must not pass unnoticed.
        logger.error(
            _LIMIT_HIT,
            extra={
                "graph_owner_id": self.user_id,
                "graph_id": self.graph_id,
                "limit": limit,
                "measured": measured,
                "cap": cap,
            },
        )
        raise SubGraphsTooLargeError(_too_large())


async def _sub_graph_sizes(
    refs: Iterable[SubGraphRef],
    client: Prisma | None = None,
    *,
    placed: bool = True,
) -> dict[SubGraphRef, SubGraphSize]:
    """The size of each stored graph in *refs*, measured in the database without
    loading it, keyed by the ref it answers. A ref to no stored graph is left
    out. A ref matches its graph's owner and, when *placed*, the organization
    and team it lives in too, as the read that loads it looks it up."""
    refs = list(refs)
    if not refs:
        return {}
    # None goes as '' (`_NONE`), which the query reads back as NULL: an array
    # holding nothing but NULLs reaches Postgres typed as Prisma guessed it, and
    # the statement it prepared from that call then reads a later call's text
    # values wrongly ("insufficient data left in message").
    rows = await query_raw_with_schema(
        _SIZES_QUERY,
        [graph_id for graph_id, _, _, _, _ in refs],
        [version for _, version, _, _, _ in refs],
        [user_id or _NONE for _, _, user_id, _, _ in refs],
        [organization_id or _NONE for _, _, _, organization_id, _ in refs],
        [team_id or _NONE for _, _, _, _, team_id in refs],
        placed,
        client=client,
    )
    return {
        (
            row["id"],
            row["version"],
            row["userId"],
            row["organizationId"],
            row["teamId"],
        ): SubGraphSize(
            nodes=int(row["nodes"]), links=int(row["links"]), bytes=int(row["bytes"])
        )
        for row in rows
    }


_NONE = ""
"""How `_sub_graph_sizes` sends a ref's missing owner, organization or team:
no id is empty, so the query reads it back as NULL unambiguously."""


# A link counts toward the graph of its source node, which holds while no link
# joins two graphs' nodes; a reference to a row this query does not return (not
# stored, or another owner's, or placed elsewhere) is counted by name and never
# sized or walked. Each row carries the ref it answers, owner and placement as
# the ref named them: (id, version) names one stored row, and a ref matches it
# only with that row's owner (none for a team's or organization's graph) and,
# with $6, its organization and team.
_SIZES_QUERY = """
WITH "refs" AS (
    SELECT r."id", r."version",
           NULLIF(r."userId", '') AS "userId",
           NULLIF(r."organizationId", '') AS "organizationId",
           NULLIF(r."teamId", '') AS "teamId"
      FROM unnest($1::text[], $2::int[], $3::text[], $4::text[], $5::text[])
           AS r("id", "version", "userId", "organizationId", "teamId")
), "graphs" AS (
    SELECT g."id", g."version", r."userId", r."organizationId", r."teamId"
      FROM {schema_prefix}"AgentGraph" g
      JOIN "refs" r
        ON g."id" = r."id" AND g."version" = r."version"
       AND g."userId" IS NOT DISTINCT FROM r."userId"
       AND (NOT $6::boolean
            OR (g."organizationId" IS NOT DISTINCT FROM r."organizationId"
                AND g."teamId" IS NOT DISTINCT FROM r."teamId"))
), "nodes" AS (
    SELECT n."id", n."agentGraphId", n."agentGraphVersion",
           octet_length(n."constantInput"::text) + octet_length(n."metadata"::text)
               AS "bytes"
      FROM {schema_prefix}"AgentNode" n
      JOIN "graphs" g
        ON n."agentGraphId" = g."id" AND n."agentGraphVersion" = g."version"
), "node_totals" AS (
    SELECT "agentGraphId", "agentGraphVersion", COUNT(*) AS "nodes",
           SUM("bytes") AS "bytes"
      FROM "nodes"
     GROUP BY "agentGraphId", "agentGraphVersion"
), "link_totals" AS (
    -- A read loads each link with both of the nodes it joins.
    SELECT n."agentGraphId", n."agentGraphVersion", COUNT(*) AS "links",
           SUM(2 * (octet_length(l."sourceName") + octet_length(l."sinkName")))
               AS "bytes"
      FROM {schema_prefix}"AgentNodeLink" l
      JOIN "nodes" n ON l."agentNodeSourceId" = n."id"
     GROUP BY n."agentGraphId", n."agentGraphVersion"
)
SELECT g."id", g."version", g."userId", g."organizationId", g."teamId",
       COALESCE(nt."nodes", 0) AS "nodes",
       COALESCE(lt."links", 0) AS "links",
       COALESCE(nt."bytes", 0) + COALESCE(lt."bytes", 0) AS "bytes"
  FROM "graphs" g
  LEFT JOIN "node_totals" nt
    ON nt."agentGraphId" = g."id" AND nt."agentGraphVersion" = g."version"
  LEFT JOIN "link_totals" lt
    ON lt."agentGraphId" = g."id" AND lt."agentGraphVersion" = g."version"
"""


async def clear_sub_graph_refs_owned_by(
    graph: Graph, user_id: str, edited_from: str | None = None
) -> int:
    """Blank the `graph_id` of each sub-graph node, in *graph* and the
    sub-graphs it carries, that names one of *user_id*'s own graphs, and return
    how many it blanked.

    For a copy of someone else's graph, before it is saved as *user_id*'s: its
    nodes were chosen by the original's owner, and which of *user_id*'s graphs
    a graph of theirs runs is theirs to choose. Sub-graphs the copy carries
    have new IDs by then (`reassign_ids`), so the nodes naming them stay. A
    blanked node fails when it runs, and says why, until its owner replaces it.

    With *edited_from*, the ID of the graph a copy was edited from, only nodes
    naming a graph that some version of that one names are blanked, so
    sub-graphs the user added while editing are kept.
    """
    agent_block_id = AgentExecutorBlock().id
    nodes = [
        node
        for g in [graph, *graph.sub_graphs]
        for node in g.nodes
        if node.block_id == agent_block_id
        and isinstance(node.input_default.get("graph_id"), str)
        and node.input_default["graph_id"]
    ]
    if not nodes:
        return 0
    owned = await AgentGraph.prisma().find_many(
        where={
            "id": {"in": sorted({node.input_default["graph_id"] for node in nodes})},
            "userId": user_id,
        },
        distinct=["id"],
    )
    targets = {g.id for g in owned}
    if targets and edited_from is not None:
        targets &= await _sub_graph_ids_named_by(edited_from)
    cleared = [node for node in nodes if node.input_default["graph_id"] in targets]
    for node in cleared:
        node.input_default["graph_id"] = ""
    return len(cleared)


async def _sub_graph_ids_named_by(graph_id: str, tx: Prisma | None = None) -> set[str]:
    """The graph IDs that sub-graph nodes in any version of *graph_id* name."""
    nodes = await AgentNode.prisma(tx).find_many(
        where={"agentGraphId": graph_id, "agentBlockId": AgentExecutorBlock().id}
    )
    return {
        named
        for node in nodes
        if isinstance(named := dict(node.constantInput).get("graph_id"), str)
    }


def graph_model_reusing_sub_graph_models(
    graph: AgentGraph,
    sub_graphs: Sequence[AgentGraph],
    converted_sub_graphs: dict[tuple[str, int, str | None], GraphModel],
    user_id: str | None,
    keep_ids: Container[str] = frozenset(),
) -> GraphModel:
    """One of several graphs read together, with its *sub_graphs*, as *user_id*
    sees it: whether the files picked in the graph and in each sub-graph are
    cleared is decided here, against *user_id*, which is why one
    *converted_sub_graphs* serves one reader and no more. Each sub-graph is
    converted once for all of them: pass every call the same, initially empty,
    mapping. A model it hands back to more than one caller must not be edited.
    *keep_ids* are the sign-ins they may use (`picked_files.usable_sign_ins`), whose
    files stay whoever owns the workflow.
    """
    # Built before its sub-graphs are attached, because clearing picked files
    # walks into them and these models are shared with every card reading them.
    model = _graph_model_seen_by(graph, user_id, keep_ids)
    for sub_graph in sub_graphs:
        key = (sub_graph.id, sub_graph.version, sub_graph.userId)
        if key not in converted_sub_graphs:
            shared = _graph_model_seen_by(sub_graph, user_id, keep_ids)
            shared._shared_memo = _SharedSubGraphMemo()
            converted_sub_graphs[key] = shared
        model.sub_graphs.append(converted_sub_graphs[key])
    return model


def picked_sign_ins(graphs: Iterable[AgentGraph], user_id: str | None) -> set[str]:
    """`GraphModel.picked_sign_ins` of those stored workflows that *user_id* doesn't
    own, without building them. Of their own they see every file anyway."""
    return {
        sign_in
        for graph in graphs
        if user_id is None or graph.userId != user_id
        for node in graph.Nodes or []
        for sign_in in _sign_ins_of(
            node.agentBlockId, type_utils.convert(node.constantInput, dict[str, Any])
        )
    }


async def files_it_comes_with(
    graph: GraphModel, made_from: Mapping[str, str]
) -> list[tuple[Node, FilePlace, dict[str, Any]]]:
    """For a new version of a workflow that a team or the organization owns, with the
    sub-workflows saved in it: the files picked in the steps it was made from, each by
    its own step and place there. *made_from* maps each step to that one, as
    `reassign_ids` answers it. None for a person's own workflow, which shows its owner
    every file.

    Of the versions a call names steps of, only the one most of them are in counts: the
    one that was opened to make this one."""
    if not made_from:
        return []
    parts = [graph, *graph.sub_graphs]
    stored = await AgentNode.prisma().find_many(
        where={
            "id": {"in": list(made_from.values())},
            "agentGraphId": {"in": [part.id for part in parts]},
            "AgentGraph": {"is": {"NOT": [{"ownerType": OwnerType.USER}]}},
        }
    )
    versions: dict[str, Counter[int]] = defaultdict(Counter)
    for row in stored:
        versions[row.agentGraphId][row.agentGraphVersion] += 1
    opened = {
        id: max(found, key=lambda v: (found[v], v)) for id, found in versions.items()
    }
    steps = {
        (row.agentGraphId, row.id, row.agentBlockId): row
        for row in stored
        if row.agentGraphVersion == opened[row.agentGraphId]
    }
    found: list[tuple[Node, FilePlace, dict[str, Any]]] = []
    for part in parts:
        for node in part.nodes:
            row = steps.get((part.id, made_from.get(node.id, ""), node.block_id))
            if row is None:
                continue
            before = type_utils.convert(row.constantInput, dict[str, Any])
            # A file handed to another workflow is that one's, not the next one's.
            is_same = before.get("graph_id") == node.input_default.get("graph_id")
            found += [
                (node, place, file)
                for place, file in _files_in(row.agentBlockId, before).items()
                if is_same or len(place) == 1
            ]
    return found


def _sign_ins_of(block_id: str, input_default: Mapping[str, Any]) -> list[str]:
    files = _files_in(block_id, input_default).values()
    return [id for file in files if isinstance(id := file["_credentials_id"], str)]


def _graph_model_seen_by(
    graph: AgentGraph, user_id: str | None, keep_ids: Container[str]
) -> GraphModel:
    model = GraphModel.from_db(graph)
    if user_id is None or model.user_id != user_id:
        # The files its owner picked, and the credentials in them, are theirs, and for
        # whoever may use the sign-in.
        model.clear_auto_credentials(keep_ids)
    return model


def _sub_graph_refs(graph: AgentGraph, agent_block_id: str) -> list[tuple[str, int]]:
    """The graph versions *graph*'s Agent Executor nodes name.

    A draft is saved without checking those nodes' fields, so a reference can
    hold anything JSON can. Each is read as the block itself reads it, because a
    version the block accepts is one the executor will run: keeping fewer lets a
    draft escape the bound, keeping more refuses a save the executor accepts.
    """
    return [
        ref
        for node in graph.Nodes or []
        if node.agentBlockId == agent_block_id
        and (ref := _sub_graph_ref(dict(node.constantInput)))
    ]


def _sub_graph_ref(node_input: dict[str, Any]) -> tuple[str, int] | None:
    try:
        graph_id, graph_version = _SUB_GRAPH_REF.validate_python(
            (node_input.get("graph_id"), node_input.get("graph_version"))
        )
    except ValidationError:
        return None
    # A version the version column cannot hold names no row, and reaches the
    # size query as an int4, so it is left out rather than failing the read.
    if not graph_id or not 1 <= graph_version <= _INT4_MAX:
        return None
    return graph_id, graph_version


# The Agent Executor block's own `graph_id: str` and `graph_version: int`.
_SUB_GRAPH_REF = TypeAdapter(tuple[str, int])
_INT4_MAX: Final = 2**31 - 1


async def get_connected_output_nodes(node_id: str) -> list[tuple[Link, Node]]:
    """Each distinct outgoing link of the node, paired with its sink node.

    Every sink node is read once, however many links lead to it, and without
    its own links, which no caller needs.
    """
    links = dedupe_links(
        Link.from_db(link)
        for link in await AgentNodeLink.prisma().find_many(
            where={"agentNodeSourceId": node_id}
        )
    )
    if not links:
        return []
    sink_nodes = {
        node.id: NodeModel.from_db(node)
        for node in await AgentNode.prisma().find_many(
            where={"id": {"in": list({link.sink_id for link in links})}}
        )
    }
    return [
        (link, sink_nodes[link.sink_id]) for link in links if link.sink_id in sink_nodes
    ]


async def set_graph_active_version(
    graph_id: str,
    version: int,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> None:
    # Activate the requested version if it exists and is the user's, or is a
    # team's or organization's whose role there lets them edit it.
    owner = await _owner_where(graph_id, version, user_id)
    where: AgentGraphWhereInput = {"id": graph_id, "version": version, **owner}
    if organization_id is not None:
        where["organizationId"] = organization_id
        where["teamId"] = team_id
    updated_count = await AgentGraph.prisma().update_many(
        data={"isActive": True},
        where=where,
    )
    if updated_count == 0:
        raise Exception(f"Graph #{graph_id} v{version} not found or not owned by user")

    # Deactivate all other versions.
    other_versions: AgentGraphWhereInput = {
        "id": graph_id,
        "version": {"not": version},
        **owner,
        "isActive": True,
    }
    if organization_id is not None:
        other_versions["organizationId"] = organization_id
        other_versions["teamId"] = team_id
    await AgentGraph.prisma().update_many(
        data={"isActive": False},
        where=other_versions,
    )


async def _owner_where(
    graph_id: str, version: int, user_id: str
) -> AgentGraphWhereInput:
    """The versions of the graph that *user_id* may change: their own, or,
    once their role is checked, those of a graph its team or organization
    owns.

    Raises:
        NotFoundError: on a shared graph, they aren't in its org or team.
        NotAuthorizedError: on a shared graph, their role refuses editing.
    """
    graph = await AgentGraph.prisma().find_unique(
        where={"graphVersionId": {"id": graph_id, "version": version}}
    )
    if graph is None or not ownership.is_shared(graph.ownerType):
        return {"userId": user_id}
    await require_shared_graph_role(graph, user_id, ownership.SharedAction.EDIT)
    return {"ownerType": graph.ownerType}


async def get_graph_version_owners(
    graph_id: str,
) -> set[tuple[str | None, str | None]]:
    """The owning user and the organization of each of a graph's versions:
    None for the user of a version its team or organization owns. Every
    owner's versions count."""
    versions = await AgentGraph.prisma().find_many(where={"id": graph_id})
    return {(version.userId, version.organizationId) for version in versions}


async def is_graph_version_owner(graph_id: str, version: int, user_id: str) -> bool:
    """Whether *user_id* saved this version of the graph: owns it, or, on a
    graph its team or organization owns, saved this version of it."""
    return (
        await AgentGraph.prisma().count(
            where={
                "id": graph_id,
                "version": version,
                "OR": [{"userId": user_id}, {"createdByUserId": user_id}],
            }
        )
        > 0
    )


async def get_owned_graph_scopes(
    user_id: str, graph_ids: list[str]
) -> dict[str, tuple[str | None, str | None]]:
    """The organization and team of the version of each of these graphs that
    ``get_graph(version=None)`` gives its owner: the user, or the team or
    organization that owns it where they are an active member. One read of
    the tags, after one of their memberships.

    Graphs the user has no version of are left out.
    """
    if not graph_ids:
        return {}
    organization_ids = await ownership.member_organization_ids(user_id)
    graphs = await AgentGraph.prisma().find_many(
        where={
            "id": {"in": graph_ids},
            "OR": [
                {"userId": user_id},
                {"userId": None, "organizationId": {"in": organization_ids}},
            ],
        },
        order=_active_else_newest_order(None),
        distinct=["id"],
    )
    return {graph.id: (graph.organizationId, graph.teamId) for graph in graphs}


async def assert_graph_within(
    graph_id: str, user_id: str, organization_ids: Collection[str | None]
) -> None:
    """Refuse to change a graph unless every version of it is in
    *organization_ids* and is *user_id*'s, or every version is its team's or
    organization's and their role there lets them edit it.

    A version saved or activated on it becomes the active one for all of its
    versions, and moves the library entries and webhook presets that follow
    the graph. On a graph that reaches another organization it would change
    what that organization runs; on one a colleague has added a version to,
    it would deactivate theirs with the caller's credentials.

    Raises:
        NotAuthorizedError: it isn't theirs to change from here.
        NotFoundError: it's a team's or organization's they aren't in.
    """
    owners = await get_graph_version_owners(graph_id)
    if all(
        owner == user_id and organization_id in organization_ids
        for owner, organization_id in owners
    ):
        return
    if any(
        owner is not None or organization_id not in organization_ids
        for owner, organization_id in owners
    ):
        raise NotAuthorizedError(
            f"Graph #{graph_id} has versions by another user or in another "
            "organization; change it as its owner, with a credential for the "
            "organization it belongs to"
        )
    shared = await AgentGraph.prisma().find_first(where={"id": graph_id})
    if shared is not None:
        await require_shared_graph_role(shared, user_id, ownership.SharedAction.EDIT)


async def get_graph_all_versions(
    graph_id: str,
    user_id: str,
    limit: int = MAX_GRAPH_VERSIONS_FETCH,
    team_id: str | None = None,
    organization_id: str | None = None,
    include_subgraphs: bool = False,
    offset: int = 0,
) -> list[GraphModel]:
    graph_versions = await AgentGraph.prisma().find_many(
        where=await _graph_versions_where(graph_id, user_id, team_id, organization_id),
        order={"version": "desc"},
        include=AGENT_GRAPH_INCLUDE,
        take=limit,
        skip=offset,
    )

    if not graph_versions:
        return []

    async def usable(graphs: Iterable[AgentGraph]) -> frozenset[str]:
        return await usable_sign_ins(
            user_id, organization_id, picked_sign_ins(graphs, user_id)
        )

    if not include_subgraphs:
        keep_ids = await usable(graph_versions)
        return [
            _graph_model_seen_by(graph, user_id, keep_ids) for graph in graph_versions
        ]
    # A version past the bound is left out; with none left the history is refused,
    # since an empty list is how this function says the workflow does not exist.
    loaded = await get_sub_graphs_of_each(graph_versions)
    if not loaded:
        raise SubGraphsTooLargeError(_too_large())
    # Versions often name the same sub-graph; each is converted once for all.
    converted_sub_graphs: dict[tuple[str, int, str | None], GraphModel] = {}
    keep_ids = await usable([*graph_versions, *chain.from_iterable(loaded.values())])
    return [
        graph_model_reusing_sub_graph_models(
            graph, loaded[i], converted_sub_graphs, user_id, keep_ids
        )
        for i, graph in enumerate(graph_versions)
        if i in loaded
    ]


async def get_active_graph_version(
    graph_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> int | None:
    """The version marked active, or None. `get_graph(version=None)` falls back
    to the newest version when none is active. ``team_id`` holds the lookup to
    that team, as in `get_graph_all_versions`."""
    graph = await AgentGraph.prisma().find_first(
        where={
            **await _graph_versions_where(graph_id, user_id, team_id, organization_id),
            "isActive": True,
        },
    )
    return graph.version if graph else None


async def count_graph_versions(
    graph_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> int:
    return await AgentGraph.prisma().count(
        where=await _graph_versions_where(graph_id, user_id, team_id, organization_id)
    )


async def _graph_versions_where(
    graph_id: str,
    user_id: str,
    team_id: str | None,
    organization_id: str | None,
) -> AgentGraphWhereInput:
    where_clause: AgentGraphWhereInput = {"id": graph_id}
    if organization_id is not None:
        # Same membership predicate as get_graph/list_graphs — NOT a raw
        # org match, which would expose other teams' versions to every
        # org member.
        team_ids = await get_user_team_ids(user_id, organization_id)
        where_clause["AND"] = [
            cast(
                AgentGraphWhereInput,
                visibility_filter(
                    user_id,
                    organization_id,
                    team_ids,
                    team_id_restriction=team_id,
                ),
            )
        ]
    elif team_id is not None:
        where_clause["teamId"] = team_id
    else:
        where_clause["userId"] = user_id
    return where_clause


def _owned_graph_where(
    graph_id: str,
    user_id: str,
    organization_id: str | None,
    team_id_restriction: str | None = None,
) -> AgentGraphWhereInput:
    where: AgentGraphWhereInput = {"id": graph_id, "userId": user_id}
    if organization_id is None:
        return where
    if team_id_restriction is not None:
        where["organizationId"] = organization_id
        where["teamId"] = team_id_restriction
        return where
    # Rows tagged with another org are protected from cross-org deletion.
    where["organizationId"] = organization_id
    return where


async def delete_graph(
    graph_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    *,
    tx: Prisma | None = None,
) -> int:
    where = _owned_graph_where(graph_id, user_id, organization_id, team_id_restriction)
    entries_count = await AgentGraph.prisma(tx).delete_many(where=where)
    if entries_count:
        logger.info(f"Deleted {entries_count} graph entries for Graph #{graph_id}")
    return entries_count


async def user_owns_graph(
    graph_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> bool:
    """Whether the user owns any version of the graph, scoped the same way
    `delete_graph` scopes its delete."""
    where = _owned_graph_where(graph_id, user_id, organization_id, team_id_restriction)
    return bool(await AgentGraph.prisma().count(where=where))


async def owned_graph_scopes(
    graph_id: str, user_id: str, organization_id: str | None = None
) -> set[tuple[str | None, str | None]]:
    """The (org, team) pairs of the versions `delete_graph` would remove."""
    where = _owned_graph_where(graph_id, user_id, organization_id)
    return {
        (graph.organizationId, graph.teamId)
        for graph in await AgentGraph.prisma().find_many(where=where)
    }


# Whether anything outside the owner's own rows still points at the graph:
# another user's or a team's library entry, another user's preset or run, or
# any store listing version (the StoreListingVersion → AgentGraph FK is RESTRICT whoever owns the
# listing, and expert workflows hang off listing versions). Mirrors the
# shared-agent predicate used for account deletion (#15487), minus its
# sub-agent recursion: deleting this graph doesn't touch its sub-agents. A
# team grant (AgentGraphGrant → AgentGraph is RESTRICT too) blocks it as well.
# $1 = graph id, $2 = owner user id.
_GRAPH_SHARED_QUERY = """
    SELECT
      EXISTS (SELECT 1 FROM {schema_prefix}"LibraryAgent" la
               WHERE la."agentGraphId" = $1
                 AND (la."userId" <> $2
                      OR (la."userId" IS NULL AND la."ownerType" = 'TEAM')))
      OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentPreset" p
                  WHERE p."agentGraphId" = $1 AND p."userId" <> $2)
      OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentGraphExecution" e
                  WHERE e."agentGraphId" = $1 AND e."userId" <> $2)
      AS "shared",
      EXISTS (SELECT 1 FROM {schema_prefix}"StoreListingVersion" v
               WHERE v."agentGraphId" = $1)
      AS "listed",
      EXISTS (SELECT 1 FROM {schema_prefix}"AgentGraphGrant" g
               WHERE g."agentGraphId" = $1)
      AS "granted"
"""


async def assert_graph_deletable(
    graph_id: str, user_id: str, *, tx: Prisma | None = None
) -> None:
    """Raise `GraphInUseError` if permanently deleting the graph would take
    other users' data with it or is blocked by a store listing.

    Call this for the graph's owner only (see `user_owns_graph`): "other
    users" means anyone but `user_id`."""
    rows = await query_raw_with_schema(
        _GRAPH_SHARED_QUERY, graph_id, user_id, client=tx
    )
    row = rows[0] if rows else {}
    if row.get("listed"):
        raise GraphInUseError(
            f"Workflow #{graph_id} has been submitted to the store and can't be "
            "permanently deleted; remove it from your library instead."
        )
    if row.get("granted"):
        raise GraphInUseError(
            f"Workflow #{graph_id} is shared with a team and can't be "
            "permanently deleted; stop sharing it first."
        )
    if row.get("shared"):
        raise GraphInUseError(
            f"Workflow #{graph_id} is in use by other users and can't be "
            "permanently deleted; remove it from your library instead."
        )


_LOCK_GRAPH_ROWS_QUERY = """
    SELECT 1 FROM {schema_prefix}"AgentGraph"
     WHERE "id" = $1 AND "userId" = $2
     FOR UPDATE
"""


# What keeps a graph its team or organization owns from being deleted:
# anything of another organization's pointing at it (only a marketplace
# install or a grant can), a store listing or a team grant. Its own members'
# entries, presets and runs go with it. $1 = graph id, $2 = its organization.
_SHARED_GRAPH_IN_USE_QUERY = """
    SELECT
      EXISTS (SELECT 1 FROM {schema_prefix}"LibraryAgent" la
               WHERE la."agentGraphId" = $1
                 AND la."organizationId" IS DISTINCT FROM $2)
      OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentPreset" p
                  WHERE p."agentGraphId" = $1
                    AND p."organizationId" IS DISTINCT FROM $2)
      OR EXISTS (SELECT 1 FROM {schema_prefix}"AgentGraphExecution" e
                  WHERE e."agentGraphId" = $1
                    AND e."organizationId" IS DISTINCT FROM $2)
      AS "shared",
      EXISTS (SELECT 1 FROM {schema_prefix}"StoreListingVersion" v
               WHERE v."agentGraphId" = $1)
      AS "listed",
      EXISTS (SELECT 1 FROM {schema_prefix}"AgentGraphGrant" g
               WHERE g."agentGraphId" = $1)
      AS "granted"
"""


async def shared_graph_placement(graph_id: str) -> tuple[str, str | None] | None:
    """Where a graph its team or organization owns lives, as (organization,
    team); None for a person's graph, or no graph."""
    first = await AgentGraph.prisma().find_first(where={"id": graph_id})
    if first is None or first.organizationId is None:
        return None
    if not ownership.is_shared(first.ownerType):
        return None
    return first.organizationId, first.teamId


async def assert_shared_graph_deletable(
    graph_id: str, organization_id: str, *, tx: Prisma | None = None
) -> None:
    """Raise `GraphInUseError` if a store listing, a team grant or another
    organization's entry, preset or run references this graph its team or
    organization owns."""
    rows = await query_raw_with_schema(
        _SHARED_GRAPH_IN_USE_QUERY, graph_id, organization_id, client=tx
    )
    row = rows[0] if rows else {}
    if row.get("listed"):
        raise GraphInUseError(
            f"Workflow #{graph_id} has been submitted to the store and can't be "
            "permanently deleted; remove it from the library instead."
        )
    if row.get("granted"):
        raise GraphInUseError(
            f"Workflow #{graph_id} is shared with a team and can't be "
            "permanently deleted; stop sharing it first."
        )
    if row.get("shared"):
        raise GraphInUseError(
            f"Workflow #{graph_id} is in use outside its organization and can't "
            "be permanently deleted; remove it from the library instead."
        )


async def delete_shared_graph_permanently(
    graph_id: str, organization_id: str, team_id: str | None
) -> int:
    """Delete every version of a graph its team or organization owns, with the
    library entries and presets on them in its organization, in one
    transaction; nodes and runs cascade with the versions.

    The caller checks the deleter's role (`require_shared_graph_role`) and
    stops what drives the graph first. Raises `GraphInUseError` when
    `assert_shared_graph_deletable` would; nothing is deleted then.
    """
    try:
        async with transaction() as tx:
            await query_raw_with_schema(_LOCK_GRAPHS_QUERY, [graph_id], client=tx)
            await assert_shared_graph_deletable(graph_id, organization_id, tx=tx)
            where: AgentGraphWhereInput = {
                "id": graph_id,
                "userId": None,
                "organizationId": organization_id,
                "teamId": team_id,
            }
            versions = [
                graph.version
                for graph in await AgentGraph.prisma(tx).find_many(where=where)
            ]
            if not versions:
                return 0
            version_filter: dict = {
                "agentGraphId": graph_id,
                "agentGraphVersion": {"in": versions},
                "organizationId": organization_id,
            }
            await lock_library_entries(tx, version_filter)
            await AgentNodeExecutionInputOutput.prisma(tx).delete_many(
                where={"AgentPreset": {"is": version_filter}}
            )
            await AgentPreset.prisma(tx).delete_many(where=version_filter)
            # An expert's workflow would only lose its link (ON DELETE SET NULL).
            await ExpertWorkflow.prisma(tx).delete_many(
                where={"LibraryAgent": {"is": version_filter}}
            )
            await LibraryAgent.prisma(tx).delete_many(where=version_filter)
            return await AgentGraph.prisma(tx).delete_many(where=where)
    except ForeignKeyViolationError as e:
        raise GraphInUseError(
            f"Workflow #{graph_id} is still referenced elsewhere and can't be "
            "permanently deleted."
        ) from e


async def delete_graph_permanently(
    graph_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> int:
    """Delete all versions of the user's graph in the org (and team, when
    given), together with the user's own library entries (soft-deleted ones
    included) and presets on those versions, in one transaction. Nodes and the
    owner's runs cascade with the graph.

    Raises `GraphInUseError` if other users, a team grant or a store listing
    reference the graph; nothing is deleted then. Schedules, webhooks and
    trigger agents are the caller's to clean up first (see
    `library_db.cleanup_graph_for_permanent_delete`).
    """
    try:
        async with transaction() as tx:
            # A new reference takes a key-share lock on the graph row for its
            # foreign key check, so with the rows locked the check below sees
            # every reference that will exist. Without it, another user's run
            # added in between would cascade away with the graph unnoticed.
            await query_raw_with_schema(
                _LOCK_GRAPH_ROWS_QUERY, graph_id, user_id, client=tx
            )
            await assert_graph_deletable(graph_id, user_id, tx=tx)
            where = _owned_graph_where(
                graph_id, user_id, organization_id, team_id_restriction
            )
            versions = [
                graph.version
                for graph in await AgentGraph.prisma(tx).find_many(where=where)
            ]
            if not versions:
                return 0
            # Only rows on the versions being deleted: versions saved under
            # another org stay, and so do their presets and library entries.
            version_filter: dict = {
                "agentGraphId": graph_id,
                "agentGraphVersion": {"in": versions},
                "userId": user_id,
            }
            await lock_library_entries(tx, version_filter)
            # A preset's saved inputs only lose their link (ON DELETE SET
            # NULL), so they go explicitly, as in update_preset.
            await AgentNodeExecutionInputOutput.prisma(tx).delete_many(
                where={"AgentPreset": {"is": version_filter}}
            )
            await AgentPreset.prisma(tx).delete_many(where=version_filter)
            # An expert's workflow would only lose its link (ON DELETE SET NULL).
            await ExpertWorkflow.prisma(tx).delete_many(
                where={"LibraryAgent": {"is": version_filter}}
            )
            await LibraryAgent.prisma(tx).delete_many(where=version_filter)
            return await delete_graph(
                graph_id, user_id, organization_id, team_id_restriction, tx=tx
            )
    except ForeignKeyViolationError as e:
        # Backstop: a reference created after the check (e.g. a concurrent
        # store install) still blocks the delete; report it as a conflict.
        raise GraphInUseError(
            f"Workflow #{graph_id} is still referenced elsewhere and can't be "
            "permanently deleted."
        ) from e


# So that a tie between entries never depends on the database.
OLDEST_ENTRY_FIRST: list[LibraryAgentOrderByInput] = [
    {"createdAt": "asc"},
    {"id": "asc"},
]


async def lock_library_entries(
    tx: Prisma, where: LibraryAgentWhereInput
) -> list[LibraryAgent]:
    """The library entries *where* finds, held until *tx* ends and read once nobody
    else is changing them. Whatever writes or deletes several entries takes them here
    first: always in one order, so that no two of them wait for each other."""
    ids = [entry.id for entry in await LibraryAgent.prisma(tx).find_many(where=where)]
    if not ids:
        return []
    await query_raw_with_schema(
        'SELECT 1 FROM {schema_prefix}"LibraryAgent" WHERE "id" = ANY($1::text[]) '
        'ORDER BY "id" FOR UPDATE',
        ids,
        client=tx,
    )
    # While this waited, one may have stopped matching, and one not held started to.
    return await LibraryAgent.prisma(tx).find_many(
        where={"AND": [where, {"id": {"in": ids}}]}
    )


def nearest_entry(
    entries: list[LibraryAgent],
    user_id: str | None,
    graph_version: int | None = None,
) -> LibraryAgent | None:
    """Which of several library entries for one workflow in one place is meant
    (`nearest_entry_first`), of *entries* read `OLDEST_ENTRY_FIRST`. Whatever shows,
    changes or runs by an entry asks here, without a user where all are the team's."""
    return min(
        entries,
        key=lambda entry: nearest_entry_first(entry, user_id, graph_version),
        default=None,
    )


def nearest_entry_first(
    entry: LibraryAgent, user_id: str | None, graph_version: int | None = None
) -> tuple[bool, bool, bool, bool, int]:
    """Sorts them: a teammate's last, which the user may only see and copy. Of the
    others a live one before an archived one, whoever has it, as pages leave archived
    ones out; then the user's own before the one its team or organization keeps, the
    one for *graph_version*, and the newest."""
    own = entry.userId == user_id
    return (
        not own and not ownership.is_shared(entry.ownerType),
        entry.isArchived,
        not own,
        entry.agentGraphVersion != graph_version,
        -entry.agentGraphVersion,
    )


async def get_graph_settings(
    user_id: str,
    graph_id: str,
    graph_version: int | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> GraphSettings:
    """Settings of the library entry for the version being run: the user's own, or
    without one the entry their team or organization keeps, as they are saved
    (`library.db.save_graph_settings`). A teammate's never counts.

    Falls back to the same owner's other entries when that version has none,
    which is how an owner running a version they never added to their library
    still gets their own safe-mode settings instead of the defaults. An archived
    one counts only without a live one: an archived agent still runs, but its
    settings can't be seen or changed.
    """
    if organization_id is None:
        # Every entry carries an organization: a caller naming none reads the
        # personal one's.
        organization_id, team_id = await tenancy_for_new_row(user_id, None)
    entries = await LibraryAgent.prisma().find_many(
        where={
            "OR": [{"userId": user_id}, {"userId": None}],
            "agentGraphId": graph_id,
            "isDeleted": False,
            "organizationId": organization_id,
            "teamId": team_id,
        },
        order=OLDEST_ENTRY_FIRST,
    )
    return _entry_settings(nearest_entry(entries, user_id, graph_version))


async def get_team_expert_graph_settings(
    expert_id: str, graph_id: str, graph_version: int
) -> GraphSettings:
    """Settings of the entry the team gave its expert for the version being run, or
    for the newest one it gave when that version has none, a live one first; the
    defaults without any. Another entry of the team's never counts: whoever may
    change that one needn't be who manages the team's experts."""
    entries = await LibraryAgent.prisma().find_many(
        where={
            "userId": None,
            "ownerType": OwnerType.TEAM,
            "agentGraphId": graph_id,
            "isDeleted": False,
            "ExpertWorkflows": {"some": {"expertId": expert_id}},
        },
        order=OLDEST_ENTRY_FIRST,
    )
    return _entry_settings(nearest_entry(entries, None, graph_version))


def _entry_settings(entry: LibraryAgent | None) -> GraphSettings:
    if entry is None or not entry.settings:
        return GraphSettings()
    try:
        return GraphSettings.model_validate(entry.settings)
    except Exception:
        logger.warning(f"Malformed settings for LibraryAgent #{entry.id}")
        return GraphSettings()


async def validate_graph_execution_permissions(
    user_id: str,
    graph_id: str,
    graph_version: int,
    is_sub_graph: bool = False,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    parent_graph_exec_id: str | None = None,
) -> None:
    """
    Validate that a user has permission to execute a specific graph.

    This function performs comprehensive authorization checks and raises specific
    exceptions for different types of failures to enable appropriate error handling.

    ## Logic
    A user can execute a graph if any of these is true:
    1. They own the graph and some version of it is still in their library
    2. They can *read* the exact version -- it is in their library and that
       version was submitted to the marketplace (`graph_in_library_filter()`)
    3. It is published in the marketplace and is executed as a sub-agent.
       This is the only case where execute is allowed without read; see
       SECRT-1125 and the INVARIANT comment in the body below.

    A sub-agent named by a graph someone else owns must also be one that
    owner could use: see `_validate_sub_graph_of_other_owner()`. A graph a
    team or organization owns is theirs to run while their role there allows
    it, its own library entry standing in for theirs.
    An owned sub-workflow must also be in the parent run's organization,
    unless it is published in the marketplace.

    Args:
        graph_id: The ID of the graph to check
        user_id: The ID of the user
        graph_version: The version of the graph to check
        parent_graph_exec_id: For a sub-graph, the user's run whose node
            starts it. A sub-graph isn't required to be in the user's Library.
        is_sub_graph: Marks a sub-graph without naming its parent run. Callers
            that predate `parent_graph_exec_id` send only this, over the
            database manager's RPC, which drops arguments it doesn't know.
            Such a call is checked as a sub-graph but not against the parent
            graph's owner. Remove it once no caller sends it alone.

    Raises:
        GraphNotAccessibleError: If the graph is not accessible to the user.
        GraphNotInLibraryError: If the graph is not in the user's library (deleted).
        NotAuthorizedError: If the user lacks execution permissions for other reasons
    """
    is_sub_graph = is_sub_graph or parent_graph_exec_id is not None
    team_ids = []
    if organization_id is not None:
        team_ids = (
            [team_id_restriction]
            if team_id_restriction is not None
            else await get_user_team_ids(user_id, organization_id)
        )
    graph, library_agent, any_live_library_entry, parent_run_scope = (
        await asyncio.gather(
            AgentGraph.prisma().find_unique(
                where={"graphVersionId": {"id": graph_id, "version": graph_version}}
            ),
            # The read gate's own predicate, reused rather than restated, so the
            # two can't drift apart.
            LibraryAgent.prisma().find_first(
                where=graph_in_library_filter(
                    user_id,
                    graph_id,
                    graph_version,
                    organization_id=organization_id,
                    team_ids=team_ids,
                    team_id_restriction=team_id_restriction,
                )
            ),
            # Only the owner branch reads this, but an owner running their own
            # unpublished agent never matches the filter above, so fetching it
            # here keeps the common case at one round trip instead of two.
            LibraryAgent.prisma().find_first(
                where={
                    "agentGraphId": graph_id,
                    "isDeleted": False,
                    "organizationId": organization_id,
                    # Two ORs, so each under AND: as sibling keys the second
                    # would replace the first.
                    "AND": [
                        # Their own entry, or the one their team or
                        # organization keeps for a graph it owns.
                        {"OR": [{"userId": user_id}, {"userId": None}]},
                        (
                            {"teamId": team_id_restriction}
                            if team_id_restriction is not None
                            else {
                                "OR": [{"teamId": None}, {"teamId": {"in": team_ids}}]
                            }
                        ),
                    ],
                }
            ),
            _parent_run_scope(user_id, parent_graph_exec_id),
        )
    )
    parent_graph_owner, parent_run_org_id = parent_run_scope

    graph_in_context = bool(
        graph
        and (
            organization_id is None
            or (
                graph.organizationId == organization_id
                and (
                    graph.teamId == team_id_restriction
                    if team_id_restriction is not None
                    else graph.teamId is None or graph.teamId in team_ids
                )
            )
        )
    )
    # A graph their team or organization owns is theirs to run as their role
    # there allows.
    user_owns_graph = bool(
        graph_in_context
        and graph
        and (
            graph.userId == user_id
            or (
                ownership.is_shared(graph.ownerType)
                and await ownership.shared_role_refusal(
                    user_id,
                    graph.organizationId,
                    graph.teamId,
                    ownership.SharedAction.RUN,
                )
                is None
            )
        )
    )

    owner_grants_access = bool(
        user_owns_graph
        and graph
        and (
            parent_run_org_id is None
            or graph.organizationId in (parent_run_org_id, None)
        )
    )

    # Step 2: Check if the exact graph version is readable from the library.
    version_readable_from_library = library_agent is not None
    # Owners may execute a new version while some live entry for the graph
    # remains; non-owners stay version-specific.
    owner_has_live_library_entry = version_readable_from_library or (
        user_owns_graph and any_live_library_entry is not None
    )

    # Step 3: Check for a team EXECUTE grant on this exact version. Pinned
    # grants cover only the pinned version; followLatest grants require the
    # executed version to be the graph's active one. Granted agents live
    # outside the consumer's library, so a grant satisfies the library
    # requirement below too.
    exec_grants = await resolve_graph_grants(
        user_id,
        graph_id,
        capability=GrantCapability.EXECUTE,
        organization_id=organization_id,
        team_id_restriction=team_id_restriction,
    )
    user_has_exec_grant = graph is not None and any(
        graph.organizationId == grant.organizationId
        and (team_id_restriction is None or grant.principalId == team_id_restriction)
        and grant_covers_version(grant, graph_version)
        and (not grant.followLatest or graph.isActive)
        for grant in exec_grants
    )

    # Step 3: Apply permission logic
    # INVARIANT: execution must never be more permissive than read access
    # (`get_graph()` / `graph_in_library_filter()`). The one sanctioned
    # exception is SECRT-1125: a marketplace-listed graph may be EXECUTED by
    # someone denied read of it -- a non-owner, or its owner from another
    # organization -- because the graph and its run's intermediate outputs
    # would let them reconstruct a non-public graph.
    if not (
        owner_grants_access
        or user_has_exec_grant
        # The owner's own library entry is scoped the same way, because the read
        # path scopes it too (`get_graph()`); a non-owner's stands on its own.
        or (version_readable_from_library and not user_owns_graph)
        or await is_graph_published_in_marketplace(graph_id, graph_version)
    ):
        if user_owns_graph:
            raise GraphNotAccessibleError(
                f"Workflow #{graph_id} is in another of your organizations, so a "
                "workflow running in this one can't run it"
            )
        raise GraphNotAccessibleError(
            f"You do not have access to workflow #{graph_id} v{graph_version}: "
            "it is not owned by you, not in your library as a submitted "
            "version, and not available in the Marketplace"
        )
    elif not (
        version_readable_from_library
        or owner_has_live_library_entry
        or user_has_exec_grant
        or is_sub_graph
    ):
        raise GraphNotInLibraryError(f"Workflow #{graph_id} is not in your library")

    if parent_graph_owner is not None and parent_graph_owner != _person(user_id):
        await _validate_sub_graph_of_other_owner(
            user_id, parent_graph_owner, graph, graph_id, graph_version
        )

    # Step 4: Check execution-specific permissions (raises generic NotAuthorizedError)
    # Additional authorization checks beyond the above:
    # 1. Check if user has execution credits (future)
    # 2. Check if graph is suspended/disabled (future)
    # 3. Check rate limiting rules (future)
    # 4. Check organization-level permissions (future)

    # For now, the above check logic is sufficient for execution permission.
    # Future enhancements can add more granular permission checks here.
    # When adding new checks, raise NotAuthorizedError for non-library issues.


async def _parent_run_scope(
    user_id: str, graph_exec_id: str | None
) -> tuple[str | None, str | None]:
    """The owner of the graph that the user's run *graph_exec_id* runs, and the
    organization the run belongs to; (None, None) when there is no run."""
    if graph_exec_id is None:
        return None, None
    graph_exec = await AgentGraphExecution.prisma().find_first(
        where={"id": graph_exec_id, "userId": user_id},
        include={"AgentGraph": True},
    )
    if graph_exec is None or graph_exec.AgentGraph is None:
        raise GraphNotAccessibleError(f"Workflow run #{graph_exec_id} not found")
    return _owner_key_of(graph_exec.AgentGraph), graph_exec.organizationId


def _owner_key_of(graph: AgentGraph) -> str:
    return ownership.owner_key(
        graph.ownerType, graph.userId, graph.organizationId, graph.teamId
    )


def _person(user_id: str) -> str:
    """The owner key of *user_id* as a person."""
    return ownership.owner_key(OwnerType.USER, user_id, None, None)


async def _validate_sub_graph_of_other_owner(
    user_id: str,
    parent_graph_owner: str,
    graph: AgentGraph | None,
    graph_id: str,
    graph_version: int,
) -> None:
    """Refuse a sub-graph that a graph owned by someone else names, unless that
    owner could use it.

    The parent graph's owner wrote the node that starts the sub-graph, but the
    sub-graph runs as the user running the parent (a marketplace agent run from
    their library, say): with their identity, credentials and credits, and its
    outputs go back to the owner's graph. So the node may name the owner's own
    graphs, or versions published in the marketplace, and never one of the
    user's own, published or not. The owner of a team's or organization's
    graph is that team or organization: any member there may have written the
    node, so it names their graphs or published ones, never the runner's.
    """
    target_owner = _owner_key_of(graph) if graph else None
    if target_owner == _person(user_id):
        raise GraphNotAccessibleError(
            f"Workflow #{graph_id} is one of yours, so a workflow someone else "
            "created can't run it"
        )
    if target_owner == parent_graph_owner:
        return
    if not await is_graph_published_in_marketplace(graph_id, graph_version):
        raise GraphNotAccessibleError(
            f"Workflow #{graph_id} v{graph_version} isn't published in the "
            "Marketplace, so a workflow by another creator can't run it"
        )


async def is_graph_published_in_marketplace(graph_id: str, graph_version: int) -> bool:
    """
    Check if a graph is published in the marketplace.

    Params:
        graph_id: The ID of the graph to check
        graph_version: The version of the graph to check

    Returns:
        True if the graph is published and approved in the marketplace, False otherwise

    A listing's sub-workflows count, as upstream: approval publishes each with
    `isAvailable` False, so they aren't listed on their own but its installers'
    runs can start them.
    """
    marketplace_listing = await StoreListingVersion.prisma().find_first(
        where={
            "agentGraphId": graph_id,
            "agentGraphVersion": graph_version,
            "submissionStatus": SubmissionStatus.APPROVED,
            "isDeleted": False,
            "StoreListing": {"is": {"isDeleted": False}},
        }
    )
    return marketplace_listing is not None


async def create_graph(
    graph: Graph,
    user_id: str,
    *,
    organization_id: str | None = None,
    team_id: str | None = None,
    save_key: str | None = None,
) -> GraphModel:
    """Save *graph*, numbered after its latest version. *save_key*, when
    given, is stored on the version saved (not its sub-graphs'): one save of
    a version, which a second save under the same key is refused as
    (`UniqueViolationError`). Without an organization it is saved in the
    user's personal organization and its default team (`tenancy_for_new_row`)."""
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    await _create_graph_with_barriers(
        graph,
        user_id,
        organization_id=organization_id,
        team_id=team_id,
        save_key=save_key,
    )

    # The exact version this call saved: the caller's, or their team's or
    # organization's, which has no userId to find it by.
    if created_graph := await get_graph(
        graph.id, graph.version, user_id=user_id, skip_access_check=True
    ):
        return created_graph

    raise ValueError(f"Created graph {graph.id} v{graph.version} is not in DB")


async def fork_graph(
    graph_id: str,
    graph_version: int,
    user_id: str,
    *,
    organization_id: str | None = None,
    team_id: str | None = None,
    source_organization_id: str | None = None,
    source_team_id: str | None = None,
) -> GraphModel:
    """
    Forks a graph into the target tenancy while resolving access in its source tenancy.
    """
    graph = await get_graph(
        graph_id,
        graph_version,
        user_id=user_id,
        organization_id=source_organization_id,
        team_id=source_team_id,
        for_export=True,
    )
    if not graph:
        raise ValueError(f"Graph {graph_id} v{graph_version} not found")

    record_copy_sources([graph, *graph.sub_graphs])
    graph.name = fork_name(graph.name)
    _fit_names(graph.sub_graphs)
    graph.reassign_ids(user_id=user_id, reassign_graph_id=True)
    await clear_sub_graph_refs_owned_by(graph, user_id)
    graph.validate_graph(for_run=False)

    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    await _create_graph_with_barriers(
        graph,
        user_id,
        organization_id=organization_id,
        team_id=team_id,
    )

    graph.organization_id, graph.team_id = organization_id, team_id
    return graph


def fork_name(name: str) -> str:
    """The fork's name, shortened so the suffix fits the saved-name bound."""
    suffix = " (copy)"
    return name[: GRAPH_TEXT_MAX_LENGTHS["name"] - len(suffix)] + suffix


async def copy_graph(
    graph_id: str,
    graph_version: int,
    user_id: str,
    *,
    organization_id: str | None = None,
    team_id: str | None = None,
    target_team_id: str | None = None,
) -> GraphModel:
    """
    Copies a graph to a (possibly different) team within an org.

    Unlike fork_graph, copy_graph preserves the original graph name
    and accepts a target_team_id for cross-team copying, which needs the
    organization the team is in. The source is read in the org and team it is
    copied from, where the user can see it (their own, or a listing in their
    library there).
    """
    if target_team_id and not organization_id:
        raise ValueError("A copy into a team needs the team's organization")
    graph = await get_graph(
        graph_id,
        graph_version,
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
        for_export=True,
    )
    if not graph:
        raise ValueError(f"Graph {graph_id} v{graph_version} not found")

    record_copy_sources([graph, *graph.sub_graphs])
    # Preserve the original graph name (no "Copy of" prefix)
    _fit_names([graph, *graph.sub_graphs])
    graph.reassign_ids(user_id=user_id, reassign_graph_id=True)
    await clear_sub_graph_refs_owned_by(graph, user_id)
    graph.validate_graph(for_run=False)

    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    dest_team = target_team_id or team_id

    await _create_graph_with_barriers(
        graph,
        user_id,
        organization_id=organization_id,
        team_id=dest_team,
    )

    graph.organization_id, graph.team_id = organization_id, dest_team
    return graph


async def _create_graph_with_barriers(
    graph: Graph,
    user_id: str,
    *,
    organization_id: str,
    team_id: str | None,
    save_key: str | None = None,
) -> None:
    graph_ids = {entry.id for entry in [graph, *graph.sub_graphs]}
    async with agent_graph_attachment_barriers(graph_ids):
        async with transaction() as tx:
            await __create_graph(
                tx,
                graph,
                user_id,
                organization_id=organization_id,
                team_id=team_id,
                save_key=save_key,
            )


def _fit_names(graphs: Iterable[BaseGraph]) -> None:
    """Cut a stored name over the saved-name bound to fit, ending it with "…"."""
    limit = GRAPH_TEXT_MAX_LENGTHS["name"]
    for graph in graphs:
        if len(graph.name) > limit:
            graph.name = graph.name[: limit - 1].rstrip() + "…"


def record_copy_sources(graphs: Iterable[BaseGraph]) -> None:
    """Make each graph about to be copied the source its copy records."""
    for graph in graphs:
        graph.forked_from_id = graph.id
        graph.forked_from_version = graph.version


async def __create_graph(
    tx: Prisma,
    graph: Graph,
    user_id: str,
    *,
    organization_id: str,
    team_id: str | None = None,
    save_key: str | None = None,
):
    if len(graph.sub_graphs) > MAX_SUB_GRAPHS_PER_SAVE:
        raise ValueError(
            "Workflow has too many sub-workflows: "
            f"at most {MAX_SUB_GRAPHS_PER_SAVE} are allowed"
        )
    graphs = [graph] + graph.sub_graphs
    for g in graphs:
        g.links = dedupe_links(g.links)

    # Bound the metadata before anything is written, so every save path
    # (route, fork, copy, copilot) is covered by one check.
    for g in graphs:
        for field_name, max_length in GRAPH_TEXT_MAX_LENGTHS.items():
            if len(getattr(g, field_name) or "") > max_length:
                raise ValueError(
                    f"Graph {field_name} is too long: "
                    f"at most {max_length} characters are allowed"
                )
        # Whoever adds the workflow sees its recommended schedule, so keep it
        # only when the scheduler itself would accept it. A bad one is dropped
        # rather than refused, so workflows already stored with one can still
        # be forked, copied and installed.
        g.recommended_schedule_cron = normalize_recommended_schedule(
            g.recommended_schedule_cron
        )

    # As the database stores it, so the exact checks below agree with it.
    _, team_id = await canonical_personal_scope(organization_id, team_id, tx)

    # Reject unsafe dynamic pin names before anything is written, so no save
    # path (route, fork, copy, copilot) can persist one. The use-site guards in
    # dynamic_fields stay the backstop for names already in the DB.
    for g in graphs:
        for node in g.nodes:
            for pin_name in node.input_default:
                assert_safe_pin_name(pin_name)
        for link in g.links:
            assert_safe_pin_name(link.source_name, is_output=True)
            assert_safe_pin_name(link.sink_name)

    # A graph ID has one owner, in one workspace: refuse a version of it saved
    # from another organization or team, or by anyone but its owner (see
    # `_owner_type_of_next_version`), and number the version after the latest
    # stored one. A new ID gets the owner new work gets there.
    owner_types: dict[str, OwnerType] = {}
    for g in graphs:
        existing_versions = await AgentGraph.prisma(tx).find_many(
            where={"id": g.id},
            order={"version": "desc"},
        )
        if await _in_another_workspace(
            tx, existing_versions, user_id, organization_id, team_id
        ):
            raise GraphNotAccessibleError(
                f"Graph ID {g.id} belongs to a different owner or workspace"
            )
        owner_types[g.id] = (
            await _owner_type_of_next_version(existing_versions[-1], user_id, tx)
            if existing_versions
            else await _owner_type_of_new_graph(user_id, organization_id, team_id, tx)
        )

        latest = existing_versions[0] if existing_versions else None
        if latest and (next_version := latest.version + 1) != g.version:
            logger.warning(
                f"Saving graph {g.id} as v{next_version} rather than the "
                f"requested v{g.version}: its latest version is v{latest.version}"
            )
            g.version = next_version

    await AgentGraph.prisma(tx).create_many(
        data=[
            AgentGraphCreateInput(
                id=graph.id,
                version=graph.version,
                name=graph.name,
                description=graph.description,
                recommendedScheduleCron=graph.recommended_schedule_cron,
                isActive=graph.is_active,
                userId=(
                    None if ownership.is_shared(owner_types[graph.id]) else user_id
                ),
                ownerType=owner_types[graph.id],
                createdByUserId=user_id,
                forkedFromId=graph.forked_from_id,
                forkedFromVersion=graph.forked_from_version,
                organizationId=organization_id,
                teamId=team_id,
                # The save that made it, on the version saved, not its
                # sub-graphs': unique per graph id.
                saveKey=save_key if index == 0 else None,
            )
            for index, graph in enumerate(graphs)
        ]
    )

    await AgentNode.prisma(tx).create_many(
        data=[
            AgentNodeCreateInput(
                id=node.id,
                agentGraphId=graph.id,
                agentGraphVersion=graph.version,
                agentBlockId=node.block_id,
                constantInput=SafeJson(_without_copied_defaults(node)),
                metadata=SafeJson(node.metadata),
            )
            for graph in graphs
            for node in graph.nodes
        ]
    )

    await AgentNodeLink.prisma(tx).create_many(
        data=[
            AgentNodeLinkCreateInput(
                id=str(uuid.uuid4()),
                sourceName=link.source_name,
                sinkName=link.sink_name,
                agentNodeSourceId=link.source_id,
                agentNodeSinkId=link.sink_id,
                isStatic=link.is_static,
            )
            for graph in graphs
            for link in graph.links
        ]
    )

    # Measured as a read of each saved graph will measure it, every sub-workflow
    # included, because the save stores those as graphs of their own and a read
    # of one walks its own tree; raising here rolls the save back. A reference
    # to a version not stored yet is counted by name but never sized, so this
    # bounds what the save itself adds rather than guaranteeing every later read.
    refs_only: AgentGraphInclude = {
        "Nodes": {"where": {"agentBlockId": AgentExecutorBlock().id}}
    }
    saved = await AgentGraph.prisma(tx).find_many(
        where={"OR": [{"id": g.id, "version": g.version} for g in graphs]},
        include=refs_only,
    )
    # Nothing names a sub-workflow, so there is no tree to walk in the write.
    if with_refs := [graph for graph in saved if graph.Nodes]:
        measured = await get_sub_graphs_of_each(with_refs, tx, refs_only)
        if len(measured) != len(with_refs):
            raise SubGraphsTooLargeError(_too_large())


async def is_others_graph(
    graph_id: str, user_id: str, tx: Prisma | None = None
) -> bool:
    """Whether the graph ID exists and *user_id* may not save versions of it:
    another person's graph, or a team's or organization's they hold no role
    to edit. Saving such a graph saves the caller's copy of it instead."""
    first_version = await AgentGraph.prisma(tx).find_first(
        where={"id": graph_id}, order={"version": "asc"}
    )
    if first_version is None:
        return False
    if not ownership.is_shared(first_version.ownerType):
        return first_version.userId != user_id
    refusal = await ownership.shared_role_refusal(
        user_id,
        first_version.organizationId,
        first_version.teamId,
        ownership.SharedAction.EDIT,
        tx,
    )
    return refusal is not None


async def reads_as_owner(
    user_id: str,
    owner_type: OwnerType,
    owner_user_id: str | None,
    organization_id: str | None,
    team_id: str | None,
) -> bool:
    """Whether *user_id* reads a graph with this owner whole, as its owner
    does: it's theirs, or it's its team's or organization's and their role
    there lets them see it as one of its own. Anyone else gets
    `GraphModel.shared_copy`, without its owner's ids, secrets and picked
    files, and so does someone who only views a team they aren't in
    (`ownership.shared_access`). Plain arguments, so the database manager can
    answer it for other processes.

    An export comes back with its owner and place blanked, so even an owner's
    own export reads as a shared copy. That is harmless only as long as
    `shared_copy` removes nothing an export keeps.
    """
    if not ownership.is_shared(owner_type):
        return owner_user_id == user_id
    access = await ownership.shared_access(user_id, organization_id, team_id)
    return access is TeamAccess.MEMBER


async def _owner_type_of_new_graph(
    user_id: str, organization_id: str | None, team_id: str | None, tx: Prisma
) -> OwnerType:
    """The owner of a new graph ID: whoever new work there belongs to. One its
    team or organization owns names no person, so the database can't check
    the saver belongs there, as it does a person's: their role is checked
    here instead.

    Raises:
        NotFoundError: the saver isn't in that org, or team.
        NotAuthorizedError: their role there refuses creating workflows.
    """
    owner_type = await ownership.owner_type_for_new_row(organization_id, team_id, tx)
    if ownership.is_shared(owner_type):
        refusal = await ownership.shared_role_refusal(
            user_id, organization_id, team_id, ownership.SharedAction.EDIT, tx
        )
        if refusal in (ownership.NOT_A_MEMBER, ownership.NOT_IN_THE_TEAM):
            raise NotFoundError("Workspace not found")
        if refusal is not None:
            raise NotAuthorizedError(refusal)
    return owner_type


async def _in_another_workspace(
    tx: Prisma,
    versions: list[AgentGraph],
    user_id: str,
    organization_id: str,
    team_id: str | None,
) -> bool:
    """Whether a stored version of a graph is in another workspace than the
    one a new version of it is saved in. A version of the user's own from
    before orgs, with neither org nor team, is in their personal org's
    default team, where the org bootstrap tags it and where a save naming no
    org puts the next one (`tenancy_for_new_row`). Another person's own
    version, from before orgs or in a personal org, is left to the owner
    check (`_owner_type_of_next_version`), which refuses a save of someone
    else's graph as one that isn't there."""
    elsewhere = [
        version
        for version in versions
        if (version.organizationId, version.teamId) != (organization_id, team_id)
    ]
    others = [
        version
        for version in elsewhere
        if version.userId not in (None, user_id)
        and not ownership.is_shared(version.ownerType)
    ]
    if others:
        personal_org_ids = {
            org.id
            for org in await Organization.prisma(tx).find_many(
                where={
                    "id": {
                        "in": [v.organizationId for v in others if v.organizationId]
                    },
                    "isPersonal": True,
                }
            )
        }
        theirs_alone = {
            version.version
            for version in others
            if version.organizationId is None
            or version.organizationId in personal_org_ids
        }
        elsewhere = [v for v in elsewhere if v.version not in theirs_alone]
    if not elsewhere:
        return False
    if any(
        version.organizationId or version.teamId or version.userId != user_id
        for version in elsewhere
    ):
        return True
    personal = await OrgMember.prisma(tx).find_first(
        where={
            "orgId": organization_id,
            "userId": user_id,
            "isOwner": True,
            "Org": {"is": {"isPersonal": True, "deletedAt": None}},
        }
    )
    if personal is None:
        return True
    _, default_team_id = await canonical_personal_scope(organization_id, None, tx)
    return team_id != default_team_id


async def _owner_type_of_next_version(
    first_version: AgentGraph, user_id: str, tx: Prisma
) -> OwnerType:
    """The owner of a new version of an existing graph ID: the owner of its
    first version. Only its person saves a person's graph; a member whose
    role there allows editing saves a team's or organization's.

    Raises:
        NotFoundError: the caller can't save it, or see it, there.
        NotAuthorizedError: they can see it, but their role refuses editing.
    """
    if not ownership.is_shared(first_version.ownerType):
        if first_version.userId != user_id:
            raise NotFoundError(f"Workflow #{first_version.id} not found")
        return OwnerType.USER
    await require_shared_graph_role(
        first_version, user_id, ownership.SharedAction.EDIT, tx
    )
    return first_version.ownerType


async def require_shared_graph_role(
    graph: AgentGraph,
    user_id: str,
    action: ownership.SharedAction,
    client: Prisma | None = None,
) -> None:
    """Refuse *action* on a graph its team or organization owns unless the
    user's role where it lives allows it. To someone outside the org or team
    it reports the graph as not found, as their reads do.

    Raises:
        NotFoundError: they aren't in the org, or in the team that owns it.
        NotAuthorizedError: their role there refuses the action.
    """
    refusal = await ownership.shared_role_refusal(
        user_id, graph.organizationId, graph.teamId, action, client
    )
    if refusal in (ownership.NOT_A_MEMBER, ownership.NOT_IN_THE_TEAM):
        raise NotFoundError(f"Workflow #{graph.id} not found")
    if refusal is not None:
        raise NotAuthorizedError(refusal)


async def move_graph_to_organization(
    graph_id: str,
    *,
    source_organization_id: str,
    target_organization_id: str,
    new_owner_id: str,
    tx: Prisma,
) -> int:
    """Give every version of a graph ID to another organization and owner, for
    an approved transfer between organizations.

    The ID keeps one owner: nothing moves unless each of its versions is in the
    source organization. They land at the target's organization home (no team),
    visible to its members, and owned by the new owner, whoever owned them in
    the source organization. Returns how many versions moved.
    """
    versions = await tx.agentgraph.find_many(where={"id": graph_id})
    if not versions or any(
        version.organizationId != source_organization_id for version in versions
    ):
        return 0
    return await tx.agentgraph.update_many(
        where={"id": graph_id, "organizationId": source_organization_id},
        data={
            "userId": new_owner_id,
            "ownerType": OwnerType.USER,
            "organizationId": target_organization_id,
            "teamId": None,
            "visibility": "ORG",
        },
    )


# $1 = the graphs, $2 = the person who owns them, $3 = their new owner type.
# Who saved each version stays recorded; a version saved before that was
# recorded is put down to the person it moves from.
_GIVE_GRAPHS_TO_TEAM = """
    UPDATE {schema_prefix}"AgentGraph"
       SET "createdByUserId" = COALESCE("createdByUserId", "userId"),
           "userId" = NULL,
           "ownerType" = $3::{schema_prefix}"OwnerType"
     WHERE "id" = ANY($1::text[]) AND "userId" = $2
"""

# $1 = the graphs, $2 = their former owner, $3 = the new owner type, $4 = the
# organization, $5 = the team or NULL. Folders are a person's, so the entries
# leave theirs.
# A team's entry points at no one's builder chat: each member's is found among
# their own chats (`copilot.model.get_or_create_builder_session`).
# The entries are taken in the order of `lock_library_entries`.
_GIVE_LIBRARY_ENTRIES_TO_TEAM = """
    UPDATE {schema_prefix}"LibraryAgent"
       SET "userId" = NULL,
           "ownerType" = $3::{schema_prefix}"OwnerType",
           "folderId" = NULL,
           "settings" = "settings" - 'builder_chat_session_id'
     WHERE "id" = ANY(ARRAY(
           SELECT "id" FROM {schema_prefix}"LibraryAgent"
            WHERE "agentGraphId" = ANY($1::text[]) AND "userId" = $2
              AND "organizationId" = $4 AND "teamId" IS NOT DISTINCT FROM $5::text
            ORDER BY "id" FOR UPDATE))
"""

_LOCK_GRAPHS_QUERY = """
    SELECT 1 FROM {schema_prefix}"AgentGraph"
     WHERE "id" = ANY($1::text[])
     FOR UPDATE
"""


async def give_graph_to_team(
    graph_id: str, *, user_id: str, organization_id: str
) -> OwnerType:
    """Give one of the user's graphs in *organization_id* to the team it lives
    in, or to the organization for one in the org's home, with the graphs it
    runs that they own there. Every version moves, and so do their library
    entries for them there. Their presets, schedules and triggers stay theirs.
    A graph its team or organization already owns stays as it is. Returns
    the graph's owner type.

    Raises:
        NotFoundError: it isn't the user's graph in this organization.
        NotAuthorizedError: the organization is personal, or the user's role
            where the graph lives doesn't let them create workflows.
    """
    async with transaction() as tx:
        await query_raw_with_schema(_LOCK_GRAPHS_QUERY, [graph_id], client=tx)
        versions = await AgentGraph.prisma(tx).find_many(where={"id": graph_id})
        if versions and all(ownership.is_shared(v.ownerType) for v in versions):
            await require_shared_graph_role(
                versions[0], user_id, ownership.SharedAction.VIEW, tx
            )
            return versions[0].ownerType
        if not versions or any(
            version.userId != user_id or version.organizationId != organization_id
            for version in versions
        ):
            raise NotFoundError(f"Workflow #{graph_id} not found")
        team_id = versions[0].teamId
        owner_type = await ownership.owner_type_for_new_row(
            organization_id, team_id, tx
        )
        if not ownership.is_shared(owner_type):
            raise NotAuthorizedError(
                "A workflow in a personal organization stays yours; move it to "
                "a shared organization first"
            )
        await ownership.require_shared_role(
            user_id, organization_id, team_id, ownership.SharedAction.EDIT, tx
        )
        graph_ids = await _own_graphs_it_runs(
            graph_id, user_id, organization_id, team_id, tx
        )
        await query_raw_with_schema(_LOCK_GRAPHS_QUERY, graph_ids, client=tx)
        await execute_raw_with_schema(
            _GIVE_GRAPHS_TO_TEAM, graph_ids, user_id, owner_type.value, client=tx
        )
        await execute_raw_with_schema(
            _GIVE_LIBRARY_ENTRIES_TO_TEAM,
            graph_ids,
            user_id,
            owner_type.value,
            organization_id,
            team_id,
            client=tx,
        )
        await tx.auditlog.create(
            data={
                "organizationId": organization_id,
                "teamId": team_id,
                "actorUserId": user_id,
                "entityType": "AgentGraph",
                "entityId": graph_id,
                "action": "GRAPH_GIVEN_TO_TEAM",
                "beforeJson": SafeJson({"ownerType": "USER", "userId": user_id}),
                "afterJson": SafeJson(
                    {"ownerType": owner_type.value, "graphIds": graph_ids}
                ),
            }
        )
        return owner_type


async def _own_graphs_it_runs(
    graph_id: str,
    user_id: str,
    organization_id: str,
    team_id: str | None,
    tx: Prisma,
) -> list[str]:
    """*graph_id* and every graph its sub-graph nodes name, through theirs in
    turn, that *user_id* owns in this organization and team: what moves with
    it, so the team's graph never runs one that goes with a person."""
    found = [graph_id]
    pending = [graph_id]
    while pending:
        named = await _sub_graph_ids_named_by(pending.pop(), tx)
        for candidate in sorted(named - set(found)):
            versions = await AgentGraph.prisma(tx).find_many(where={"id": candidate})
            if versions and all(
                version.userId == user_id
                and version.organizationId == organization_id
                and version.teamId == team_id
                for version in versions
            ):
                found.append(candidate)
                pending.append(candidate)
    return found


# ------------------------ UTILITIES ------------------------ #


def make_graph_model(creatable_graph: Graph, user_id: str) -> GraphModel:
    """
    Convert a Graph to a GraphModel, setting graph_id and graph_version on all nodes.

    Args:
        creatable_graph (Graph): The creatable graph to convert.
        user_id (str): The ID of the user creating the graph.

    Returns:
        GraphModel: The converted Graph object.
    """
    # Refused before the dump below: its computed fields read every node's block.
    known_blocks = get_blocks()
    for graph in (creatable_graph, *creatable_graph.sub_graphs):
        for node in graph.nodes:
            if node.block_id not in known_blocks:
                raise ValueError(f"Invalid block {node.block_id} for node #{node.id}")

    # Create a new Graph object, inheriting properties from CreatableGraph
    return GraphModel(
        **creatable_graph.model_dump(exclude={"nodes"}),
        user_id=user_id,
        created_at=datetime.now(tz=timezone.utc),
        nodes=[
            NodeModel(
                **creatable_node.model_dump(),
                graph_id=creatable_graph.id,
                graph_version=creatable_graph.version,
            )
            for creatable_node in creatable_graph.nodes
        ],
    )


# A preset stores its input overrides for one node under this prefix plus the
# first segment of the node's id. ``node_input_mask_key`` in
# backend/api/features/library/model.py builds the key; that module imports
# this one, so the prefix lives here.
NODE_INPUT_MASK_PREFIX = "_node_input_mask_"


def _legacy_value_aliases(legacy_value: str, replacement: LLMModel) -> set[str]:
    """Stored-value forms that should map to ``replacement`` for one legacy slug.

    ``LLMModel._missing_`` accepts provider-prefixed inputs at write time, so
    historical rows may carry either the bare slug or ``<provider>/<slug>``
    even when the canonical enum value is unprefixed. Vendor-prefixed legacy
    values (e.g. ``google/...``) need no alias.
    """
    if "/" in legacy_value:
        return {legacy_value}
    return {legacy_value, f"{replacement.metadata.provider}/{legacy_value}"}


# What ``migrate_llm_models`` logs as the source of a catch-all move.
_OUTSIDE_LLM_MODEL = "a value outside LLMModel"
# Where a table's rows go in the boot log's [nodes, preset overrides] counts.
_NODES, _PRESETS = 0, 1

# The boot pass's statements. $1 is the field as a JSON path; $2 is the
# ``{stored value: replacement}`` object of ``_legacy_rewrites`` (targeted
# statements) or the fallback model (catch-alls); the next ones scope a
# statement to the blocks with that field, and a catch-all's last one holds
# every LLMModel value, the values it leaves alone. A targeted statement moves
# every legacy spelling at once and returns the rows it moved per (stored
# value, replacement), which the boot log reports.
_NODE_MOVES = """
    WITH moved AS (
        UPDATE {schema_prefix}"AgentNode" AS n
        SET "constantInput" = jsonb_set(
            n."constantInput", $1, to_jsonb(m."replacement"), true
        )
        FROM jsonb_each_text(($2)::jsonb) AS m("stored", "replacement")
        WHERE n."agentBlockId" = ANY(($3)::text[])
        AND n."constantInput" ? ($4)::text
        AND n."constantInput"->>($4)::text = m."stored"
        RETURNING m."stored", m."replacement"
    )
    SELECT "stored", "replacement", COUNT(*)::int AS "rows"
    FROM moved
    GROUP BY "stored", "replacement"
    """
_NODE_CATCH_ALL = """
    UPDATE {schema_prefix}"AgentNode"
    SET "constantInput" = jsonb_set("constantInput", $1, to_jsonb($2), true)
    WHERE "agentBlockId" = ANY(($3)::text[])
    AND "constantInput" ? ($4)::text
    AND "constantInput"->>($4)::text <> ALL(($5)::text[])
    """
# ``io."agentPresetId" IS NOT NULL`` bounds both preset statements to preset
# rows. Without it the planner walks the whole execution-I/O table, every row
# run outputs included, at every boot. Unlike the node statements, the preset
# statements take the block ids as a JSON array: with ``= ANY($4::text[])``
# the planner can compare every matching preset row with every LLM node,
# where this form keeps the lookup through the preset's graph.
_PRESET_MOVES = """
    WITH moved AS (
        UPDATE {schema_prefix}"AgentNodeExecutionInputOutput" AS io
        SET "data" = jsonb_set(io."data"::jsonb, $1, to_jsonb(m."replacement"), true)
        FROM {schema_prefix}"AgentPreset" AS p, {schema_prefix}"AgentNode" AS n,
            jsonb_each_text(($2)::jsonb) AS m("stored", "replacement")
        WHERE io."agentPresetId" IS NOT NULL
        AND io."agentPresetId" = p."id"
        AND n."agentGraphId" = p."agentGraphId"
        AND n."agentGraphVersion" = p."agentGraphVersion"
        AND io."name" = ($3)::text || split_part(n."id", '-', 1)
        AND n."agentBlockId" IN (SELECT jsonb_array_elements_text(($4)::jsonb))
        AND io."data"::jsonb ? ($5)::text
        AND io."data"::jsonb->>($5)::text = m."stored"
        RETURNING m."stored", m."replacement"
    )
    SELECT "stored", "replacement", COUNT(*)::int AS "rows"
    FROM moved
    GROUP BY "stored", "replacement"
    """
_PRESET_CATCH_ALL = """
    UPDATE {schema_prefix}"AgentNodeExecutionInputOutput" AS io
    SET "data" = jsonb_set(io."data"::jsonb, $1, to_jsonb($2), true)
    FROM {schema_prefix}"AgentPreset" AS p, {schema_prefix}"AgentNode" AS n
    WHERE io."agentPresetId" IS NOT NULL
    AND io."agentPresetId" = p."id"
    AND n."agentGraphId" = p."agentGraphId"
    AND n."agentGraphVersion" = p."agentGraphVersion"
    AND io."name" = ($3)::text || split_part(n."id", '-', 1)
    AND n."agentBlockId" IN (SELECT jsonb_array_elements_text(($4)::jsonb))
    AND io."data"::jsonb ? ($5)::text
    AND io."data"::jsonb->>($5)::text <> ALL(($6)::text[])
    """


async def migrate_llm_models(fallback: LLMModel):
    """
    Rewrite legacy LLM model values to in-enum equivalents.

    Runs two statements per table and LLMModel field name, each over every
    block with that field:
      1. Family-aware: rewrite every stored spelling of a
         LEGACY_MODEL_MAPPINGS key to its mapped replacement, all of them in
         one statement, so e.g. Claude Opus lands on a newer Opus, not the
         global GPT default.
      2. Catch-all: any value still out-of-enum gets ``fallback``.

    Both run against two tables:
      * ``AgentNode.constantInput`` — saved graph definitions (scoped by
        ``agentBlockId`` because we know the LLMModel field name per block).
      * ``AgentNodeExecutionInputOutput.data`` where ``agentPresetId`` is set —
        a preset's input overrides for one node, the row named with that
        node's ``NODE_INPUT_MASK_PREFIX`` key. A row is rewritten only when its
        node is a block with that LLMModel field: other blocks' own ``model``
        lists (Codex, Stagehand) share values with ``LLMModel``.

    Every API pod awaits this before it serves, so the number of statements
    depends only on the number of LLMModel field names, not on the map or the
    blocks.

    Logs, at INFO, how many nodes and preset overrides moved from each stored
    value to its replacement, so an install's log shows what changed.

    Note: Only updates top level LLMModel SchemaFields of blocks (won't update nested fields).
    """
    logger.info("Migrating LLM models")
    llm_model_fields = find_llm_model_fields()
    if not llm_model_fields:
        return

    rewrites = dumps(_legacy_rewrites())
    llm_model_values = [model.value for model in LLMModel]
    # (stored value, replacement) -> rows moved, indexed by _NODES and _PRESETS
    moved: defaultdict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for path in sorted(set(llm_model_fields.values())):
        block_ids = sorted(b for b, field in llm_model_fields.items() if field == path)
        tables = (
            (_NODES, _NODE_MOVES, _NODE_CATCH_ALL, (block_ids, path)),
            (
                _PRESETS,
                _PRESET_MOVES,
                _PRESET_CATCH_ALL,
                (NODE_INPUT_MASK_PREFIX, dumps(block_ids), path),
            ),
        )
        for kind, moves, catch_all, scope in tables:
            for row in await query_raw_with_schema(moves, [path], rewrites, *scope):
                moved[repr(row["stored"]), row["replacement"]][kind] += row["rows"]
            caught = await execute_raw_with_schema(
                catch_all, [path], fallback.value, *scope, llm_model_values
            )
            moved[_OUTSIDE_LLM_MODEL, fallback.value][kind] += caught

    for (source, target), (nodes, presets) in sorted(moved.items()):
        if nodes or presets:
            logger.info(
                f"LLM model migration moved {nodes} node(s) and {presets} "
                f"preset override(s) from {source} to '{target}'"
            )


def _legacy_rewrites() -> dict[str, str]:
    """``{stored value: replacement}`` for every stored spelling of a
    LEGACY_MODEL_MAPPINGS key. A spelling two keys share keeps the first key's
    replacement. No replacement may itself be a stored spelling: a statement
    matches each row's value as it was before the statement, so a chain would
    move a row only one step per boot."""
    rewrites: dict[str, str] = {}
    for legacy_value, replacement in LEGACY_MODEL_MAPPINGS.items():
        for stored_value in _legacy_value_aliases(legacy_value, replacement):
            rewrites.setdefault(stored_value, replacement.value)
    return rewrites


def find_llm_model_fields() -> dict[str, str]:
    """Return ``{block_id: field_name}`` for every top-level LLMModel field."""
    llm_model_fields: dict[str, str] = {}
    for block_type in get_blocks().values():
        block = block_type()
        for field_name, field in block.input_schema.model_fields.items():
            if is_llm_model_field(field):
                llm_model_fields[block.id] = field_name
    return llm_model_fields


# Simple placeholder class for deleted/missing blocks
class _UnknownBlockBase(Block):
    """
    Placeholder for deleted/missing blocks that inherits from Block
    but uses a name that doesn't end with 'Block' to avoid auto-discovery.
    """

    def __init__(self, block_id: str = "00000000-0000-0000-0000-000000000000"):
        # Initialize with minimal valid Block parameters
        super().__init__(
            id=block_id,
            description=f"Unknown or deleted block (original ID: {block_id})",
            disabled=True,
            input_schema=EmptySchema,
            output_schema=EmptySchema,
            categories=set(),
            contributors=[],
            static_output=False,
            block_type=BlockType.STANDARD,
            webhook_config=None,
        )

    @property
    def name(self):
        return "UnknownBlock"

    async def run(self, input_data, **kwargs):
        """Always yield an error for missing blocks."""
        yield "error", f"Block {self.id} no longer exists"


_HAND_OVER_GRAPHS = """
    UPDATE {schema_prefix}"AgentGraph" SET "userId" = $1
     WHERE "userId" = $2 AND "id" = ANY($3::text[])
"""


async def hand_over_graphs(
    graph_ids: list[str], *, from_user_id: str, to_user_id: str, tx: Prisma
) -> int:
    """Give every version of these graphs to another account, in the caller's
    transaction. Only rows `from_user_id` still owns move. Account erasure
    hands the agents other accounts use to the "deleted user" placeholder
    with this (`account_erasure/shared_agents.py`)."""
    return await execute_raw_with_schema(
        _HAND_OVER_GRAPHS, to_user_id, from_user_id, graph_ids, client=tx
    )


# $1 = who has them, $2 = the graphs, $3 = the orgs they leave, $4 = who takes
# them, $5 and $6 = that account's org and team.
_GRAPHS_LEAVE_ORGS = """
    UPDATE {schema_prefix}"AgentGraph"
       SET "userId" = $4, "ownerType" = 'USER', "organizationId" = $5,
           "teamId" = $6
     WHERE ("userId" = $1 OR "userId" IS NULL) AND "id" = ANY($2::text[])
       AND "organizationId" = ANY($3::text[])
"""


async def move_graphs_out_of_orgs(
    graph_ids: list[str],
    *,
    from_user_id: str,
    leaving: list[str],
    to_user_id: str,
    to_organization_id: str,
    to_team_id: str | None,
    tx: Prisma,
) -> int:
    """Give every version of these graphs in the orgs *leaving* names to
    another account, in its own org and team, in the caller's transaction:
    those `from_user_id` owns, and those a team or one of those orgs owns.
    Account erasure takes the agents others use out of the orgs that go with
    the account this way (`account_erasure/shared_agents.py`)."""
    return await execute_raw_with_schema(
        _GRAPHS_LEAVE_ORGS,
        from_user_id,
        graph_ids,
        leaving,
        to_user_id,
        to_organization_id,
        to_team_id,
        client=tx,
    )


# $1 = who takes them, $2 = who has them, $3 = the graphs, $4 = their org,
# $5 = their team or NULL, $6 = whether they leave that team for the org's home.
_HAND_OVER_GRAPHS_IN_ORG = """
    UPDATE {schema_prefix}"AgentGraph"
       SET "userId" = $1,
           "teamId" = CASE WHEN $6::boolean THEN NULL ELSE "teamId" END
     WHERE "userId" = $2 AND "id" = ANY($3::text[])
       AND "organizationId" = $4 AND "teamId" IS NOT DISTINCT FROM $5::text
"""


async def hand_over_graphs_in_org(
    graph_ids: list[str],
    *,
    from_user_id: str,
    to_user_id: str,
    organization_id: str,
    team_id: str | None,
    to_org_home: bool,
    tx: Prisma,
) -> int:
    """Give every version of these graphs in one org and team to someone
    there, in the caller's transaction; with *to_org_home*, they move to the
    org's home. Only rows `from_user_id` still owns move. Erasing an account
    and removing a member hand the agents others in an org use to someone
    there with this (`account_erasure/shared_agents.py`)."""
    return await execute_raw_with_schema(
        _HAND_OVER_GRAPHS_IN_ORG,
        to_user_id,
        from_user_id,
        graph_ids,
        organization_id,
        team_id,
        to_org_home,
        client=tx,
    )
