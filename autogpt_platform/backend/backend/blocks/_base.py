import inspect
import logging
from abc import ABC, abstractmethod
from enum import Enum
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Generic,
    Literal,
    Optional,
    Self,
    Type,
    TypeAlias,
    TypeVar,
    cast,
    get_args,
    get_origin,
)

import jsonref
from pydantic import BaseModel, Field

from backend.data.block import BlockInput, BlockOutput, BlockOutputEntry
from backend.data.llm_registry.llm_models import (
    is_llm_model_field,
    llm_model_named,
    resolved_model_value,
    retired_model_fallback,
)
from backend.data.model import (
    Credentials,
    CredentialsFieldInfo,
    CredentialsMetaInput,
    NodeExecutionStats,
    SchemaField,
    is_credentials_field_name,
)
from backend.integrations.credential_scope import acting_team_expert
from backend.integrations.providers import ProviderName
from backend.util import json
from backend.util.exceptions import (
    BlockError,
    BlockExecutionError,
    BlockInputError,
    BlockOutputError,
    BlockUnknownError,
    InsufficientBalanceError,
)
from backend.util.settings import Config
from backend.util.text import split_camelcase
from backend.util.type import ConversionError, coerce_inputs_to_schema

from ._person import PersonUse, refusal_for_a_teams_expert
from ._preview import ChangePreview

logger = logging.getLogger(__name__)

# The account behind a file picker: GoogleDriveFile's ``credentials_id`` field
# and its ``_credentials_id`` alias, either of which it accepts.
_PICKER_ACCOUNT_KEYS = frozenset({"_credentials_id", "credentials_id"})

# The LLM model input billing prices: every LLM block names it ``model``, the
# block costs match on it and the cost log names it. A run records the model
# this input runs (``NodeExecutionStats.resolved_model``); the record belongs
# to this input alone.
RECORDED_MODEL_INPUT = "model"

if TYPE_CHECKING:
    from backend.data.execution import ExecutionContext
    from backend.data.model import ContributorDetails

    from ..data.graph import Link

app_config = Config()


BlockTestOutput = BlockOutputEntry | tuple[str, Callable[[Any], bool]]
InputBufferFactory = Callable[[BlockInput], list[Any]]


class InputBuffer(BaseModel):
    sequence: int = 0
    records: list[Any] = Field(default_factory=list)
    blocked: bool = False


# How the copilot ranks a block when it is offered as a capability.  A
# ``service`` block acts on one named integration (Gmail, Linear, ...); a
# ``primitive`` is a generic building block (HTTP, SQL, code, LLM calls) that
# can reach many services and so ranks below a matching service capability.
CapabilityKind = Literal["service", "primitive"]


class BlockEffect(Enum):
    """What running the block does, ranked; declared per block, never derived.

    Undeclared (``None``) means unreadable, which every consumer treats as EXTERNAL.
    """

    NONE = "none"  # pure computation: no network, no disk, no database
    READ = "read"  # fetches or computes; changes nothing
    WORKSPACE = "workspace"  # writes only to the user's workspace or key-value store
    PLATFORM = "platform"  # changes only the user's own objects on the platform
    # Changes something outside the platform where a mistake is cheap and the
    # norms casual: a chat-channel post, a label, a draft, a new record.
    EXTERNAL_JUDGED = "external_judged"
    # Changes something outside the platform that is hard to take back, or reaches
    # people or money in the user's name: an email, a payment, a delete, a public post.
    EXTERNAL = "external"


class BlockType(Enum):
    STANDARD = "Standard"
    INPUT = "Input"
    OUTPUT = "Output"
    NOTE = "Note"
    WEBHOOK = "Webhook"
    WEBHOOK_MANUAL = "Webhook (manual)"
    AGENT = "Agent"
    AI = "AI"
    AYRSHARE = "Ayrshare"
    HUMAN_IN_THE_LOOP = "Human In The Loop"
    MCP_TOOL = "MCP Tool"


class BlockCategory(Enum):
    AI = "Block that leverages AI to perform a task."
    SOCIAL = "Block that interacts with social media platforms."
    TEXT = "Block that processes text data."
    SEARCH = "Block that searches or extracts information from the internet."
    BASIC = "Block that performs basic operations."
    INPUT = "Block that interacts with input of the graph."
    OUTPUT = "Block that interacts with output of the graph."
    LOGIC = "Programming logic to control the flow of your agent"
    COMMUNICATION = "Block that interacts with communication platforms."
    DEVELOPER_TOOLS = "Developer tools such as GitHub blocks."
    DATA = "Block that interacts with structured data."
    HARDWARE = "Block that interacts with hardware."
    AGENT = "Block that interacts with other agents."
    CRM = "Block that interacts with CRM services."
    SAFETY = (
        "Block that provides AI safety mechanisms such as detecting harmful content"
    )
    PRODUCTIVITY = "Block that helps with productivity"
    ISSUE_TRACKING = "Block that helps with issue tracking"
    MULTIMEDIA = "Block that interacts with multimedia content"
    MARKETING = "Block that helps with marketing"

    def dict(self) -> dict[str, str]:
        return {"category": self.name, "description": self.value}


class BlockCostType(str, Enum):
    # RUN       : cost_amount credits per run.
    # BYTE      : cost_amount credits per byte of input data.
    # SECOND    : cost_amount credits per cost_divisor walltime seconds.
    # ITEMS     : cost_amount credits per cost_divisor items (from stats).
    # COST_USD  : cost_amount credits per USD of stats.provider_cost.
    # TOKENS    : per-(model, provider) rate table lookup; see TOKEN_COST.
    RUN = "run"
    BYTE = "byte"
    SECOND = "second"
    ITEMS = "items"
    COST_USD = "cost_usd"
    TOKENS = "tokens"

    @property
    def is_dynamic(self) -> bool:
        """Real charge is computed post-flight from stats.

        Dynamic types (SECOND/ITEMS/COST_USD/TOKENS) return 0 pre-flight and
        settle against stats via charge_reconciled_usage once the block runs.
        """
        return self in _DYNAMIC_COST_TYPES


_DYNAMIC_COST_TYPES: frozenset[BlockCostType] = frozenset(
    {
        BlockCostType.SECOND,
        BlockCostType.ITEMS,
        BlockCostType.COST_USD,
        BlockCostType.TOKENS,
    }
)


class TokenRateDisplay(BaseModel):
    """Public per-1M-token USD rates surfaced to the builder UI.

    Populated only on LLM block costs whose model has a TOKEN_COST rate.
    cache_* fields are set only when the provider publishes a distinct
    cached-token rate (Anthropic). Display-only — billing always uses the
    internal credit math in `BlockCost.cost_amount`.
    """

    input_usd_per_1m: float = Field(ge=0)
    output_usd_per_1m: float = Field(ge=0)
    cache_read_usd_per_1m: Optional[float] = Field(default=None, ge=0)
    cache_creation_usd_per_1m: Optional[float] = Field(default=None, ge=0)


class BlockCost(BaseModel):
    cost_amount: int
    cost_filter: BlockInput
    cost_type: BlockCostType
    # cost_divisor: interpret cost_amount as "credits per cost_divisor units".
    # Only meaningful for SECOND / ITEMS. TOKENS routes through TOKEN_COST
    # rate tables (per-model input/output/cache pricing) and ignores
    # cost_divisor entirely. Defaults to 1 so existing RUN/BYTE entries stay
    # point-wise. Example: cost_amount=1, cost_divisor=10 under SECOND means
    # "1 credit per 10 seconds of walltime".
    cost_divisor: int = 1
    # LLM-specific display rate card. None on non-LLM blocks and on LLM
    # entries whose model isn't in TOKEN_COST yet (those render
    # "Pay-as-you-go" / flat-tier).
    token_rate: Optional[TokenRateDisplay] = None
    # SECOND / ITEMS / COST_USD: credits held before a run whose inputs don't bound
    # its usage (``Block.max_usage``), settled against the real cost afterwards.
    max_cost: Optional[int] = None

    def __init__(
        self,
        cost_amount: int,
        cost_type: BlockCostType = BlockCostType.RUN,
        cost_filter: Optional[BlockInput] = None,
        cost_divisor: int = 1,
        **data: Any,
    ) -> None:
        super().__init__(
            cost_amount=cost_amount,
            cost_filter=cost_filter or {},
            cost_type=cost_type,
            cost_divisor=max(1, cost_divisor),
            **data,
        )

    @property
    def is_free(self) -> bool:
        """Whether this entry can never charge. Every cost type scales
        ``cost_amount`` except TOKENS, which prices from the token rate table."""
        return self.cost_amount == 0 and self.cost_type != BlockCostType.TOKENS


class BlockInfo(BaseModel):
    id: str
    name: str
    inputSchema: dict[str, Any]
    outputSchema: dict[str, Any]
    costs: list[BlockCost]
    description: str
    categories: list[dict[str, str]]
    contributors: list[dict[str, Any]]
    staticOutput: bool
    uiType: str


class BlockSchema(BaseModel):
    cached_jsonschema: ClassVar[dict[str, Any]]

    @classmethod
    def jsonschema(cls) -> dict[str, Any]:
        if cls.cached_jsonschema:
            return cls.cached_jsonschema

        model = jsonref.replace_refs(cls.model_json_schema(), merge_props=True)

        def ref_to_dict(obj):
            if isinstance(obj, dict):
                # OpenAPI <3.1 does not support sibling fields that has a $ref key
                # So sometimes, the schema has an "allOf"/"anyOf"/"oneOf" with 1 item.
                keys = {"allOf", "anyOf", "oneOf"}
                one_key = next((k for k in keys if k in obj and len(obj[k]) == 1), None)
                if one_key:
                    obj.update(obj[one_key][0])

                return {
                    key: ref_to_dict(value)
                    for key, value in obj.items()
                    if not key.startswith("$") and key != one_key
                }
            elif isinstance(obj, list):
                return [ref_to_dict(item) for item in obj]

            return obj

        cls.cached_jsonschema = cast(dict[str, Any], ref_to_dict(model))

        return cls.cached_jsonschema

    @classmethod
    def validate_data(
        cls,
        data: BlockInput,
        exclude_fields: set[str] | None = None,
    ) -> str | None:
        schema = cls.jsonschema()
        if exclude_fields:
            # Drop the excluded fields from both the properties and the
            # ``required`` list so jsonschema doesn't flag them as missing.
            # Used by the dry-run path to skip credentials validation while
            # still validating the remaining block inputs.
            schema = {
                **schema,
                "properties": {
                    k: v
                    for k, v in schema.get("properties", {}).items()
                    if k not in exclude_fields
                },
                "required": [
                    r for r in schema.get("required", []) if r not in exclude_fields
                ],
            }
            data = {k: v for k, v in data.items() if k not in exclude_fields}
        return json.validate_with_jsonschema(
            schema=schema,
            data={k: v for k, v in data.items() if v is not None},
        )

    @classmethod
    def get_mismatch_error(
        cls, data: BlockInput, exclude_fields: set[str] | None = None
    ) -> str | None:
        return cls.validate_data(data, exclude_fields=exclude_fields)

    # JSON-schema keywords whose violations are NOT already prevented at the
    # widget level (number bounds and length bounds are bypassable by typing
    # or pasting). ``enum``/``const`` come from dropdowns and ``pattern``/
    # ``multipleOf``/``type`` are enforced by custom render rules, so leaving
    # them out avoids surfacing errors the user can't actually trigger.
    _INLINE_FIELD_ERROR_KEYWORDS: ClassVar[frozenset[str]] = frozenset(
        {
            "minimum",
            "maximum",
            "exclusiveMinimum",
            "exclusiveMaximum",
            "minLength",
            "maxLength",
            "minItems",
            "maxItems",
        }
    )

    @classmethod
    def get_field_errors(cls, data: BlockInput) -> dict[str, str]:
        """
        Validate ``data`` against this schema and return per-field errors for
        violations that are not already blocked by the form widget — i.e.
        bound checks the user can bypass by typing/pasting. Lets these surface
        inline on the offending block field via the standard ``node_errors``
        path, rather than as a single string raised at execute time.
        """
        schema = _bound_checks(cls.jsonschema(), cls._INLINE_FIELD_ERROR_KEYWORDS)
        validator_cls = json.bounded_validator_for(schema)
        errors: dict[str, str] = {}
        for field, field_schema in schema.get("properties", {}).items():
            if data.get(field) is None:
                continue
            # Only the first is shown, and a list can hold one per item.
            error = next(validator_cls(field_schema).iter_errors(data[field]), None)
            if error is not None:
                errors[field] = error.message
        return errors

    @classmethod
    def get_field_schema(cls, field_name: str) -> dict[str, Any]:
        model_schema = cls.jsonschema().get("properties", {})
        if not model_schema:
            raise ValueError(f"Invalid model schema {cls}")

        property_schema = model_schema.get(field_name)
        if not property_schema:
            raise ValueError(f"Invalid property name {field_name}")

        return property_schema

    @classmethod
    def validate_field(cls, field_name: str, data: BlockInput) -> str | None:
        """
        Validate the data against a specific property (one of the input/output name).
        Returns the validation error message if the data does not match the schema.
        """
        property_schema = cls.get_field_schema(field_name)
        return json.validate_with_jsonschema(
            property_schema, json.to_dict(data), field_name=field_name
        )

    @classmethod
    def get_fields(cls) -> set[str]:
        return set(cls.model_fields.keys())

    @classmethod
    def get_required_fields(cls) -> set[str]:
        return {
            field
            for field, field_info in cls.model_fields.items()
            if field_info.is_required()
        }

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs):
        """Validates the schema definition. Rules:
        - Fields with annotation `CredentialsMetaInput` MUST be
          named `credentials` or `*_credentials`
        - Fields named `credentials` or `*_credentials` MUST be
          of type `CredentialsMetaInput`
        """
        super().__pydantic_init_subclass__(**kwargs)

        # Reset cached JSON schema to prevent inheriting it from parent class
        cls.cached_jsonschema = {}

        credentials_fields = cls.get_credentials_fields()

        for field_name in cls.get_fields():
            if is_credentials_field_name(field_name):
                if field_name not in credentials_fields:
                    raise TypeError(
                        f"Credentials field '{field_name}' on {cls.__qualname__} "
                        f"is not of type {CredentialsMetaInput.__name__}"
                    )

                CredentialsMetaInput.validate_credentials_field_schema(
                    cls.get_field_schema(field_name), field_name
                )

            elif field_name in credentials_fields:
                raise KeyError(
                    f"Credentials field '{field_name}' on {cls.__qualname__} "
                    "has invalid name: must be 'credentials' or *_credentials"
                )

    @classmethod
    def get_credentials_fields(cls) -> dict[str, type[CredentialsMetaInput]]:
        result = {}
        for field_name, info in cls.model_fields.items():
            annotation = info.annotation
            # Conditional credentials can be nullable at runtime while their
            # JSON schema remains the credential object shape. Inspect union
            # members so those fields are still discovered and validated.
            candidates = [annotation, *get_args(annotation)]

            credentials_model = next(
                (
                    candidate
                    for candidate in candidates
                    if inspect.isclass(candidate)
                    and issubclass(
                        get_origin(candidate) or candidate,
                        CredentialsMetaInput,
                    )
                ),
                None,
            )
            if credentials_model is not None:
                result[field_name] = credentials_model
        return result

    @classmethod
    def get_auto_credentials_fields(cls) -> dict[str, dict[str, Any]]:
        """
        Get fields that have auto_credentials metadata (e.g., GoogleDriveFileInput).

        Returns a dict mapping kwarg_name -> {field_name, auto_credentials_config}

        Raises:
            ValueError: If multiple fields have the same kwarg_name, as this would
                cause silent overwriting and only the last field would be processed.
        """
        result: dict[str, dict[str, Any]] = {}
        schema = cls.jsonschema()
        properties = schema.get("properties", {})

        for field_name, field_schema in properties.items():
            auto_creds = field_schema.get("auto_credentials")
            if auto_creds:
                kwarg_name = auto_creds.get("kwarg_name", "credentials")
                if kwarg_name in result:
                    raise ValueError(
                        f"Duplicate auto_credentials kwarg_name '{kwarg_name}' "
                        f"in fields '{result[kwarg_name]['field_name']}' and "
                        f"'{field_name}' on {cls.__qualname__}"
                    )
                result[kwarg_name] = {
                    "field_name": field_name,
                    "config": auto_creds,
                }
        return result

    @classmethod
    def get_credentials_fields_info(cls) -> dict[str, CredentialsFieldInfo]:
        result = {}

        # Regular credentials fields
        for field_name in cls.get_credentials_fields().keys():
            result[field_name] = CredentialsFieldInfo.model_validate(
                cls.get_field_schema(field_name), by_alias=True
            )

        # Auto-generated credentials fields (from GoogleDriveFileInput etc.)
        for kwarg_name, info in cls.get_auto_credentials_fields().items():
            config = info["config"]
            # Build a schema-like dict that CredentialsFieldInfo can parse
            auto_schema = {
                "credentials_provider": [config.get("provider", "google")],
                "credentials_types": [config.get("type", "oauth2")],
                "credentials_scopes": config.get("scopes"),
                "is_auto_credential": True,
                "input_field_name": info["field_name"],
            }
            result[kwarg_name] = CredentialsFieldInfo.model_validate(
                auto_schema, by_alias=True
            )

        return result

    @classmethod
    def get_input_defaults(cls, data: BlockInput) -> BlockInput:
        return data  # Return as is, by default.

    @classmethod
    def fill_omitted_input(cls, data: BlockInput) -> BlockInput:
        """*data* with the inputs this schema fills from the others when a saved
        node, a link or a call leaves them out, before the schema's defaults: as
        given, by default. Applied where a saved node is read (``NodeModel.from_db``,
        after its own-model replacements), priced (``_with_schema_defaults``) and
        run (``Block._execute``)."""
        return data

    @classmethod
    def get_missing_links(cls, data: BlockInput, links: list["Link"]) -> set[str]:
        input_fields_from_nodes = {link.sink_name for link in links}
        return input_fields_from_nodes - set(data)

    @classmethod
    def get_missing_input(cls, data: BlockInput) -> set[str]:
        return cls.get_required_fields() - set(data)


# Keywords that pass a subschema's errors up as they are; any other keyword
# fails only with an error of its own, which get_field_errors never reports.
_SUBSCHEMA_MAPS = frozenset({"properties", "patternProperties", "dependentSchemas"})
_SUBSCHEMAS = frozenset(
    {"items", "prefixItems", "allOf", "additionalProperties", "propertyNames"}
    | {"then", "else"}
)


def _bound_checks(schema: Any, keywords: frozenset[str]) -> Any:
    """*schema* reduced to the *keywords* checks and the subschemas leading to
    them, in its own key order, which sets the error reported first. `if` stays
    whole: its condition is judged in full."""
    if not isinstance(schema, dict):
        return {}
    reduced: dict[str, Any] = {}
    for key, value in schema.items():
        if key in keywords or key == "if":
            reduced[key] = value
        elif key in _SUBSCHEMA_MAPS and isinstance(value, dict):
            reduced[key] = {k: _bound_checks(v, keywords) for k, v in value.items()}
        elif key in _SUBSCHEMAS and isinstance(value, list):
            reduced[key] = [_bound_checks(v, keywords) for v in value]
        elif key in _SUBSCHEMAS and isinstance(value, dict):
            reduced[key] = _bound_checks(value, keywords)

    # Drop what checks nothing, so a list without bounds is not walked item by item,
    # but keep the property names additionalProperties tells its keys apart by.
    names_needed = bool(reduced.get("additionalProperties"))
    for key, value in list(reduced.items()):
        if key in _SUBSCHEMA_MAPS and not (names_needed and key != "dependentSchemas"):
            value = reduced[key] = {k: v for k, v in value.items() if v}
        if value == {} and key != "if":
            del reduced[key]
    if "then" not in reduced and "else" not in reduced:
        reduced.pop("if", None)
    return reduced


class BlockSchemaInput(BlockSchema):
    """
    Base schema class for block inputs.
    All block input schemas should extend this class for consistency.
    """

    @classmethod
    def from_execution_input(cls, data: BlockInput) -> Self:
        """A null pin leaves the field at its schema default, including on replay."""
        return cls(**{k: v for k, v in data.items() if v is not None})


class BlockSchemaOutput(BlockSchema):
    """
    Base schema class for block outputs that includes a standard error field.
    All block output schemas should extend this class to ensure consistent error handling.
    """

    error: str = SchemaField(
        description="Error message if the operation failed", default=""
    )


BlockSchemaInputType = TypeVar("BlockSchemaInputType", bound=BlockSchemaInput)
BlockSchemaOutputType = TypeVar("BlockSchemaOutputType", bound=BlockSchemaOutput)


class EmptyInputSchema(BlockSchemaInput):
    pass


class EmptyOutputSchema(BlockSchemaOutput):
    pass


# For backward compatibility - will be deprecated
EmptySchema = EmptyOutputSchema


class BlockManualWebhookConfig(BaseModel):
    """
    Configuration model for webhook-triggered blocks on which
    the user has to manually set up the webhook at the provider.
    """

    provider: ProviderName
    """The service provider that the webhook connects to"""

    webhook_type: str
    """
    Identifier for the webhook type. E.g. GitHub has repo and organization level hooks.

    Only for use in the corresponding `WebhooksManager`.
    """

    event_filter_input: str = ""
    """
    Name of the block's event filter input.
    Leave empty if the corresponding webhook doesn't have distinct event/payload types.
    """

    event_format: str = "{event}"
    """
    Template string for the event(s) that a block instance subscribes to.
    Applied individually to each event selected in the event filter input.

    Example: `"pull_request.{event}"` -> `"pull_request.opened"`
    """


class BlockWebhookConfig(BlockManualWebhookConfig):
    """
    Configuration model for webhook-triggered blocks for which
    the webhook can be automatically set up through the provider's API.
    """

    resource_format: str
    """
    Template string for the resource that a block instance subscribes to.
    Fields will be filled from the block's inputs (except `payload`).

    Example: `f"{repo}/pull_requests"` (note: not how it's actually implemented)

    Only for use in the corresponding `WebhooksManager`.
    """


# Default wall-clock cap on a single block-run invocation. Leaf compute blocks
# inherit this; coordination blocks (AgentExecutor, Otto) override their
# instance attribute to None to opt out. The executor consults
# `block.execution_timeout_seconds` and only wraps `run` in `wait_for` when
# the value is not None.
DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS: int = 30 * 60

# How long a block run on its own, outside a workflow, may take; a block whose own
# work takes longer sets a longer `direct_run_timeout_seconds` (see rate-limits.md).
DEFAULT_DIRECT_RUN_TIMEOUT_SECONDS: int = 300


class Block(ABC, Generic[BlockSchemaInputType, BlockSchemaOutputType]):
    _optimized_description: ClassVar[str | None] = None
    execution_timeout_seconds: int | None = DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS
    direct_run_timeout_seconds: ClassVar[int] = DEFAULT_DIRECT_RUN_TIMEOUT_SECONDS
    # The block keeps what it creates in the vendor account behind its key, so
    # it can't run on the platform's shared keys (a "Use Credits for X" system
    # credential or an SDK ``<provider>-default``). Graph validation refuses
    # those keys for it up front and the builder doesn't auto-select one; the
    # block's own ``refuse_platform_credentials`` call in ``run`` is the
    # backstop. See ``backend.blocks._platform_credentials``.
    refuses_platform_credentials: ClassVar[bool] = False
    # A switched-off block's next step for the person who still has it in a
    # workflow, e.g. which block replaces it. Read by ``disabled_message``.
    disabled_hint: ClassVar[str | None] = None
    # What the block does with the person it runs for: set it on a new block, or an
    # expert a team owns is refused it (``_person.py``).
    person_use: ClassVar[PersonUse | None] = None

    def __init__(
        self,
        id: str = "",
        description: str = "",
        contributors: list["ContributorDetails"] = [],
        categories: set[BlockCategory] | None = None,
        input_schema: Type[BlockSchemaInputType] = EmptyInputSchema,
        output_schema: Type[BlockSchemaOutputType] = EmptyOutputSchema,
        test_input: BlockInput | list[BlockInput] | None = None,
        test_output: BlockTestOutput | list[BlockTestOutput] | None = None,
        test_mock: dict[str, Any] | None = None,
        test_credentials: Optional[Credentials | dict[str, Credentials]] = None,
        disabled: bool = False,
        static_output: bool = False,
        block_type: BlockType = BlockType.STANDARD,
        webhook_config: Optional[BlockWebhookConfig | BlockManualWebhookConfig] = None,
        capability_kind: CapabilityKind | None = None,
        effect: BlockEffect | None = None,
        display_name: str | None = None,
    ):
        """
        Initialize the block with the given schema.

        Args:
            id: The unique identifier for the block, this value will be persisted in the
                DB. So it should be a unique and constant across the application run.
                Use the UUID format for the ID.
            description: The description of the block, explaining what the block does.
            contributors: The list of contributors who contributed to the block.
            input_schema: The schema, defined as a Pydantic model, for the input data.
            output_schema: The schema, defined as a Pydantic model, for the output data.
            test_input: The list or single sample input data for the block, for testing.
            test_output: The list or single expected output if the test_input is run.
            test_mock: function names on the block implementation to mock on test run.
            disabled: If the block is disabled, it will not be available for execution.
            static_output: Whether the output links of the block are static by default.
            capability_kind: How the copilot ranks this block as a capability.
                Defaults to ``service`` when the block's credentials name exactly
                one provider and ``primitive`` otherwise; set it explicitly on
                provider-backed generic blocks (code sandboxes, SQL, HTTP).
            effect: What running the block does; see BlockEffect.
            display_name: The block's name as people read it, e.g. "Create
                Airtable table". Undeclared, it is read off the class name.
        """
        self.id = id
        self.input_schema = input_schema
        self.output_schema = output_schema
        self.test_input = test_input
        self.test_output = test_output
        self.test_mock = test_mock
        self.test_credentials = test_credentials
        self.description = description
        self.categories = categories or set()
        self.contributors = contributors or set()
        self.disabled = disabled
        self.static_output = static_output
        self.block_type = block_type
        self.webhook_config = webhook_config
        self._capability_kind: CapabilityKind | None = capability_kind
        self.effect = effect
        self._display_name = display_name
        # Read from ClassVar set by initialize_blocks()
        self.optimized_description: str | None = type(self)._optimized_description
        self.execution_stats: NodeExecutionStats = NodeExecutionStats()

        if self.webhook_config:
            if isinstance(self.webhook_config, BlockWebhookConfig):
                # Enforce presence of credentials field on auto-setup webhook blocks
                if not (cred_fields := self.input_schema.get_credentials_fields()):
                    raise TypeError(
                        "credentials field is required on auto-setup webhook blocks"
                    )
                # Disallow multiple credentials inputs on webhook blocks
                elif len(cred_fields) > 1:
                    raise ValueError(
                        "Multiple credentials inputs not supported on webhook blocks"
                    )

                self.block_type = BlockType.WEBHOOK
            else:
                self.block_type = BlockType.WEBHOOK_MANUAL

            # Enforce shape of webhook event filter, if present
            if self.webhook_config.event_filter_input:
                event_filter_field = self.input_schema.model_fields[
                    self.webhook_config.event_filter_input
                ]
                if not (
                    isinstance(event_filter_field.annotation, type)
                    and issubclass(event_filter_field.annotation, BaseModel)
                    and all(
                        field.annotation is bool
                        for field in event_filter_field.annotation.model_fields.values()
                    )
                ):
                    raise NotImplementedError(
                        f"{self.name} has an invalid webhook event selector: "
                        "field must be a BaseModel and all its fields must be boolean"
                    )

            # Enforce presence of 'payload' input
            if "payload" not in self.input_schema.model_fields:
                raise TypeError(
                    f"{self.name} is webhook-triggered but has no 'payload' input"
                )

            # Disable webhook-triggered block if webhook functionality not available
            if not app_config.platform_base_url:
                self.disabled = True

    @abstractmethod
    async def run(self, input_data: BlockSchemaInputType, **kwargs) -> BlockOutput:
        """
        Run the block with the given input data.
        Args:
            input_data: The input data with the structure of input_schema.

        Kwargs: Currently 14/02/2025 these include
            graph_id: The ID of the graph.
            node_id: The ID of the node.
            graph_exec_id: The ID of the graph execution.
            node_exec_id: The ID of the node execution.
            user_id: The ID of the user.

        Returns:
            A Generator that yields (output_name, output_data).
            output_name: One of the output name defined in Block's output_schema.
            output_data: The data for the output_name, matching the defined schema.
        """
        # --- satisfy the type checker, never executed -------------
        if False:  # noqa: SIM115
            yield "name", "value"  # pyright: ignore[reportMissingYield]
        raise NotImplementedError(f"{self.name} does not implement the run method.")

    async def run_once(
        self, input_data: BlockSchemaInputType, output: str, **kwargs
    ) -> Any:
        async for item in self.run(input_data, **kwargs):
            name, data = item
            if name == output:
                return data
        raise ValueError(f"{self.name} did not produce any output for {output}")

    def merge_stats(self, stats: NodeExecutionStats) -> NodeExecutionStats:
        self.execution_stats += stats
        return self.execution_stats

    @staticmethod
    def input_buffer_factory(inputs: BlockInput) -> InputBufferFactory | None:
        """Opt in to ordered execution and map each pending input to its records."""
        return None

    def max_usage(self, input_data: BlockInput) -> NodeExecutionStats | None:
        """The most usage one run with *input_data* can report, for a block priced
        on its usage (SECOND, ITEMS, COST_USD); None when its inputs don't bound it."""
        return None

    def walltime_bound(self, seconds: float | None) -> NodeExecutionStats | None:
        """A ``max_usage`` for a block priced per second: *seconds* when positive,
        never past the executor's wall-clock cap, which bounds the run otherwise."""
        cap = self.execution_timeout_seconds
        if seconds is None or seconds <= 0:
            return None if cap is None else NodeExecutionStats(walltime=float(cap))
        return NodeExecutionStats(
            walltime=float(seconds if cap is None else min(seconds, cap))
        )

    @property
    def name(self):
        return self.__class__.__name__

    @property
    def display_name(self) -> str:
        """The block's name as people read it: the one it declares, else its
        class name in words with " Block" dropped, which is how the builder
        titles an undeclared block (``NewBlockMenu/Block.tsx``,
        ``CustomNode/helpers.ts``): ``AirtableCreateTableBlock`` reads
        "Airtable Create Table"."""
        if self._display_name:
            return self._display_name
        return split_camelcase(self.name).removesuffix(" Block")

    def disabled_message(self) -> str:
        """Why a workflow, a run or Otto can't use this block while it is
        switched off, with its ``disabled_hint`` when it has one."""
        message = f'The "{self.display_name}" step is switched off and can\'t run.'
        return f"{message} {self.disabled_hint}" if self.disabled_hint else message

    @property
    def capability_kind(self) -> CapabilityKind:
        """``service`` for a block bound to one integration, else ``primitive``.

        Explicit ``capability_kind`` wins.  Otherwise a block whose credential
        inputs name exactly one provider is a service; blocks with no
        credentials, or with a choice of providers (the LLM blocks), are
        primitives.
        """
        if self._capability_kind is not None:
            return self._capability_kind
        try:
            providers = {
                provider
                for info in self.input_schema.get_credentials_fields_info().values()
                for provider in info.provider
            }
        except Exception:
            # This runs while the block registry is being built, so one block
            # with a malformed credentials schema would otherwise take the
            # whole platform down at startup. "primitive" is the safe read:
            # it only costs this block some ranking weight.
            logger.warning(
                "Could not read credentials for %s; treating it as a primitive",
                self.name,
                exc_info=True,
            )
            return "primitive"
        if len(providers) == 1:
            return "service"
        return "primitive"

    def refuses_platform_credentials_for(self, input_data: BlockInput) -> bool:
        """Whether a run with ``input_data`` refuses the platform's shared keys.

        Override when only some inputs make the block keep or spend something
        in the vendor account; inputs supplied by links at run time aren't in
        ``input_data``, and ``run`` still refuses then.
        """
        return self.refuses_platform_credentials

    def _input_jsonschema(self) -> dict[str, Any]:
        """The input schema, with ``refuses_platform_credentials`` set on each
        credentials field of a block that refuses the platform's shared keys,
        so the frontend doesn't auto-select one for it."""
        schema = self.input_schema.jsonschema()
        if not self.refuses_platform_credentials:
            return schema
        properties = dict(schema.get("properties", {}))
        for name in self.input_schema.get_credentials_fields():
            if name in properties:
                properties[name] = {
                    **properties[name],
                    "refuses_platform_credentials": True,
                }
        return {**schema, "properties": properties}

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "inputSchema": self._input_jsonschema(),
            "outputSchema": self.output_schema.jsonschema(),
            "description": self.description,
            "categories": [category.dict() for category in self.categories],
            "contributors": [
                contributor.model_dump() for contributor in self.contributors
            ],
            "staticOutput": self.static_output,
            "uiType": self.block_type.value,
        }

    def get_info(self) -> BlockInfo:
        from backend.data.credit import get_block_cost

        return BlockInfo(
            id=self.id,
            name=self.name,
            inputSchema=self._input_jsonschema(),
            outputSchema=self.output_schema.jsonschema(),
            costs=get_block_cost(self),
            description=self.description,
            categories=[category.dict() for category in self.categories],
            contributors=[
                contributor.model_dump() for contributor in self.contributors
            ],
            staticOutput=self.static_output,
            uiType=self.block_type.value,
        )

    async def execute(
        self,
        input_data: BlockInput,
        *,
        execution_context: "ExecutionContext",
        **kwargs,
    ) -> BlockOutput:
        try:
            if acting_team_expert() is not None:
                if refusal := refusal_for_a_teams_expert(self):
                    raise ValueError(refusal)
            async for output_name, output_data in self._execute(
                input_data, execution_context=execution_context, **kwargs
            ):
                yield output_name, output_data
        except Exception as ex:
            if isinstance(ex, (BlockError, InsufficientBalanceError)):
                raise
            else:
                raise (
                    BlockExecutionError
                    if isinstance(ex, ValueError)
                    else BlockUnknownError
                )(
                    message=str(ex),
                    block_name=self.name,
                    block_id=self.id,
                ) from ex

    def change_preview(self, input_data: BlockInput) -> ChangePreview | None:
        """What these inputs would create or change in the user's connected
        account, for an approval card to show before the block runs. None
        where the inputs already say it plainly. Reads the model's raw call,
        before validation, so it must not assume any input is well formed."""
        return None

    async def is_block_exec_need_review(
        self,
        input_data: BlockInput,
        *,
        user_id: str,
        node_id: str,
        node_exec_id: str,
        graph_exec_id: str | None,
        graph_id: str | None,
        graph_version: int | None,
        execution_context: "ExecutionContext",
        resumed_from_review: bool = False,
        **kwargs,
    ) -> tuple[bool, BlockInput]:
        """Hold a step dispatched again to the review stored for it: a review
        still waiting holds it, a rejection stops it, and an approval runs it
        with the input the reviewer approved. "Dispatched again" means from
        REVIEW (after a pause) or from RUNNING (after a crash, which can fall
        between marking the step RUNNING and reading its review), so
        ``resumed_from_review`` is also true for a step that never paused. A
        step with no stored review runs on its own input, and this never opens
        a review. Human In The Loop blocks are left alone: they read and open
        their own review in ``run``.

        Returns:
            Tuple of (should_pause, input_data_to_use)
        """
        if not resumed_from_review or self.block_type == BlockType.HUMAN_IN_THE_LOOP:
            return False, input_data

        from backend.blocks.helpers.review import HITLReviewHelper

        decision = await HITLReviewHelper.handle_review_decision(
            input_data=input_data,
            user_id=user_id,
            node_id=node_id,
            node_exec_id=node_exec_id,
            graph_exec_id=graph_exec_id,
            graph_id=graph_id,
            graph_version=graph_version,
            block_name=self.name,
            editable=True,
            organization_id=execution_context.organization_id,
            team_id=execution_context.team_id,
            ask=False,
        )

        if decision is None:
            # We're awaiting review - pause execution
            return True, input_data

        if not decision.should_proceed:
            # Review was rejected, raise an error to stop execution
            raise BlockExecutionError(
                message=f"Block execution rejected by reviewer: {decision.message}",
                block_name=self.name,
                block_id=self.id,
            )

        # Review was approved - use the potentially modified data
        # ReviewResult.data must be a dict for block inputs
        reviewed_data = decision.review_result.data
        if not isinstance(reviewed_data, dict):
            raise BlockExecutionError(
                message=f"Review data must be a dict for block input, got {type(reviewed_data).__name__}",
                block_name=self.name,
                block_id=self.id,
            )
        if reviewed_data == input_data:
            # No stored review, or an approval with nothing changed: the
            # run's own input, already coerced, runs as it is.
            return False, input_data
        return False, self._approved_input(input_data, reviewed_data)

    def _approved_input(
        self, input_data: BlockInput, reviewed_data: dict[str, Any]
    ) -> BlockInput:
        """The input as the reviewer approved it.

        The reviewer's payload decides every field they could edit, and a
        field they removed stays removed. Fields a reviewer can't edit,
        credentials and secrets, plus the account behind a file picker, come
        from this run's own input: the payload was stored before the run
        resolved them (a chat's resume injects its credentials afterwards).
        The result is coerced like the input was.
        """
        properties = self.input_schema.jsonschema().get("properties", {})
        kept = {
            name
            for name, prop in properties.items()
            if "credentials_provider" in prop or prop.get("secret")
        }
        approved = {k: v for k, v in reviewed_data.items() if k not in kept}
        approved |= {k: v for k, v in input_data.items() if k in kept}
        for auto in self.input_schema.get_auto_credentials_fields().values():
            field = auto["field_name"]
            edited, own = approved.get(field), input_data.get(field)
            if not isinstance(edited, dict):
                continue
            pinned = {k: v for k, v in edited.items() if k not in _PICKER_ACCOUNT_KEYS}
            if isinstance(own, dict):
                pinned |= {k: v for k, v in own.items() if k in _PICKER_ACCOUNT_KEYS}
            approved[field] = pinned
        try:
            coerce_inputs_to_schema(approved, self.input_schema)
        except ConversionError as e:
            raise BlockInputError(
                message=f"The approved input is invalid: {e}",
                block_name=self.name,
                block_id=self.id,
            ) from e
        return approved

    def with_retired_models_replaced(
        self, input_data: BlockInput, resolved_model: str | None
    ) -> BlockInput:
        """*input_data* with each LLM model replaced by the model this block
        runs, and is billed for, in its place.

        A run keeps the model it started on. *resolved_model* is the model a
        run recorded when it started (``NodeExecutionStats.resolved_model``,
        see ``_record_resolved_model``): given it, it is the run's model for
        the input it was read from, ``RECORDED_MODEL_INPUT``, so the run's
        settlement, cost log and usage record price and name the model it
        ran, on whatever date they read it. Given None, for a run that hasn't
        started or recorded none, and for any other ``LLMModel`` input, a
        model the catalog has switched off, and names a fallback for, is
        replaced by that fallback once the model's shutdown date, if it has
        one, has come: the model a run starting now runs. Returns
        *input_data* itself when no value changes."""
        started_on = llm_model_named(resolved_model)
        replaced = {
            name: runs.value
            for name, field in self.input_schema.model_fields.items()
            if is_llm_model_field(field)
            and (
                runs := (
                    started_on
                    if started_on is not None and name == RECORDED_MODEL_INPUT
                    else retired_model_fallback(input_data.get(name))
                )
            )
            is not None
            and runs.value != input_data.get(name)
        }
        return {**input_data, **replaced} if replaced else input_data

    def _record_resolved_model(self, input_data: BlockInput) -> None:
        """Record the model this run's ``RECORDED_MODEL_INPUT`` input runs,
        resolved as it starts, in its stats (``resolved_model``): the run's
        settlement, cost log and usage record price and name it, whatever the
        date when they read it, and the node's stats show it, while its
        recorded inputs keep the stored model.

        The record belongs to that one input, and is applied to it alone, so
        a block with a second ``LLMModel`` input can't have that input's model
        priced as this one. No block has one:
        ``test_a_blocks_only_llm_model_input_is_the_one_its_run_records``."""
        field = self.input_schema.model_fields.get(RECORDED_MODEL_INPUT)
        if field is None or not is_llm_model_field(field):
            return
        value = input_data.get(RECORDED_MODEL_INPUT)
        if value is None and not field.is_required():
            value = field.get_default(call_default_factory=True)
        if (model := llm_model_named(value)) is not None:
            self.execution_stats.resolved_model = model.value

    async def _execute(
        self,
        input_data: BlockInput,
        *,
        execution_context: "ExecutionContext",
        resumed_from_review: bool = False,
        **kwargs,
    ) -> BlockOutput:
        # Only a workflow step dispatched again, after a review pause or after
        # a crash mid-step, can have a stored review to honour. Direct block
        # execution (e.g. from the /blocks/{id}/execute API) has no graph
        # context and never paused. A transition path: outside Human In The
        # Loop blocks, which read their own, only steps paused by the removed
        # per-block review store one. Once none is left in REVIEW, this check
        # and the executor's marker can go.
        if resumed_from_review and execution_context.graph_exec_id is not None:
            should_pause, input_data = await self.is_block_exec_need_review(
                input_data,
                execution_context=execution_context,
                resumed_from_review=True,
                **kwargs,
            )
            if should_pause:
                return

        serving = self.with_retired_models_replaced(input_data, resolved_model=None)
        if serving is not input_data:
            # One line per run: it carries the node execution id, and the
            # run's recorded inputs keep the stored model.
            moved = ", ".join(
                f"{name} {resolved_model_value(input_data[name])} -> {value}"
                for name, value in serving.items()
                if value != input_data.get(name)
            )
            logger.info(
                f"Block {self.name} runs switched-off models' catalog fallbacks "
                f"(node exec {execution_context.node_exec_id}): {moved}"
            )
            input_data = serving
        self._record_resolved_model(input_data)
        input_data = self.input_schema.fill_omitted_input(input_data)

        # Validate the input data (original or reviewer-modified) once.
        # In dry-run mode, credential fields may contain sentinel None values
        # that would fail JSON schema required checks.  We still validate the
        # non-credential fields so blocks that execute for real during dry-run
        # (e.g. AgentExecutorBlock) get proper input validation.
        is_dry_run = execution_context.dry_run
        if is_dry_run:
            # Credential fields may be absent (LLM-built agents often skip
            # wiring them) or nullified earlier in the pipeline. Validate
            # the non-credential inputs against a schema with those fields
            # excluded — stripping only the data while keeping them in the
            # ``required`` list would falsely report ``'credentials' is a
            # required property``.
            cred_field_names = set(self.input_schema.get_credentials_fields().keys())
            if error := self.input_schema.validate_data(
                input_data, exclude_fields=cred_field_names
            ):
                raise BlockInputError(
                    message=f"Unable to execute block with invalid input data: {error}",
                    block_name=self.name,
                    block_id=self.id,
                )
        else:
            if error := self.input_schema.validate_data(input_data):
                raise BlockInputError(
                    message=f"Unable to execute block with invalid input data: {error}",
                    block_name=self.name,
                    block_id=self.id,
                )

        # Ensure auto-credential kwargs are present before we hand off to
        # run(). A missing auto-credential means the upstream field (e.g.
        # a Google Drive picker) didn't embed a _credentials_id, or the
        # executor couldn't resolve it. Without this guard, run() would
        # crash with a TypeError (missing required kwarg) or an opaque
        # AttributeError deep inside the provider SDK.
        #
        # Only raise when the field is ALSO not populated in input_data.
        # ``_acquire_auto_credentials`` intentionally skips setting the
        # kwarg in two legitimate cases — ``_credentials_id`` is ``None``
        # (chained from upstream) or the field is missing from
        # ``input_data`` at prep time (connected from upstream block).
        # In both cases the upstream block is expected to populate the
        # field value by execute time; raising here would break the
        # documented ``AgentGoogleDriveFileInputBlock`` chaining pattern.
        # Dry-run skips because the executor intentionally runs blocks
        # without resolved creds for schema validation.
        if not is_dry_run:
            for (
                kwarg_name,
                info,
            ) in self.input_schema.get_auto_credentials_fields().items():
                kwargs.setdefault(kwarg_name, None)
                if kwargs[kwarg_name] is not None:
                    continue
                # Upstream-chained pattern: the field was populated by a
                # prior node (e.g. AgentGoogleDriveFileInputBlock) whose
                # output carries a resolved ``_credentials_id``.
                # ``_acquire_auto_credentials`` deliberately doesn't set
                # the kwarg in that case because the value isn't available
                # at prep time; the executor fills it in before we reach
                # ``_execute``. Trust it if the ``_credentials_id`` KEY
                # is present — its value may be explicitly ``None`` in
                # the chained case (see sentry thread
                # PRRT_kwDOJKSTjM58sJfA). Checking truthiness here would
                # falsely preempt run() for every valid chained graph
                # that ships ``_credentials_id=None`` in the picker
                # object. Mirror ``_acquire_auto_credentials``'s own
                # skip rule, which treats ``cred_id is None`` as a
                # chained-skip signal.
                field_name = info["field_name"]
                field_value = input_data.get(field_name)
                if isinstance(field_value, dict) and "_credentials_id" in field_value:
                    continue
                raise BlockExecutionError(
                    message=(
                        f"Missing credentials for '{kwarg_name}'. "
                        "Select a file via the picker (which carries "
                        "its credentials), or connect credentials for "
                        "this block."
                    ),
                    block_name=self.name,
                    block_id=self.id,
                )

        # Use the validated input data
        async for output_name, output_data in self.run(
            self.input_schema.from_execution_input(input_data),
            execution_context=execution_context,
            **kwargs,
        ):
            if output_name == "error":
                raise BlockExecutionError(
                    message=output_data, block_name=self.name, block_id=self.id
                )
            if self.block_type == BlockType.STANDARD and (
                error := self.output_schema.validate_field(output_name, output_data)
            ):
                raise BlockOutputError(
                    message=f"Block produced an invalid output data: {error}",
                    block_name=self.name,
                    block_id=self.id,
                )
            yield output_name, output_data

    def is_triggered_by_event_type(
        self, trigger_config: dict[str, Any], event_type: str
    ) -> bool:
        if not self.webhook_config:
            raise TypeError("This method can't be used on non-trigger blocks")
        if not self.webhook_config.event_filter_input:
            return True
        event_filter = trigger_config.get(self.webhook_config.event_filter_input)
        if not event_filter:
            raise ValueError("Event filter is not configured on trigger")
        return event_type in [
            self.webhook_config.event_format.format(event=k)
            for k in event_filter
            if event_filter[k] is True
        ]


# Type alias for any block with standard input/output schemas
AnyBlockSchema: TypeAlias = Block[BlockSchemaInput, BlockSchemaOutput]
