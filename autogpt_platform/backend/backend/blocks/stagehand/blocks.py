import logging
from datetime import date, datetime, timezone
from enum import Enum

from pydantic import field_validator
from stagehand import AsyncStagehand
from stagehand.types.session_act_params import Options as ActOptions

from backend.blocks.llm import (
    MODEL_METADATA,
    AICredentials,
    AICredentialsField,
    LLMModel,
    ModelMetadata,
)
from backend.blocks.stagehand._config import stagehand as stagehand_provider
from backend.data.block import BlockInput
from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    SchemaField,
)

logger = logging.getLogger(__name__)


class StagehandRecommendedLLMModel(str, Enum):
    """A subset of ``LLMModel`` (canonical home:
    ``backend/data/llm_registry/llm_models.py``, re-exported from
    ``blocks/llm.py``) containing only the models recommended by Stagehand.
    """

    @classmethod
    def _missing_(cls, value: object) -> "StagehandRecommendedLLMModel | None":
        """A node saved on a model this list no longer offers runs on its
        replacement (``_RETIRED_MODELS``)."""
        return _replacement_for(value)

    # OpenAI
    GPT6_1_TERRA = "gpt-6.1-terra"
    GPT6_LUNA = "gpt-6-luna"
    # OpenAI shuts these down on 2027-01-14 (``_RETIRING_MODELS``). Listed
    # until then, so saved nodes, and Otto's edits of them, keep them.
    GPT41 = "gpt-4.1-2025-04-14"
    GPT41_MINI = "gpt-4.1-mini-2025-04-14"

    # Anthropic
    CLAUDE_4_6_SONNET = "claude-sonnet-4-6"

    def runs_as(self) -> "StagehandRecommendedLLMModel":
        """The model a node set to this one runs: its replacement from its
        shutdown date, itself before then and for any current model."""
        scheduled = _RETIRING_MODELS.get(self)
        if scheduled is None:
            return self
        replacement, shutdown_at = scheduled
        return replacement if _today() >= shutdown_at else self

    @property
    def provider_name(self) -> str:
        """
        Returns the provider name for the model in the required format for Stagehand:
        provider/model_name
        """
        model_metadata = MODEL_METADATA[LLMModel(self.value)]
        model_name = self.value

        if len(model_name.split("/")) == 1 and not self.value.startswith(
            model_metadata.provider
        ):
            assert (
                model_metadata.provider != "open_router"
            ), "Logic failed and open_router provider attempted to be prepended to model name! in stagehand/_config.py"
            model_name = f"{model_metadata.provider}/{model_name}"

        logger.error(f"Model name: {model_name}")
        return model_name

    @property
    def provider(self) -> str:
        return MODEL_METADATA[LLMModel(self.value)].provider

    @property
    def metadata(self) -> ModelMetadata:
        return MODEL_METADATA[LLMModel(self.value)]

    @property
    def context_window(self) -> int:
        return MODEL_METADATA[LLMModel(self.value)].context_window

    @property
    def max_output_tokens(self) -> int | None:
        return MODEL_METADATA[LLMModel(self.value)].max_output_tokens


# Models this block offered that their provider has retired, and what a node
# saved on one runs on. Anthropic retires Claude Sonnet 4.5 on 2026-11-30;
# Sonnet 4.6, this block's default, costs the same.
_RETIRED_MODELS: dict[str, StagehandRecommendedLLMModel] = {
    LLMModel.CLAUDE_4_5_SONNET.value: StagehandRecommendedLLMModel.CLAUDE_4_6_SONNET,
}

# Models this block still lists that their provider shuts down on a date, what
# a node set to one runs on from that date, and the date. OpenAI shuts GPT-4.1
# and GPT-4.1 mini down on 2027-01-14; each moves to the nearest GPT-6 tier,
# which costs less. Until then a node runs as it was saved.
_RETIRING_MODELS: dict[
    StagehandRecommendedLLMModel, tuple[StagehandRecommendedLLMModel, date]
] = {
    StagehandRecommendedLLMModel.GPT41: (
        StagehandRecommendedLLMModel.GPT6_1_TERRA,
        date(2027, 1, 14),
    ),
    StagehandRecommendedLLMModel.GPT41_MINI: (
        StagehandRecommendedLLMModel.GPT6_LUNA,
        date(2027, 1, 14),
    ),
}


def _today() -> date:
    return datetime.now(timezone.utc).date()


def _replacement_for(value: object) -> StagehandRecommendedLLMModel | None:
    """The current model a saved retired value runs as; None for any other."""
    return _RETIRED_MODELS.get(value) if isinstance(value, str) else None


class _StagehandInput(BlockSchemaInput):
    @classmethod
    def validate_data(
        cls,
        data: BlockInput,
        exclude_fields: set[str] | None = None,
    ) -> str | None:
        """Check a node saved on a retired model as its replacement: the JSON
        schema lists only the current models, so it would refuse the saved
        value before the ``model`` field resolves it. Works on a copy, so the
        caller's data keeps the saved value."""
        replacement = _replacement_for(data.get("model"))
        if replacement is not None:
            data = {**data, "model": replacement.value}
        return super().validate_data(data, exclude_fields=exclude_fields)

    @field_validator("model", mode="after", check_fields=False)
    @classmethod
    def _run_on_a_current_model(
        cls, model: StagehandRecommendedLLMModel
    ) -> StagehandRecommendedLLMModel:
        return model.runs_as()


class StagehandObserveBlock(Block):
    class Input(_StagehandInput):
        # Browserbase credentials (Stagehand provider) or raw API key
        stagehand_credentials: CredentialsMetaInput = (
            stagehand_provider.credentials_field(
                description="Stagehand/Browserbase API key"
            )
        )
        browserbase_project_id: str = SchemaField(
            description="Browserbase project ID (required if using Browserbase)",
        )
        # Model selection and credentials (provider-discriminated like llm.py)
        model: StagehandRecommendedLLMModel = SchemaField(
            title="LLM Model",
            description="LLM to use for Stagehand (provider is inferred)",
            default=StagehandRecommendedLLMModel.CLAUDE_4_6_SONNET,
            advanced=False,
        )
        model_credentials: AICredentials = AICredentialsField(
            allow_credential_free=False
        )
        url: str = SchemaField(
            description="URL to navigate to.",
        )
        instruction: str = SchemaField(
            description="Natural language description of elements or actions to discover.",
        )
        dom_settle_timeout_ms: int = SchemaField(
            description="Timeout in ms to wait for the DOM to settle after navigation.",
            default=30000,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        selector: str = SchemaField(description="XPath selector to locate element.")
        description: str = SchemaField(description="Human-readable description")
        method: str | None = SchemaField(description="Suggested action method")
        arguments: list[str] | None = SchemaField(
            description="Additional action parameters"
        )

    def __init__(self):
        super().__init__(
            id="d3863944-0eaf-45c4-a0c9-63e0fe1ee8b9",
            description="Find suggested actions for your workflows",
            categories={BlockCategory.AI, BlockCategory.DEVELOPER_TOOLS},
            input_schema=StagehandObserveBlock.Input,
            output_schema=StagehandObserveBlock.Output,
            effect=BlockEffect.READ,
        )

    async def run(
        self,
        input_data: Input,
        *,
        stagehand_credentials: APIKeyCredentials,
        model_credentials: APIKeyCredentials,
        **kwargs,
    ) -> BlockOutput:

        logger.debug(f"OBSERVE: Using model provider {model_credentials.provider}")

        async with AsyncStagehand(
            browserbase_api_key=stagehand_credentials.api_key.get_secret_value(),
            browserbase_project_id=input_data.browserbase_project_id,
            model_api_key=model_credentials.api_key.get_secret_value(),
        ) as client:
            session = await client.sessions.start(
                model_name=input_data.model.provider_name,
                dom_settle_timeout_ms=input_data.dom_settle_timeout_ms,
            )
            try:
                await session.navigate(url=input_data.url)

                observe_response = await session.observe(
                    instruction=input_data.instruction,
                )
                for result in observe_response.data.result:
                    yield "selector", result.selector
                    yield "description", result.description
                    yield "method", result.method
                    yield "arguments", result.arguments
            finally:
                await session.end()


class StagehandActBlock(Block):
    class Input(_StagehandInput):
        # Browserbase credentials (Stagehand provider) or raw API key
        stagehand_credentials: CredentialsMetaInput = (
            stagehand_provider.credentials_field(
                description="Stagehand/Browserbase API key"
            )
        )
        browserbase_project_id: str = SchemaField(
            description="Browserbase project ID (required if using Browserbase)",
        )
        # Model selection and credentials (provider-discriminated like llm.py)
        model: StagehandRecommendedLLMModel = SchemaField(
            title="LLM Model",
            description="LLM to use for Stagehand (provider is inferred)",
            default=StagehandRecommendedLLMModel.CLAUDE_4_6_SONNET,
            advanced=False,
        )
        model_credentials: AICredentials = AICredentialsField(
            allow_credential_free=False
        )
        url: str = SchemaField(
            description="URL to navigate to.",
        )
        action: list[str] = SchemaField(
            description="Action to perform. Suggested actions are: click, fill, type, press, scroll, select from dropdown. For multi-step actions, add an entry for each step.",
        )
        variables: dict[str, str] = SchemaField(
            description="Variables to use in the action. Variables contains data you want the action to use.",
            default_factory=dict,
        )
        dom_settle_timeout_ms: int = SchemaField(
            description="Timeout in ms to wait for the DOM to settle after navigation.",
            default=30000,
            advanced=True,
        )
        timeout_ms: int = SchemaField(
            description="Timeout in ms for each action.",
            default=30000,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        success: bool = SchemaField(
            description="Whether the action was completed successfully"
        )
        message: str = SchemaField(description="Details about the action's execution.")
        action: str = SchemaField(description="Action performed")

    def __init__(self):
        super().__init__(
            id="86eba68b-9549-4c0b-a0db-47d85a56cc27",
            description="Interact with a web page by performing actions on a web page. Use it to build self-healing and deterministic automations that adapt to website chang.",
            categories={BlockCategory.AI, BlockCategory.DEVELOPER_TOOLS},
            input_schema=StagehandActBlock.Input,
            output_schema=StagehandActBlock.Output,
            effect=BlockEffect.EXTERNAL,
        )

    async def run(
        self,
        input_data: Input,
        *,
        stagehand_credentials: APIKeyCredentials,
        model_credentials: APIKeyCredentials,
        **kwargs,
    ) -> BlockOutput:

        logger.debug(f"ACT: Using model provider {model_credentials.provider}")

        async with AsyncStagehand(
            browserbase_api_key=stagehand_credentials.api_key.get_secret_value(),
            browserbase_project_id=input_data.browserbase_project_id,
            model_api_key=model_credentials.api_key.get_secret_value(),
        ) as client:
            session = await client.sessions.start(
                model_name=input_data.model.provider_name,
                dom_settle_timeout_ms=input_data.dom_settle_timeout_ms,
            )
            try:
                await session.navigate(url=input_data.url)

                for action in input_data.action:
                    act_options = ActOptions(
                        variables={k: v for k, v in input_data.variables.items()},
                        timeout=input_data.timeout_ms,
                    )
                    act_response = await session.act(
                        input=action,
                        options=act_options,
                    )
                    result = act_response.data.result
                    yield "success", result.success
                    yield "message", result.message
                    yield "action", result.action_description
            finally:
                await session.end()


class StagehandExtractBlock(Block):
    class Input(_StagehandInput):
        # Browserbase credentials (Stagehand provider) or raw API key
        stagehand_credentials: CredentialsMetaInput = (
            stagehand_provider.credentials_field(
                description="Stagehand/Browserbase API key"
            )
        )
        browserbase_project_id: str = SchemaField(
            description="Browserbase project ID (required if using Browserbase)",
        )
        # Model selection and credentials (provider-discriminated like llm.py)
        model: StagehandRecommendedLLMModel = SchemaField(
            title="LLM Model",
            description="LLM to use for Stagehand (provider is inferred)",
            default=StagehandRecommendedLLMModel.CLAUDE_4_6_SONNET,
            advanced=False,
        )
        model_credentials: AICredentials = AICredentialsField(
            allow_credential_free=False
        )
        url: str = SchemaField(
            description="URL to navigate to.",
        )
        instruction: str = SchemaField(
            description="Natural language description of elements or actions to discover.",
        )
        dom_settle_timeout_ms: int = SchemaField(
            description="Timeout in ms to wait for the DOM to settle after navigation.",
            default=30000,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        extraction: str = SchemaField(description="Extracted data from the page.")

    def __init__(self):
        super().__init__(
            id="fd3c0b18-2ba6-46ae-9339-fcb40537ad98",
            description="Extract structured data from a webpage.",
            categories={BlockCategory.AI, BlockCategory.DEVELOPER_TOOLS},
            input_schema=StagehandExtractBlock.Input,
            output_schema=StagehandExtractBlock.Output,
            effect=BlockEffect.READ,
        )

    async def run(
        self,
        input_data: Input,
        *,
        stagehand_credentials: APIKeyCredentials,
        model_credentials: APIKeyCredentials,
        **kwargs,
    ) -> BlockOutput:

        logger.debug(f"EXTRACT: Using model provider {model_credentials.provider}")

        async with AsyncStagehand(
            browserbase_api_key=stagehand_credentials.api_key.get_secret_value(),
            browserbase_project_id=input_data.browserbase_project_id,
            model_api_key=model_credentials.api_key.get_secret_value(),
        ) as client:
            session = await client.sessions.start(
                model_name=input_data.model.provider_name,
                dom_settle_timeout_ms=input_data.dom_settle_timeout_ms,
            )
            try:
                await session.navigate(url=input_data.url)

                extract_response = await session.extract(
                    instruction=input_data.instruction,
                )
                yield "extraction", str(extract_response.data.result)
            finally:
                await session.end()
