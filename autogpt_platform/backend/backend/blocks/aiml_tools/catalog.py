"""Blocks that find one of AI/ML API's tools and describe it. Both are free."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from backend.blocks._person import PersonUse
from backend.blocks._platform_credentials import refuse_platform_credentials
from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import call, validate_tool
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    AimlCredentialsInput,
    aiml_credentials_field,
)


class AimlToolPricing(BaseModel):
    """What a run costs. Fields beyond these are passed on as AI/ML API sent them."""

    model_config = ConfigDict(extra="allow")

    type: str | None = Field(default=None, description="How the price is set")
    amount_usd: float | None = Field(
        default=None, description="The listed price of a run in USD"
    )


class AimlTool(BaseModel):
    """One of AI/ML API's tools, as a search lists it."""

    id: str = Field(description="The id to run it by, e.g. 'web/search'")
    name: str | None = Field(default=None, description="Its short name")
    description: str | None = Field(default=None, description="What it does")
    pricing: AimlToolPricing | None = Field(
        default=None, description="What a run costs"
    )


class AimlToolDetails(BaseModel):
    input_schema: dict[str, Any]
    price_usd: float | None = None
    pricing: AimlToolPricing | None = None
    health: Any = None


_TOOLS = TypeAdapter(list[AimlTool])
_DETAILS = TypeAdapter(AimlToolDetails)

TEST_TOOL = AimlTool(
    id="web/search",
    name="web_search",
    description="Search the web and return a list of results",
    pricing=AimlToolPricing(type="tiered", amount_usd=0.0091),
)
TEST_DETAILS = AimlToolDetails(
    input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
    price_usd=0.0091,
    pricing=TEST_TOOL.pricing,
    health="healthy",
)


class AimlToolsSearchBlock(Block):
    person_use = PersonUse.CANT_TELL
    refuses_platform_credentials = True

    class Input(BlockSchemaInput):
        credentials: AimlCredentialsInput = aiml_credentials_field()
        query: str = SchemaField(
            description="What the tool should do, e.g. 'tiktok profile' or 'amazon "
            "reviews'.",
            min_length=1,
        )
        limit: int = SchemaField(
            default=10, ge=1, le=50, description="How many tools to return."
        )

    class Output(BlockSchemaOutput):
        tools: list[AimlTool] = SchemaField(
            description="The matching tools, with what each does and costs."
        )

    def __init__(self):
        super().__init__(
            id="98d9d764-4a9d-47ed-856c-db2a5b47dd32",
            description=(
                "Search AI/ML API's third-party tools (social media, shopping, maps, "
                "SEO, web search, scraping) by what you need done, with prices. Free; "
                "run a tool you find with AI/ML API Tools Run."
            ),
            categories={BlockCategory.SEARCH, BlockCategory.DEVELOPER_TOOLS},
            input_schema=self.Input,
            output_schema=self.Output,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "query": "web search"},
            test_credentials=TEST_CREDENTIALS,
            test_output=[("tools", [TEST_TOOL])],
            test_mock={"search": lambda *args, **kwargs: [TEST_TOOL]},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def search(
        credentials: APIKeyCredentials, query: str, limit: int
    ) -> list[AimlTool]:
        body = {"query": query, "limit": limit}
        return await call(credentials, "POST", "search", _TOOLS, body)

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        refuse_platform_credentials(self, credentials)
        yield "tools", await self.search(
            credentials, input_data.query, input_data.limit
        )


class AimlToolsInspectBlock(Block):
    person_use = PersonUse.CANT_TELL
    refuses_platform_credentials = True

    class Input(BlockSchemaInput):
        credentials: AimlCredentialsInput = aiml_credentials_field()
        tool: str = SchemaField(
            description="The tool's id, e.g. 'web/search', as AI/ML API Tools "
            "Search lists it.",
            min_length=1,
        )

    class Output(BlockSchemaOutput):
        tool: str = SchemaField(description="The tool's id, to pass on to a run.")
        input_schema: dict[str, Any] = SchemaField(
            description="The inputs the tool takes, as a JSON schema."
        )
        price_usd: float = SchemaField(
            description="The listed price of a run in USD. Emitted only when it has one."
        )
        pricing: AimlToolPricing = SchemaField(
            description="How the price is worked out. Emitted only when AI/ML API says."
        )
        health: Any = SchemaField(
            description="How the tool has been working, by AI/ML API's own account. "
            "Emitted only when it says."
        )

    def __init__(self):
        super().__init__(
            id="a82d2baa-461c-4d09-843b-213d5e009a59",
            description=(
                "Look up one of AI/ML API's tools before running it: the inputs it "
                "takes and what a run costs. Free."
            ),
            categories={BlockCategory.SEARCH, BlockCategory.DEVELOPER_TOOLS},
            input_schema=self.Input,
            output_schema=self.Output,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "tool": "web/search"},
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("tool", "web/search"),
                ("input_schema", TEST_DETAILS.input_schema),
                ("price_usd", 0.0091),
                ("pricing", TEST_DETAILS.pricing),
                ("health", "healthy"),
            ],
            test_mock={"inspect": lambda *args, **kwargs: TEST_DETAILS},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def inspect(credentials: APIKeyCredentials, tool: str) -> AimlToolDetails:
        return await call(credentials, "POST", "inspect", _DETAILS, {"tool": tool})

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        refuse_platform_credentials(self, credentials)
        tool = validate_tool(input_data.tool)
        details = await self.inspect(credentials, tool)
        yield "tool", tool
        yield "input_schema", details.input_schema
        if details.price_usd is not None:
            yield "price_usd", details.price_usd
        if details.pricing is not None:
            yield "pricing", details.pricing
        if details.health is not None:
            yield "health", details.health
