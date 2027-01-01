import re
from typing import Any

from backend.blocks._person import PersonUse
from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    NodeExecutionStats,
    SchemaField,
)
from backend.util.exceptions import BlockInputError

from ._api import SEARCH_USD, SerpApiClient, load_example_payload
from ._config import serpapi

ENGINE_PATTERN = re.compile(r"^[a-z0-9_]+$")
# Parameters the block sets itself, async, which returns before the search has
# finished, and json_restrictor, which can leave out the search's status.
RESERVED_PARAMS = frozenset({"api_key", "output", "engine", "async", "json_restrictor"})

MOCK_RESPONSE = load_example_payload("google_news")


class SerpApiEngineSearchBlock(Block):
    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = serpapi.credentials_field(
            description="The SerpApi integration requires an API Key."
        )
        engine: str = SchemaField(
            description="SerpApi engine, e.g. google_news, google_shopping, "
            "google_jobs, google_scholar, youtube or amazon (serpapi.com/search-api)",
            default="google",
            advanced=False,
        )
        query: str = SchemaField(
            description="The search query, sent as q; leave empty for engines "
            "that name it differently and put it in parameters",
            default="",
            advanced=False,
        )
        parameters: dict[str, str] = SchemaField(
            description="Other parameters for the engine, e.g. "
            "{'location': 'Austin, Texas', 'hl': 'en'}",
            default_factory=dict,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        response: dict[str, Any] = SchemaField(
            description="The engine's full JSON response"
        )
        search_id: str = SchemaField(description="SerpApi's ID for this search")

    def __init__(self):
        super().__init__(
            id="2782f274-078e-4be5-9747-d6ea2cfefe66",
            description="Runs a search on any SerpApi engine, such as Google "
            "News, Shopping, Jobs, Scholar, YouTube or Amazon, and returns its JSON",
            categories={BlockCategory.SEARCH, BlockCategory.DATA},
            input_schema=self.Input,
            output_schema=self.Output,
            test_input={
                "credentials": serpapi.get_test_credentials().model_dump(),
                "engine": "google_news",
                "query": "AutoGPT",
            },
            test_credentials=serpapi.get_test_credentials(),
            test_output=[
                ("response", lambda x: len(x["news_results"]) == 2),
                ("search_id", MOCK_RESPONSE["search_metadata"]["id"]),
            ],
            test_mock={"_search": lambda *args, **kwargs: MOCK_RESPONSE},
            effect=BlockEffect.READ,
        )

    async def _search(
        self, credentials: APIKeyCredentials, params: dict[str, str]
    ) -> dict[str, Any]:
        """Calls SerpApi; mocked in the block test."""
        return await SerpApiClient(credentials).search(params)

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        engine = input_data.engine.strip()
        if not ENGINE_PATTERN.fullmatch(engine):
            raise BlockInputError(
                message=f"Unknown engine name: {engine!r}",
                block_name=self.name,
                block_id=self.id,
            )
        params = {
            k: v for k, v in input_data.parameters.items() if k not in RESERVED_PARAMS
        }
        params["engine"] = engine
        if input_data.query:
            params["q"] = input_data.query
        response = await self._search(credentials, params)
        self.merge_stats(
            NodeExecutionStats(provider_cost=SEARCH_USD, provider_cost_type="cost_usd")
        )

        yield "response", response
        metadata = response.get("search_metadata") or {}
        yield "search_id", str(metadata.get("id") or "")
