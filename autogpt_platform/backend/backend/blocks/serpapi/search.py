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

from ._api import (
    SEARCH_USD,
    SerpApiClient,
    SerpApiOrganicResult,
    direct_answer,
    load_example_payload,
    organic_results,
)
from ._config import serpapi

MOCK_RESPONSE = load_example_payload("google_answer")


class SerpApiGoogleSearchBlock(Block):
    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = serpapi.credentials_field(
            description="The SerpApi integration requires an API Key."
        )
        query: str = SchemaField(description="The search query")
        location: str = SchemaField(
            description="Where the search should come from, e.g. 'Austin, Texas'",
            default="",
            advanced=True,
        )
        country: str = SchemaField(
            description="Two-letter Google country code (gl), e.g. 'us' or 'de'",
            default="",
            advanced=True,
        )
        language: str = SchemaField(
            description="Two-letter Google language code (hl), e.g. 'en' or 'de'",
            default="",
            advanced=True,
        )
        max_results: int = SchemaField(
            description="Maximum number of organic results to return, from the "
            "first results page",
            default=10,
            ge=1,
            le=10,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        results: list[SerpApiOrganicResult] = SchemaField(
            description="Organic results, in the order Google ranked them"
        )
        result: SerpApiOrganicResult = SchemaField(description="Single organic result")
        answer: str = SchemaField(
            description="The direct answer Google shows above the results"
        )
        context: str = SchemaField(
            description="A formatted string of the results ready for LLMs"
        )

    def __init__(self):
        super().__init__(
            id="d6951bcc-93ee-4d67-80d1-d8546ad5eeb7",
            description="Searches Google with SerpApi and returns the ranked "
            "organic results and Google's direct answer",
            categories={BlockCategory.SEARCH},
            input_schema=self.Input,
            output_schema=self.Output,
            test_input={
                "credentials": serpapi.get_test_credentials().model_dump(),
                "query": "100 usd to eur",
            },
            test_credentials=serpapi.get_test_credentials(),
            test_output=[
                ("results", lambda x: [r.position for r in x] == [1, 2, 3]),
                ("result", lambda x: x.link.startswith("https://")),
                ("result", lambda x: x.link.startswith("https://")),
                ("result", lambda x: x.link.startswith("https://")),
                ("answer", "93.37 Euro"),
                ("context", lambda x: x.count("](https://") == 3),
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
        params = {
            "engine": "google",
            "q": input_data.query,
            "location": input_data.location,
            "gl": input_data.country,
            "hl": input_data.language,
        }
        response = await self._search(
            credentials, {k: v for k, v in params.items() if v}
        )
        self.merge_stats(
            NodeExecutionStats(provider_cost=SEARCH_USD, provider_cost_type="cost_usd")
        )

        results = organic_results(response)[: input_data.max_results]
        yield "results", results
        for result in results:
            yield "result", result
        answer = direct_answer(response)
        if answer:
            yield "answer", answer
        yield "context", "\n\n".join(
            f"[{r.title}]({r.link})\n{r.snippet}" for r in results
        )
