from pydantic import BaseModel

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
    SchemaField,
)

from ._api import call_tool
from ._config import automatio


class AutomatioResult(BaseModel):
    title: str
    url: str
    description: str


class AutomatioSearchBlock(Block):
    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = automatio.credentials_field()
        query: str = SchemaField(description="The search query")
        max_results: int = SchemaField(
            description="Maximum number of results to return",
            default=5,
            ge=1,
            le=20,
            advanced=True,
        )
        country: str | None = SchemaField(
            description="Two-letter country code for local results (e.g. de)",
            default=None,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        results: list[AutomatioResult] = SchemaField(
            description="List of search results"
        )
        result: AutomatioResult = SchemaField(description="Each result, one by one")

    def __init__(self):
        super().__init__(
            id="7bdf6683-f82c-45c7-b854-147b0b972667",
            description="Searches the web with Automatio and returns the title, "
            "address and a short preview of each page",
            categories={BlockCategory.SEARCH},
            effect=BlockEffect.READ,
            input_schema=self.Input,
            output_schema=self.Output,
            test_input={
                "credentials": automatio.get_test_credentials().model_dump(),
                "query": "What is AutoGPT?",
            },
            test_credentials=automatio.get_test_credentials(),
            test_output=[
                ("results", lambda x: [r.url for r in x] == ["https://agpt.co"]),
                ("result", lambda x: x.title == "AutoGPT"),
            ],
            test_mock={
                "_search": lambda *args, **kwargs: {
                    "results": [
                        {
                            "title": "AutoGPT",
                            "url": "https://agpt.co",
                            "description": "Build and run agents",
                        }
                    ]
                }
            },
        )

    async def _search(self, credentials: APIKeyCredentials, payload: dict) -> dict:
        return await call_tool(credentials, "web_search", payload)

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        payload = {"query": input_data.query}
        if input_data.country:
            payload["country"] = input_data.country
        data = await self._search(credentials, payload)
        results = [
            AutomatioResult(
                title=item.get("title") or "",
                url=item.get("url") or "",
                description=item.get("description") or "",
            )
            for item in (data.get("results") or [])[: input_data.max_results]
        ]
        yield "results", results
        for result in results:
            yield "result", result
