from typing import Any

from backend.data.model import NodeExecutionStats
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

from ._config import firecrawl


class FirecrawlMapWebsiteBlock(Block):
    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = firecrawl.credentials_field()

        url: str = SchemaField(description="The website url to map")

    class Output(BlockSchemaOutput):
        links: list[str] = SchemaField(description="List of URLs found on the website")
        results: list[dict[str, Any]] = SchemaField(
            description="List of search results with url, title, and description"
        )
        error: str = SchemaField(
            description="Error message if the map failed",
            default="",
        )

    def __init__(self):
        super().__init__(
            id="f0f43e2b-c943-48a0-a7f1-40136ca4d3b9",
            description="Firecrawl maps a website to extract all the links.",
            categories={BlockCategory.SEARCH},
            input_schema=self.Input,
            output_schema=self.Output,
            effect=BlockEffect.READ,
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        from firecrawl import FirecrawlApp

        app = FirecrawlApp(api_key=credentials.api_key.get_secret_value())

        # Sync call
        map_result = app.map(
            url=input_data.url,
        )
        # Firecrawl bills 1 credit (~$0.001) per map request.
        self.merge_stats(
            NodeExecutionStats(provider_cost=0.001, provider_cost_type="cost_usd")
        )

        # Convert SearchResult objects to dicts
        results_data = [
            {
                "url": link.url,
                "title": link.title,
                "description": link.description,
            }
            for link in map_result.links
        ]

        yield "links", [link.url for link in map_result.links]
        yield "results", results_data
