from typing import Any, Literal

from pydantic import SecretStr

from backend.data.model import CredentialsMetaInput
from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsField,
    SchemaField,
)

from ._api import ContextDevAuth, ContextDevClient

ContextDevCredentialsInput = CredentialsMetaInput[
    Literal["contextdev"],
    Literal["api_key"],
]

TEST_CREDENTIALS = APIKeyCredentials(
    id="00000000-0000-0000-0000-000000000001",
    provider="contextdev",
    api_key=SecretStr("ctx_test_key"),
    title="Test Context.dev API Key",
    expires_at=None,
)
TEST_CREDENTIALS_INPUT = {
    "provider": TEST_CREDENTIALS.provider,
    "id": TEST_CREDENTIALS.id,
    "type": TEST_CREDENTIALS.type,
    "title": TEST_CREDENTIALS.title,
}


class ContextDevSearchBlock(Block):
    class Input(BlockSchemaInput):
        auth: ContextDevAuth = SchemaField(
            description=(
                "Authentication mode. Anonymous works with no API key (up to 10 results); "
                "API Key unlocks up to 100 results and higher limits."
            ),
            default=ContextDevAuth.ANONYMOUS,
        )
        credentials: ContextDevCredentialsInput = CredentialsField(
            description="Context.dev API Key (required only when auth is api_key).",
            default=None,
        )
        query: str = SchemaField(
            description="Search query (up to 500 characters).",
            placeholder="What is the latest release of AutoGPT?",
        )
        max_results: int = SchemaField(
            description="Maximum number of results to return (1-10 anonymous, 1-100 with API key).",
            default=5,
            ge=1,
            le=100,
        )
        include_domains: list[str] = SchemaField(
            description="Optional list of domains to include in search results.",
            default_factory=list,
            advanced=True,
        )
        exclude_domains: list[str] = SchemaField(
            description="Optional list of domains to exclude from search results.",
            default_factory=list,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        results: list[dict[str, Any]] = SchemaField(
            description="List of search result objects from Context.dev."
        )
        result: dict[str, Any] = SchemaField(
            description="Each search result emitted individually."
        )
        context: str = SchemaField(
            description="Formatted text summary of all search results."
        )
        request_id: str | None = SchemaField(
            description="Context.dev request ID for debugging."
        )

    def __init__(self):
        super().__init__(
            id="eb7cc9fe-81e4-4e7c-b624-016d33bb106c",
            description="Search the web using Context.dev (works keyless or with an API key).",
            categories={BlockCategory.SEARCH},
            input_schema=ContextDevSearchBlock.Input,
            output_schema=ContextDevSearchBlock.Output,
            test_input={
                "auth": ContextDevAuth.API_KEY,
                "credentials": TEST_CREDENTIALS_INPUT,
                "query": "AutoGPT documentation",
                "max_results": 2,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                (
                    "results",
                    [
                        {
                            "url": "https://docs.agpt.co",
                            "title": "AutoGPT Documentation",
                            "description": "Official AutoGPT docs.",
                        }
                    ],
                ),
                (
                    "result",
                    {
                        "url": "https://docs.agpt.co",
                        "title": "AutoGPT Documentation",
                        "description": "Official AutoGPT docs.",
                    },
                ),
                (
                    "context",
                    "1. AutoGPT Documentation\nURL: https://docs.agpt.co\nOfficial AutoGPT docs.",
                ),
                ("request_id", "req_test_123"),
            ],
            test_mock={
                "_search": lambda *args, **kwargs: (
                    [
                        {
                            "url": "https://docs.agpt.co",
                            "title": "AutoGPT Documentation",
                            "description": "Official AutoGPT docs.",
                        }
                    ],
                    "req_test_123",
                )
            },
        )

    @staticmethod
    def _format_context(results: list[dict[str, Any]]) -> str:
        chunks: list[str] = []
        for idx, item in enumerate(results, start=1):
            lines = [f"{idx}. {item['title']}", f"URL: {item['url']}"]
            if item.get("description"):
                lines.append(item["description"])
            chunks.append("\n".join(lines))
        return "\n\n".join(chunks)

    @staticmethod
    async def _search(
        auth: ContextDevAuth,
        credentials: APIKeyCredentials | None,
        query: str,
        max_results: int,
        include_domains: list[str],
        exclude_domains: list[str],
    ) -> tuple[list[dict[str, Any]], str | None]:
        client = ContextDevClient(auth=auth, credentials=credentials)
        resp = await client.search(
            query=query,
            max_results=max_results,
            include_domains=include_domains or None,
            exclude_domains=exclude_domains or None,
        )
        return [r.to_dict() for r in resp.results], resp.request_id

    async def run(
        self,
        input_data: Input,
        *,
        credentials: APIKeyCredentials | None = None,
        **kwargs,
    ) -> BlockOutput:
        if input_data.auth == ContextDevAuth.API_KEY and not credentials:
            raise ValueError(
                "Context.dev API Key credentials are required when auth is api_key."
            )

        results, request_id = await self._search(
            input_data.auth,
            credentials,
            input_data.query,
            input_data.max_results,
            input_data.include_domains,
            input_data.exclude_domains,
        )
        yield "results", results
        for item in results:
            yield "result", item
        yield "context", self._format_context(results)
        if request_id:
            yield "request_id", request_id
