from enum import Enum
from typing import Any, Optional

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

from . import _api
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, tinyfish
from ._test import SEARCH_RESPONSE, SEARCH_RESULT


class SearchType(str, Enum):
    WEB = "web"
    NEWS = "news"
    RESEARCH_PAPER = "research_paper"


class TinyFishSearchBlock(Block):
    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = tinyfish.credentials_field(
            description="The TinyFish integration can be used with an API key."
        )
        query: str = SchemaField(
            description="The search query", min_length=1, max_length=2000
        )
        search_type: SearchType = SchemaField(
            description="Web pages, news articles or research papers",
            default=SearchType.WEB,
        )
        include_domains: list[str] = SchemaField(
            description="Only return results from these domains",
            default_factory=list,
            advanced=True,
        )
        exclude_domains: list[str] = SchemaField(
            description="Remove results from these domains",
            default_factory=list,
            advanced=True,
        )
        location: Optional[str] = SchemaField(
            description="Country code for geo-targeted results, e.g. US, GB, DE",
            default=None,
            advanced=True,
        )
        language: Optional[str] = SchemaField(
            description="Language code for results, e.g. en, fr, ja",
            default=None,
            advanced=True,
        )
        recency_minutes: Optional[int] = SchemaField(
            description="Only return results from the past N minutes. "
            "Cannot be combined with the date bounds.",
            default=None,
            ge=1,
            le=5_256_000,
            advanced=True,
        )
        after_date: Optional[str] = SchemaField(
            description="Only return results after this date (YYYY-MM-DD)",
            default=None,
            advanced=True,
        )
        before_date: Optional[str] = SchemaField(
            description="Only return results before this date (YYYY-MM-DD)",
            default=None,
            advanced=True,
        )
        page: int = SchemaField(
            description="Results page, starting at 0",
            default=0,
            ge=0,
            le=10,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        results: list[dict[str, Any]] = SchemaField(
            description="Ranked results with title, url, snippet, site_name and, "
            "when known, date"
        )
        result: dict[str, Any] = SchemaField(description="Each result, one by one")
        urls: list[str] = SchemaField(description="The result URLs, in rank order")

    def __init__(self):
        super().__init__(
            id="8c4e2a17-5b3f-4d61-a9e8-2f7c0b6d1e93",
            description="Search the live web, news or research papers with "
            "TinyFish and get ranked results with titles, URLs and snippets",
            categories={BlockCategory.SEARCH},
            input_schema=self.Input,
            output_schema=self.Output,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "query": "tinyfish search api",
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("results", [SEARCH_RESULT]),
                ("result", SEARCH_RESULT),
                ("urls", [SEARCH_RESULT["url"]]),
            ],
            test_mock={"call_search": lambda *args, **kwargs: SEARCH_RESPONSE},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def call_search(
        credentials: APIKeyCredentials, params: dict[str, str]
    ) -> dict[str, Any]:
        return await _api.search(credentials, params)

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        if input_data.recency_minutes is not None and (
            input_data.after_date or input_data.before_date
        ):
            raise ValueError(
                "recency_minutes cannot be combined with after_date or before_date"
            )
        params = build_search_params(input_data)
        response = await self.call_search(credentials, params)
        results = response.get("results") or []
        yield "results", results
        for result in results:
            yield "result", result
        yield "urls", [r["url"] for r in results if r.get("url")]


def build_search_params(input_data: TinyFishSearchBlock.Input) -> dict[str, str]:
    params = {"query": input_data.query.strip()}
    if input_data.search_type != SearchType.WEB:
        params["domain_type"] = input_data.search_type.value
    for name, domains in (
        ("include_domains", input_data.include_domains),
        ("exclude_domains", input_data.exclude_domains),
    ):
        cleaned = [d.strip() for d in domains if d and d.strip()]
        if cleaned:
            params[name] = ",".join(cleaned)
    for name in ("location", "language", "after_date", "before_date"):
        value = getattr(input_data, name)
        if value:
            params[name] = value.strip()
    if input_data.recency_minutes is not None:
        params["recency_minutes"] = str(input_data.recency_minutes)
    if input_data.page:
        params["page"] = str(input_data.page)
    return params
