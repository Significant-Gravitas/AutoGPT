from enum import Enum
from typing import Any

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
from ._test import FETCH_ERROR, FETCH_RESPONSE, FETCH_RESULT

MAX_URLS = 10


class FetchFormat(str, Enum):
    MARKDOWN = "markdown"
    HTML = "html"
    JSON = "json"


class TinyFishFetchBlock(Block):
    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = tinyfish.credentials_field(
            description="The TinyFish integration can be used with an API key."
        )
        urls: list[str] = SchemaField(
            description=f"The URLs to read (up to {MAX_URLS})"
        )
        format: FetchFormat = SchemaField(
            description="Output format for the page content",
            default=FetchFormat.MARKDOWN,
        )
        links: bool = SchemaField(
            description="Also return the outbound links on each page",
            default=False,
            advanced=True,
        )
        image_links: bool = SchemaField(
            description="Also return the image URLs on each page",
            default=False,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        pages: list[dict[str, Any]] = SchemaField(
            description="Each fetched page with url, final_url, title, "
            "description and text"
        )
        page: dict[str, Any] = SchemaField(description="Each fetched page, one by one")
        text: str | dict[str, Any] = SchemaField(
            description="The content of each fetched page, one by one: a string, "
            "or a document tree when the format is json"
        )
        failed: list[dict[str, Any]] = SchemaField(
            description="URLs that could not be read, with the reason "
            "(e.g. page_not_found, bot_blocked, timeout)"
        )

    def __init__(self):
        super().__init__(
            id="5d9a3f60-1c2b-4e87-8b4f-6e0a2d9c7f15",
            description="Read up to 10 URLs with TinyFish, rendering "
            "JavaScript-heavy pages in a real browser, and get clean Markdown, "
            "HTML or JSON",
            categories={BlockCategory.SEARCH},
            input_schema=self.Input,
            output_schema=self.Output,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "urls": [FETCH_RESULT["url"], FETCH_ERROR["url"]],
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("pages", [FETCH_RESULT]),
                ("page", FETCH_RESULT),
                ("text", FETCH_RESULT["text"]),
                ("failed", [FETCH_ERROR]),
            ],
            test_mock={"call_fetch": lambda *args, **kwargs: FETCH_RESPONSE},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def call_fetch(
        credentials: APIKeyCredentials, body: dict[str, Any]
    ) -> dict[str, Any]:
        return await _api.fetch(credentials, body)

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        urls = [u.strip() for u in input_data.urls if u and u.strip()]
        if not urls:
            raise ValueError("At least one URL is required")
        if len(urls) > MAX_URLS:
            raise ValueError(f"TinyFish reads at most {MAX_URLS} URLs per request")
        body: dict[str, Any] = {"urls": urls, "format": input_data.format.value}
        if input_data.links:
            body["links"] = True
        if input_data.image_links:
            body["image_links"] = True

        response = await self.call_fetch(credentials, body)
        pages = response.get("results") or []
        yield "pages", pages
        for page in pages:
            yield "page", page
            yield "text", page.get("text") or ""
        # Fetch reports failures per URL and still answers 200 for the request.
        yield "failed", response.get("errors") or []
