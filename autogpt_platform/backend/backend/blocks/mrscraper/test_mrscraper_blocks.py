"""The MrScraper blocks' inputs, and how they raise MrScraper's refusals."""

from typing import Any
from unittest.mock import MagicMock

import pytest
from pydantic import SecretStr

from backend.blocks.mrscraper import _base
from backend.blocks.mrscraper._client import MrScraperError
from backend.blocks.mrscraper._config import mrscraper
from backend.blocks.mrscraper._fields import MAX_AGE_LIMIT
from backend.blocks.mrscraper._requests import (
    MrScraperRequest,
    scrape_markdown_request,
    status_request,
)
from backend.blocks.mrscraper.get_screenshot import MrScraperGetScreenshotBlock
from backend.blocks.mrscraper.scrape_brand import MrScraperScrapeBrandBlock
from backend.blocks.mrscraper.scrape_html import MrScraperScrapeHTMLBlock
from backend.blocks.mrscraper.scrape_json import MrScraperScrapeJSONBlock
from backend.blocks.mrscraper.scrape_markdown import MrScraperScrapeMarkdownBlock
from backend.blocks.mrscraper.status import MrScraperStatusBlock
from backend.blocks.mrscraper.web_search import MrScraperWebSearchBlock
from backend.data.model import APIKeyCredentials
from backend.util.exceptions import BlockExecutionError, BlockInputError

CREDENTIALS = APIKeyCredentials(
    provider="mrscraper", api_key=SecretStr("atk_test"), title="Test key"
)
MARKDOWN: dict[str, Any] = {
    "url": "https://example.com",
    "browser_rendering": None,
    "timeout": 300,
    "warm_start": False,
    "block_resources": False,
    "wait_for_selector": None,
    "geo_code": None,
    "max_age": 0,
    "max_retries": None,
    "token_cap": None,
    "cookies": None,
}
# The page settings in the standard's order, with and without how the page loads.
PAGE = ["timeout", "wait_for_selector", "geo_code", "max_age", "max_retries"]
LOADED_PAGE = [
    "browser_rendering",
    "timeout",
    "warm_start",
    "block_resources",
    *PAGE[1:],
]


@pytest.mark.parametrize(
    "block, inputs",
    [
        (MrScraperStatusBlock, []),
        (
            MrScraperScrapeHTMLBlock,
            ["url", *LOADED_PAGE, "screenshot", "token_cap", "cookies"],
        ),
        (MrScraperScrapeMarkdownBlock, ["url", *LOADED_PAGE, "token_cap", "cookies"]),
        (
            MrScraperGetScreenshotBlock,
            ["url", "screenshot", *PAGE, "token_cap", "cookies"],
        ),
        (MrScraperScrapeBrandBlock, ["url"]),
        (
            MrScraperScrapeJSONBlock,
            ["url", "prompt", "html", *LOADED_PAGE, "screenshot", "token_cap"],
        ),
        (MrScraperWebSearchBlock, ["query", "country", "num_results"]),
    ],
)
def test_block_inputs_are_the_standard_parameters_in_order(block, inputs):
    fields = block().input_schema.model_fields
    assert [name for name in fields if name != "credentials"] == inputs
    if "cookies" in fields:
        assert block().input_schema.jsonschema()["properties"]["cookies"]["secret"]


@pytest.mark.parametrize(
    "block",
    [
        MrScraperScrapeHTMLBlock,
        MrScraperScrapeMarkdownBlock,
        MrScraperGetScreenshotBlock,
        MrScraperScrapeJSONBlock,
    ],
)
def test_block_input_caps_max_age_at_seven_days(block):
    inputs = {"url": "https://example.com"}
    schema = block().input_schema
    assert (
        schema.validate_data({**inputs, "max_age": MAX_AGE_LIMIT}, {"credentials"})
        is None
    )
    assert schema.validate_data(
        {**inputs, "max_age": MAX_AGE_LIMIT + 1}, {"credentials"}
    )


async def test_block_sends_a_forced_browser_for_a_selector(
    monkeypatch: pytest.MonkeyPatch,
):
    block = MrScraperScrapeMarkdownBlock()
    sent: list[MrScraperRequest] = []

    async def capture(credentials: APIKeyCredentials, request: MrScraperRequest):
        sent.append(request)
        return "# Example"

    monkeypatch.setattr(block, "_send", capture)
    input_data = block.Input.model_validate(
        {
            "credentials": mrscraper.get_test_credentials().model_dump(),
            "url": "https://example.com",
            "browser_rendering": False,
            "wait_for_selector": " main ",
        }
    )

    outputs = [
        output async for output in block.run(input_data, credentials=CREDENTIALS)
    ]

    assert outputs == [("markdown", "# Example")]
    query = dict(sent[0].query)
    assert (query["browserRendering"], query["waitForSelector"]) == ("true", "main")


async def test_block_reports_a_refused_input_as_its_input_error():
    block = MrScraperScrapeMarkdownBlock()

    with pytest.raises(BlockInputError, match="cookies must not be blank") as error:
        block._request(scrape_markdown_request, **{**MARKDOWN, "cookies": " "})

    assert (error.value.block_name, error.value.block_id) == (block.name, block.id)


async def test_block_reports_a_failed_call_as_its_execution_error(
    monkeypatch: pytest.MonkeyPatch,
):
    async def refuse(credentials: APIKeyCredentials, request: MrScraperRequest):
        raise MrScraperError("MrScraper returned HTTP 401: Unauthorized access")

    monkeypatch.setattr(_base, "send", refuse)
    block = MrScraperStatusBlock()

    with pytest.raises(BlockExecutionError, match="HTTP 401: Unauthorized") as error:
        await block._send(CREDENTIALS, status_request())

    assert (error.value.block_name, error.value.block_id) == (block.name, block.id)


async def test_scrape_html_reports_a_missing_requested_screenshot(
    monkeypatch: pytest.MonkeyPatch,
):
    async def without_screenshot(
        credentials: APIKeyCredentials, request: MrScraperRequest
    ):
        return {"html": "<html></html>", "screenshot": ""}

    block = MrScraperScrapeHTMLBlock()
    monkeypatch.setattr(block, "_send", without_screenshot)
    input_data = block.Input.model_validate(
        {
            "credentials": mrscraper.get_test_credentials().model_dump(),
            "url": "https://example.com",
            "screenshot": True,
        }
    )
    outputs: list[tuple[str, Any]] = []

    with pytest.raises(BlockExecutionError, match="no screenshot") as error:
        async for output in block.run(
            input_data, credentials=CREDENTIALS, execution_context=MagicMock()
        ):
            outputs.append(output)

    assert outputs == [("html", "<html></html>")]
    assert (error.value.block_name, error.value.block_id) == (block.name, block.id)
