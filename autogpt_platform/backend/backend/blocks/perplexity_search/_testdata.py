"""Shared credentials, rows and fakes for the Perplexity Search tests."""

import traceback
from typing import Any

from pydantic import SecretStr

from backend.blocks.perplexity_search._api import PerplexitySearchResponse
from backend.blocks.perplexity_search.api import PerplexitySearchBlock
from backend.data.execution import ExecutionContext
from backend.sdk import APIKeyCredentials

KEY_MARKER = "mock-perplexity-api-key"
TEST_CREDENTIALS = APIKeyCredentials(
    id="01234567-89ab-cdef-0123-456789abcdef",
    provider="perplexity",
    api_key=SecretStr(KEY_MARKER),
    title="Mock Perplexity API key",
    expires_at=None,
)
TEST_CREDENTIALS_INPUT = {
    "provider": TEST_CREDENTIALS.provider,
    "id": TEST_CREDENTIALS.id,
    "type": TEST_CREDENTIALS.type,
    "title": TEST_CREDENTIALS.title,
}

# Three distinct rows. Only the first has both dates and only the third has
# a publication date alone, so a dropped field or a dropped row shows.
ROWS: list[dict[str, str | None]] = [
    {
        "title": "Artemis II",
        "url": "https://www.nasa.gov/artemis-ii",
        "snippet": "Four astronauts fly around the Moon.",
        "date": "2026-11-02",
        "last_updated": "2026-12-01",
    },
    {
        "title": "Launch schedule",
        "url": "https://www.nasa.gov/launches",
        "snippet": "Dates of the next launches.",
        "date": None,
        "last_updated": None,
    },
    {
        "title": "Space Launch System",
        "url": "https://www.nasa.gov/sls",
        "snippet": "The rocket for the Artemis flights.",
        "date": "2026-10-15",
        "last_updated": None,
    },
]


def search_response(rows: list[dict]) -> PerplexitySearchResponse:
    return PerplexitySearchResponse.model_validate({"results": rows})


class FakeSearch:
    """Stands in for the API call and records the payload each run sent."""

    def __init__(
        self, response: PerplexitySearchResponse, error: Exception | None = None
    ):
        self.response = response
        self.error = error
        self.payloads: list[dict[str, Any]] = []

    async def __call__(self, credentials, payload):
        self.payloads.append(payload)
        if self.error:
            raise self.error
        return self.response


async def run_block(
    block: PerplexitySearchBlock,
    credentials: APIKeyCredentials = TEST_CREDENTIALS,
    **inputs,
) -> dict[str, list[Any]]:
    outputs: dict[str, list[Any]] = {}
    async for name, value in block.execute(
        {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
        credentials=credentials,
        execution_context=ExecutionContext(),
    ):
        outputs.setdefault(name, []).append(value)
    return outputs


def exception_chain_text(exc: BaseException) -> str:
    """Everything a logger would print for the exception: its str(), repr(),
    and the formatted traceback including any chained cause or context."""
    return f"{exc!r}\n{exc}\n" + "".join(traceback.format_exception(exc))
