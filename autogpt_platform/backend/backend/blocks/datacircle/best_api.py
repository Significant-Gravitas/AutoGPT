"""The best plans for one kind of GTM API, from Datacircle's open API.

Datacircle (https://datacircle.dev) benchmarks the GTM APIs: email finders,
enrichment, scraping and the rest. Its API at api.datacircle.dev/v1 needs no
account or key, and takes 60 calls a minute from one address.
"""

from asyncio import sleep
from typing import Any
from urllib.parse import quote

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField
from backend.util.exceptions import BlockExecutionError, BlockInputError
from backend.util.request import Requests

DATACIRCLE_API_URL = "https://api.datacircle.dev/v1"
# A 429 or a 5xx is sent again this many times, each after the seconds the
# answer's Retry-After gives (at most MAX_WAIT; 1, then 2 without one).
RETRIES = 2
MAX_WAIT = 60

_TEST_ANSWER: dict[str, Any] = {
    "api": "Employee email",
    "slug": "email-finder",
    "bestPage": "https://datacircle.dev/best-email-finder-api",
    "plans": [
        {"provider": "Example", "plan": "Pro", "score": 84.1, "perThousand": 7.98}
    ],
}


class DatacircleError(Exception):
    """A Datacircle API failure, with a message the user can act on."""


class DatacircleUnknownSlugError(DatacircleError):
    """No API on Datacircle has the slug asked for."""


def is_retried(status: int) -> bool:
    """A 429 or any 5xx is sent again; any other 4xx is not."""
    return status == 429 or 500 <= status < 600


def retry_wait(retry_after: str | None, retry: int) -> float:
    """The seconds to wait before retry number `retry` (from 0)."""
    try:
        return float(min(max(int(retry_after or ""), 0), MAX_WAIT))
    except ValueError:
        return float(2**retry)


async def get_best(slug: str, limit: int) -> dict[str, Any]:
    """GET /apis/{slug}/best, a 429 or a 5xx sent again RETRIES times."""
    retry = 0
    while True:
        response = await Requests(raise_for_status=False, retry_max_attempts=1).get(
            f"{DATACIRCLE_API_URL}/apis/{quote(slug, safe='')}/best",
            params={"limit": limit},
        )
        if not is_retried(response.status) or retry == RETRIES:
            break
        await sleep(retry_wait(response.headers.get("Retry-After"), retry))
        retry += 1
    if response.ok:
        return response.json()
    body = response.json(fallback={}) if response.content else {}
    if not isinstance(body, dict):
        body = {}
    # Only an unknown slug's 404 lists the slugs; any other 404 is an error.
    if response.status == 404 and body.get("slugs"):
        slugs = ", ".join(body["slugs"])
        raise DatacircleUnknownSlugError(
            f"Datacircle has no API with the slug '{slug}'. The slugs are: {slugs}"
        )
    if response.status == 429:
        wait = response.headers.get("Retry-After") or "60"
        raise DatacircleError(
            "Datacircle takes 60 calls a minute from one address (HTTP 429). "
            f"Try again in {wait} seconds."
        )
    detail = body.get("error") or response.reason or "no details given"
    raise DatacircleError(
        f"Datacircle rejected the request (HTTP {response.status}): {detail}"
    )


class DatacircleBestAPIBlock(Block):
    """The best plans for one kind of GTM API, the best first."""

    class Input(BlockSchemaInput):
        slug: str = SchemaField(
            description=(
                "The kind of API, such as email-finder, linkedin-profile or "
                "web-scraping. Every slug is listed at "
                "https://api.datacircle.dev/v1/apis"
            ),
            placeholder="email-finder",
        )
        limit: int = SchemaField(
            description="How many plans to return", default=3, ge=1, le=50
        )

    class Output(BlockSchemaOutput):
        api: str = SchemaField(description="The API's name, such as Employee email")
        plans: list[dict[str, Any]] = SchemaField(
            description=(
                "The best plans, the best first, each with its provider, its "
                "score out of 100 and what 1,000 items cost (calls or results, "
                "by plan)"
            )
        )
        best_page: str = SchemaField(
            description="Link to the API's ranking on datacircle.dev"
        )

    def __init__(self):
        super().__init__(
            id="6f1d0a52-8c3e-4b7a-9d41-2e5b7c9a1f30",
            description=(
                "Find the best GTM API for a kind of data, such as an email "
                "finder or a scraper, with Datacircle, which benchmarks all the "
                "GTM APIs. Its rankings are at https://datacircle.dev, and its "
                "open API needs no account or key."
            ),
            categories={BlockCategory.SEARCH},
            input_schema=DatacircleBestAPIBlock.Input,
            output_schema=DatacircleBestAPIBlock.Output,
            test_input={"slug": "email-finder", "limit": 1},
            test_output=[
                ("api", "Employee email"),
                ("plans", _TEST_ANSWER["plans"]),
                ("best_page", "https://datacircle.dev/best-email-finder-api"),
            ],
            test_mock={"_fetch_best": lambda *args, **kwargs: _TEST_ANSWER},
            effect=BlockEffect.READ,
        )

    async def run(self, input_data: Input, **kwargs) -> BlockOutput:
        slug = input_data.slug.strip()
        if not slug:
            raise BlockInputError(
                message=(
                    "Give a slug, such as email-finder. Every slug is listed at "
                    "https://api.datacircle.dev/v1/apis"
                ),
                block_name=self.name,
                block_id=self.id,
            )
        try:
            answer = await self._fetch_best(slug, input_data.limit)
        except DatacircleUnknownSlugError as e:
            raise BlockInputError(
                message=str(e), block_name=self.name, block_id=self.id
            ) from e
        except DatacircleError as e:
            raise BlockExecutionError(
                message=str(e), block_name=self.name, block_id=self.id
            ) from e

        yield "api", answer.get("api") or slug
        yield "plans", answer.get("plans") or []
        yield "best_page", answer.get("bestPage") or answer.get("sheetPage") or ""

    @staticmethod
    async def _fetch_best(slug: str, limit: int) -> dict[str, Any]:
        return await get_best(slug, limit)
