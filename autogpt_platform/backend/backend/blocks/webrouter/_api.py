from typing import Any, Literal

from web_router import AsyncWebRouter, Provider

from backend.sdk import BaseModel, SchemaField

# Keep a fixed keyless fallback order for both blocks.
SEARCH_CHAIN: list[tuple[str, dict[str, Any]]] = [
    (Provider.NIMBLE.value, {"allow_keyless": True}),
    (Provider.YOU_MCP.value, {}),
    (Provider.EXA_MCP.value, {}),
    (Provider.PARALLEL_MCP.value, {}),
    (Provider.KEENABLE.value, {"allow_keyless": True}),
]
EXTRACT_CHAIN: list[tuple[str, dict[str, Any]]] = [
    (Provider.NIMBLE.value, {"allow_keyless": True}),
    (Provider.FIRECRAWL.value, {"allow_keyless": True}),
    (Provider.KEENABLE.value, {"allow_keyless": True}),
]

# Seconds a whole call may take, fallbacks included.
SEARCH_TIMEOUT = 60.0
EXTRACT_TIMEOUT = 120.0

Method = Literal["search", "extract"]


def keyless_router(method: Method) -> AsyncWebRouter:
    """A router whose `method` tries only keyless tiers. Build one per call."""
    chain = SEARCH_CHAIN if method == "search" else EXTRACT_CHAIN
    return AsyncWebRouter(
        use_environment=False,
        provider_config={"auto": {"chain": {method: chain}}},
    )


class WebRouterSearchResult(BaseModel):
    title: str = SchemaField(description="Title of the result page")
    url: str = SchemaField(description="URL of the result page")
    snippet: str = SchemaField(description="Text from the page that matches the query")
    published_date: str | None = SchemaField(
        description="Publication date, when the search provider gave one",
        default=None,
    )


class WebRouterPage(BaseModel):
    url: str = SchemaField(description="URL of the page")
    title: str = SchemaField(description="Title of the page, when found")
    content: str = SchemaField(description="The page content as markdown")


class WebRouterFailure(BaseModel):
    url: str = SchemaField(description="URL that could not be read")
    error: str = SchemaField(description="Why it could not be read")
