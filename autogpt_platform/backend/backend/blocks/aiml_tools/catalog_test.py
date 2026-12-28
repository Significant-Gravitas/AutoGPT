"""The search and inspect blocks, and what all three blocks refuse to send."""

from typing import Any

import pytest

from backend.blocks._base import AnyBlockSchema
from backend.blocks.aiml_tools._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.aiml_tools.catalog import (
    AimlTool,
    AimlToolPricing,
    AimlToolsInspectBlock,
    AimlToolsSearchBlock,
)
from backend.blocks.aiml_tools.conftest import FakeAiml
from backend.blocks.aiml_tools.run import AimlToolsRunBlock
from backend.data.execution import ExecutionContext
from backend.data.model import APIKeyCredentials
from backend.integrations.credentials_store import aiml_api_credentials
from backend.util.exceptions import BlockExecutionError

SCHEMA = {"type": "object", "properties": {"query": {"type": "string"}}}


async def run_block(
    block: AnyBlockSchema,
    inputs: dict[str, Any],
    credentials: APIKeyCredentials = TEST_CREDENTIALS,
) -> dict[str, Any]:
    outputs = block.execute(
        {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
        credentials=credentials,
        execution_context=ExecutionContext(),
    )
    return {name: value async for name, value in outputs}


@pytest.mark.asyncio
async def test_search_lists_the_tools_with_their_prices(aiml: FakeAiml):
    aiml.will(
        [
            {
                "id": "web/search",
                "name": "web_search",
                "description": "Search the web",
                "pricing": {"type": "tiered", "amount_usd": 0.0091},
            },
            {"id": "apify/some-scraper", "pricing": {"type": "passthrough"}},
        ]
    )

    outputs = await run_block(AimlToolsSearchBlock(), {"query": "web", "limit": 5})

    assert outputs["tools"] == [
        AimlTool(
            id="web/search",
            name="web_search",
            description="Search the web",
            pricing=AimlToolPricing(type="tiered", amount_usd=0.0091),
        ),
        AimlTool(id="apify/some-scraper", pricing=AimlToolPricing(type="passthrough")),
    ]
    [request] = aiml.received
    assert (request.method, request.path) == ("POST", "/v1/tools/search")
    assert request.body == {"query": "web", "limit": 5}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {},
        {
            "pricing": {
                "type": "passthrough",
                "amount_usd": None,
                "basis": "per_call",
                "requires_max_cost": True,
            },
            "health": {"status": "healthy"},
        },
    ],
    ids=["rest-docs", "all-fields"],
)
async def test_inspect_passes_on_what_is_there(aiml: FakeAiml, extra: dict[str, Any]):
    aiml.will({"input_schema": SCHEMA, "price_usd": 0.0091, **extra})

    outputs = await run_block(AimlToolsInspectBlock(), {"tool": " web/search "})

    if "pricing" in outputs:
        outputs["pricing"] = outputs["pricing"].model_dump()
    assert outputs == {
        "tool": "web/search",
        "input_schema": SCHEMA,
        "price_usd": 0.0091,
        **extra,
    }
    [request] = aiml.received
    assert (request.method, request.path) == ("POST", "/v1/tools/inspect")
    assert request.body == {"tool": "web/search"}


@pytest.mark.asyncio
async def test_an_answer_of_another_shape_is_an_error(aiml: FakeAiml):
    aiml.will({"unexpected": True})
    with pytest.raises(BlockExecutionError, match="could not be read"):
        await run_block(AimlToolsSearchBlock(), {"query": "web"})


@pytest.mark.asyncio
@pytest.mark.parametrize("block_type", [AimlToolsInspectBlock, AimlToolsRunBlock])
@pytest.mark.parametrize(
    "tool",
    [
        "../keys",
        "web/../keys",
        "web//search",
        "/web/search",
        "web/search?x=1",
        "web search",
        "https://example.com",
        "web/" + "a" * 200,
    ],
)
async def test_what_is_not_a_tool_id_is_never_sent(
    aiml: FakeAiml, block_type: type[AnyBlockSchema], tool: str
):
    aiml.will({})
    with pytest.raises(BlockExecutionError, match="is not an AI/ML API tool id"):
        await run_block(block_type(), {"tool": tool})
    assert aiml.received == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "credentials_id", [aiml_api_credentials.id, "aiml_api-default"]
)
@pytest.mark.parametrize(
    "block_type, inputs",
    [
        (AimlToolsSearchBlock, {"query": "web"}),
        (AimlToolsInspectBlock, {"tool": "web/search"}),
        (AimlToolsRunBlock, {"tool": "web/search"}),
    ],
)
async def test_the_platforms_key_is_refused_before_any_request(
    aiml: FakeAiml,
    block_type: type[AnyBlockSchema],
    inputs: dict[str, Any],
    credentials_id: str,
):
    aiml.will({})
    platform_key = TEST_CREDENTIALS.model_copy(update={"id": credentials_id})

    with pytest.raises(BlockExecutionError, match="your own AI/ML API key"):
        await run_block(block_type(), inputs, platform_key)

    assert aiml.received == []
    # Workflow validation and the credential picker refuse it up front too.
    assert block_type.refuses_platform_credentials
