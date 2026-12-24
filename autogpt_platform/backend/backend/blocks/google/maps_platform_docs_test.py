"""Unit tests for the Google Maps Platform docs blocks: inputs, outputs and errors.

The blocks' own test_input/test_mock cases mock the MCP call away; these cover
what those mocks skip. The MCP client the blocks call is tested in
_maps_code_assist_api_test.py.
"""

import pytest

from backend.blocks._base import Block
from backend.blocks.google._maps_code_assist_api import MapsCodeAssistError
from backend.blocks.google.maps_platform_docs import (
    GetGoogleMapsPlatformCodingInstructionsBlock,
    SearchGoogleMapsPlatformDocsBlock,
)
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockExecutionError


def _patch_client(monkeypatch, reply: dict) -> list[tuple[str, dict]]:
    """Replace the MCP call where the blocks make it, recording each call."""
    calls: list[tuple[str, dict]] = []

    async def fake_call(tool: str, arguments: dict) -> dict:
        calls.append((tool, arguments))
        return reply

    monkeypatch.setattr(
        "backend.blocks.google.maps_platform_docs.call_maps_code_assist", fake_call
    )
    return calls


async def _outputs(block, input_data) -> dict[str, list]:
    outputs: dict[str, list] = {}
    async for name, value in block.run(input_data):
        outputs.setdefault(name, []).append(value)
    return outputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "product_filter, sent_filter",
    [(" Places API ", {"filter": "Places API"}), ("   ", {})],
)
async def test_search_sends_the_query_filter_and_source(
    monkeypatch, product_filter: str, sent_filter: dict
):
    calls = _patch_client(monkeypatch, {"contexts": [{"text": "A"}, {"text": "B"}]})
    outputs = await _outputs(
        SearchGoogleMapsPlatformDocsBlock(),
        SearchGoogleMapsPlatformDocsBlock.Input(
            query="place details", product_filter=product_filter
        ),
    )
    assert calls == [
        (
            "retrieve-google-maps-platform-docs",
            {"llmQuery": "place details", "source": "autogpt-platform", **sent_filter},
        )
    ]
    assert [p.text for p in outputs["results"][0]] == ["A", "B"]
    assert len(outputs["result"]) == 2


@pytest.mark.asyncio
async def test_instructions_join_the_sections_and_ask_for_the_right_resource(
    monkeypatch,
):
    calls = _patch_client(monkeypatch, {"systemInstructions": ["One", "", "Two"]})
    outputs = await _outputs(
        GetGoogleMapsPlatformCodingInstructionsBlock(),
        GetGoogleMapsPlatformCodingInstructionsBlock.Input(),
    )
    assert outputs["instructions"] == ["One\n\nTwo"]
    assert calls == [("retrieve-instructions", {"name": "instructions"})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block_class, call, input_data",
    [
        (SearchGoogleMapsPlatformDocsBlock, "_retrieve", {"query": "q"}),
        (GetGoogleMapsPlatformCodingInstructionsBlock, "_retrieve_instructions", {}),
    ],
)
async def test_mcp_errors_reach_the_user_as_block_errors(
    monkeypatch, block_class: type[Block], call: str, input_data: dict
):
    # The blocks don't catch MapsCodeAssistError: the executor turns it into a
    # BlockExecutionError because it is a ValueError.
    block = block_class()

    async def fail(*args, **kwargs) -> dict:
        raise MapsCodeAssistError("Google Maps Code Assist returned HTTP 503.")

    monkeypatch.setattr(block, call, fail)
    with pytest.raises(BlockExecutionError, match="HTTP 503") as exc_info:
        async for _ in block.execute(input_data, execution_context=ExecutionContext()):
            pass
    assert (exc_info.value.block_name, exc_info.value.block_id) == (
        block.name,
        block.id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contexts, texts",
    [(None, []), ("not a list", []), ([None, "x", {"text": "A"}], ["A"])],
)
async def test_search_reads_null_or_malformed_contexts_as_no_passages(
    monkeypatch, contexts: object, texts: list[str]
):
    _patch_client(monkeypatch, {"contexts": contexts})
    outputs = await _outputs(
        SearchGoogleMapsPlatformDocsBlock(),
        SearchGoogleMapsPlatformDocsBlock.Input(query="q"),
    )
    assert [p.text for p in outputs["results"][0]] == texts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sections, expected",
    [(None, ""), ("One", ""), (["One", 2, None, "", "Two"], "One\n\nTwo")],
)
async def test_instructions_skip_null_and_non_text_sections(
    monkeypatch, sections: object, expected: str
):
    _patch_client(monkeypatch, {"systemInstructions": sections})
    outputs = await _outputs(
        GetGoogleMapsPlatformCodingInstructionsBlock(),
        GetGoogleMapsPlatformCodingInstructionsBlock.Input(),
    )
    assert outputs["instructions"] == [expected]
