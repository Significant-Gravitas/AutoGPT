"""Unit tests for the Google Maps Platform docs blocks' MCP calls and parsing.

The blocks' own test_input/test_mock cases mock the MCP call away; these cover
what those mocks skip. The reply shapes match what the live server returned.
"""

import json

import pytest

from backend.blocks._base import Block
from backend.blocks.google._maps_code_assist_api import (
    MapsCodeAssistError,
    call_maps_code_assist,
    to_maps_passage,
)
from backend.blocks.google.maps_platform_docs import (
    GetGoogleMapsPlatformCodingInstructionsBlock,
    SearchGoogleMapsPlatformDocsBlock,
)
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockExecutionError
from backend.util.request import Requests

MCP_URL = "https://mapscodeassist.googleapis.com/mcp"


class _Response:
    def __init__(self, status: int, body: dict | str, content_type: str):
        self.status = status
        self.headers = {"content-type": content_type}
        self._body = body if isinstance(body, str) else json.dumps(body)

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def text(self) -> str:
        return self._body


def _patch_post(monkeypatch, response: _Response) -> list[dict]:
    calls: list[dict] = []

    async def fake_post(self, url, **kwargs):
        calls.append({"url": url, "attempts": self.retry_max_attempts, **kwargs})
        return response

    monkeypatch.setattr(Requests, "post", fake_post)
    return calls


def _json(body: dict, status: int = 200) -> _Response:
    return _Response(status, body, "application/json; charset=UTF-8")


_CONTEXTS = {"contexts": [{"text": "Hi", "score": 0.7}]}


@pytest.mark.asyncio
async def test_call_sends_one_tools_call_request(monkeypatch):
    calls = _patch_post(
        monkeypatch,
        _json({"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": _CONTEXTS}}),
    )
    result = await call_maps_code_assist(
        "retrieve-google-maps-platform-docs", {"llmQuery": "q"}
    )
    assert result == _CONTEXTS
    assert len(calls) == 1
    assert calls[0]["attempts"] == 3
    assert calls[0]["url"] == MCP_URL
    assert calls[0]["headers"] == {"Accept": "application/json, text/event-stream"}
    assert calls[0]["json"] == {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "retrieve-google-maps-platform-docs",
            "arguments": {"llmQuery": "q"},
        },
    }


@pytest.mark.asyncio
async def test_call_reads_results_sent_as_text_only(monkeypatch):
    _patch_post(
        monkeypatch,
        _json(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(_CONTEXTS)}]
                },
            }
        ),
    )
    assert await call_maps_code_assist("tool", {}) == _CONTEXTS


_REPLY = {"jsonrpc": "2.0", "id": 1, "result": {"structuredContent": _CONTEXTS}}
_PROGRESS = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        f"event: message\ndata: {json.dumps(_REPLY)}\n\n",
        # One event whose JSON spans several data lines.
        "event: message\ndata: "
        + json.dumps(_REPLY, indent=1).replace("\n", "\ndata: ")
        + "\n\n",
        # Notifications before and after it: the reply is the one with our id.
        f"data: {json.dumps(_PROGRESS)}\n\ndata: {json.dumps(_REPLY)}\n\n",
        f"data: {json.dumps(_REPLY)}\n\ndata: {json.dumps(_PROGRESS)}\n\n",
        f"event: message\r\ndata: {json.dumps(_REPLY)}\r\n\r\n",
    ],
)
async def test_call_reads_server_sent_event_replies(monkeypatch, body: str):
    _patch_post(monkeypatch, _Response(200, body, "text/event-stream"))
    assert await call_maps_code_assist("tool", {}) == _CONTEXTS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response, expected",
    [
        (
            _json(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": "Request contains an invalid argument.",
                            }
                        ],
                        "isError": True,
                    },
                }
            ),
            "couldn't answer: Request contains an invalid argument.",
        ),
        (
            _json(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "error": {
                        "code": -32602,
                        "message": "Tools Call name is not found",
                    },
                }
            ),
            "error: Tools Call name is not found",
        ),
        (_json({}, status=503), "HTTP 503. Try again later."),
        (_json({}, status=400), "HTTP 400."),
        (_Response(200, "<html></html>", "text/html"), "unreadable reply"),
        (
            _json({"jsonrpc": "2.0", "id": 1, "result": {"content": []}}),
            "unreadable result",
        ),
    ],
)
async def test_call_errors(monkeypatch, response: _Response, expected: str):
    _patch_post(monkeypatch, response)
    with pytest.raises(MapsCodeAssistError) as exc_info:
        await call_maps_code_assist("tool", {})
    assert expected in str(exc_info.value)


@pytest.mark.parametrize(
    "text, uri",
    [
        # A one-line GitHub sample whose string literal holds a backslash-n.
        (
            'const lines = text.split("\\n");',
            "https://github.com/googlemaps/js-samples",
        ),
        # A one-line documentation passage holding a line of the Go sample on
        # the Places client library page.
        (
            'fmt.Printf(" Display Name: %s (%s)\\n", name, lang)',
            "https://developers.google.com/maps/documentation/places/web-service/client-library-examples",
        ),
        # A passage with real line breaks, as the live server sends them.
        (
            "Log the result:\n\n```js\nconsole.log(`\\nNo photos for ${id}`);\n```",
            "https://developers.google.com/maps/documentation/places/web-service/client-library-examples",
        ),
    ],
)
def test_to_maps_passage_keeps_the_text_as_google_sent_it(text: str, uri: str):
    assert to_maps_passage({"text": text, "documentationUri": uri}).text == text


def test_to_maps_passage_adds_a_scheme_to_bare_links():
    passage = to_maps_passage(
        {
            "text": "Text",
            "score": 0.77,
            "documentationUri": "developers.google.com/maps/documentation/javascript/markers",
            "apiState": "deprecated",
        }
    )
    assert (
        passage.url
        == "https://developers.google.com/maps/documentation/javascript/markers"
    )
    assert (passage.relevance_score, passage.api_state) == (0.77, "deprecated")

    github = to_maps_passage(
        {"text": "x", "documentationUri": "https://github.com/googlemaps/js-samples"}
    )
    assert github.url == "https://github.com/googlemaps/js-samples"
    assert to_maps_passage({}).url is None
    assert to_maps_passage({"text": "x", "documentationUri": 7}).url is None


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
    product_filter: str, sent_filter: dict
):
    block = SearchGoogleMapsPlatformDocsBlock()
    sent: list[dict] = []

    async def retrieve(arguments: dict) -> dict:
        sent.append(arguments)
        return {"contexts": [{"text": "A"}, {"text": "B"}]}

    block._retrieve = retrieve
    outputs = await _outputs(
        block,
        SearchGoogleMapsPlatformDocsBlock.Input(
            query="place details", product_filter=product_filter
        ),
    )
    assert sent == [
        {"llmQuery": "place details", "source": "autogpt-platform", **sent_filter}
    ]
    assert [p.text for p in outputs["results"][0]] == ["A", "B"]
    assert len(outputs["result"]) == 2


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
async def test_instructions_join_the_sections_and_ask_for_the_right_resource(
    monkeypatch,
):
    calls = _patch_post(
        monkeypatch,
        _json(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "structuredContent": {"systemInstructions": ["One", "", "Two"]}
                },
            }
        ),
    )
    block = GetGoogleMapsPlatformCodingInstructionsBlock()
    outputs = await _outputs(
        block, GetGoogleMapsPlatformCodingInstructionsBlock.Input()
    )
    assert outputs["instructions"] == ["One\n\nTwo"]
    assert len(calls) == 1
    assert calls[0]["json"]["params"] == {
        "name": "retrieve-instructions",
        "arguments": {"name": "instructions"},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "contexts, texts",
    [(None, []), ("not a list", []), ([None, "x", {"text": "A"}], ["A"])],
)
async def test_search_reads_null_or_malformed_contexts_as_no_passages(
    contexts: object, texts: list[str]
):
    block = SearchGoogleMapsPlatformDocsBlock()

    async def retrieve(arguments: dict) -> dict:
        return {"contexts": contexts}

    block._retrieve = retrieve
    outputs = await _outputs(block, SearchGoogleMapsPlatformDocsBlock.Input(query="q"))
    assert [p.text for p in outputs["results"][0]] == texts


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "sections, expected",
    [(None, ""), ("One", ""), (["One", 2, None, "", "Two"], "One\n\nTwo")],
)
async def test_instructions_skip_null_and_non_text_sections(
    sections: object, expected: str
):
    block = GetGoogleMapsPlatformCodingInstructionsBlock()

    async def retrieve_instructions() -> dict:
        return {"systemInstructions": sections}

    block._retrieve_instructions = retrieve_instructions
    outputs = await _outputs(
        block, GetGoogleMapsPlatformCodingInstructionsBlock.Input()
    )
    assert outputs["instructions"] == [expected]
