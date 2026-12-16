"""Unit tests for the Google developer docs blocks: inputs, outputs and chaining.

The blocks' own test_input/test_mock cases mock the API calls away; these
cover what those mocks skip. The client the blocks call is tested in
_developer_knowledge_api_test.py.
"""

import pytest

from backend.blocks._base import Block
from backend.blocks.google._developer_knowledge_api import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    UNREADABLE_REPLY,
    DeveloperKnowledgeError,
)
from backend.blocks.google.developer_docs import (
    AskGoogleDeveloperDocsBlock,
    GetGoogleDeveloperDocsBlock,
    SearchGoogleDeveloperDocsBlock,
    search_params,
)
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockExecutionError, BlockInputError


def _patch_client(
    monkeypatch, reply: dict | None = None, error: Exception | None = None
) -> list[dict]:
    """Replace the client call where the blocks make it, recording each call."""
    calls: list[dict] = []

    async def fake_call(method: str, path: str, api_key: str, **kwargs) -> dict:
        calls.append({"method": method, "path": path, "api_key": api_key, **kwargs})
        if error is not None:
            raise error
        return reply or {}

    monkeypatch.setattr(
        "backend.blocks.google.developer_docs.call_developer_knowledge", fake_call
    )
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call, args, expected",
    [
        (
            SearchGoogleDeveloperDocsBlock._search,
            ("key", {"query": "q", "pageSize": "5"}),
            {
                "method": "GET",
                "path": "v1/documents:searchDocumentChunks",
                "api_key": "key",
                "params": {"query": "q", "pageSize": "5"},
            },
        ),
        (
            GetGoogleDeveloperDocsBlock._batch_get,
            ("key", ["documents/a", "documents/b"]),
            {
                "method": "GET",
                "path": "v1/documents:batchGet",
                "api_key": "key",
                "params": [("names", "documents/a"), ("names", "documents/b")],
            },
        ),
        (
            # One attempt: a 429 here is the daily answer quota.
            AskGoogleDeveloperDocsBlock._answer,
            ("key", {"query": "q"}),
            {
                "method": "POST",
                "path": "v1:answerQuery",
                "api_key": "key",
                "body": {"query": "q"},
                "max_attempts": 1,
            },
        ),
    ],
)
async def test_each_block_calls_its_api_method_once(monkeypatch, call, args, expected):
    calls = _patch_client(monkeypatch)
    await call(*args)
    assert calls == [expected]


_BAD_SITE = 'web.dev" OR data_source = "example.com'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block_class, input_data",
    [
        (SearchGoogleDeveloperDocsBlock, {"query": "q", "sites": [_BAD_SITE]}),
        (AskGoogleDeveloperDocsBlock, {"question": "q", "sites": [_BAD_SITE]}),
        (GetGoogleDeveloperDocsBlock, {"document_names": [_BAD_SITE]}),
    ],
)
async def test_blocks_refuse_sites_and_links_that_arent_host_names(
    monkeypatch, block_class: type[Block], input_data: dict
):
    calls = _patch_client(monkeypatch)
    block = block_class()
    with pytest.raises(BlockExecutionError, match="isn't a host name"):
        async for _ in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, **input_data},
            execution_context=ExecutionContext(),
            credentials=TEST_CREDENTIALS,
        ):
            pass
    assert calls == []


def _search_input(**fields) -> SearchGoogleDeveloperDocsBlock.Input:
    return SearchGoogleDeveloperDocsBlock.Input.model_validate(
        {"credentials": TEST_CREDENTIALS_INPUT, "query": "bucket", **fields}
    )


async def _outputs(block, input_data) -> dict[str, list]:
    outputs: dict[str, list] = {}
    async for name, value in block.run(input_data, credentials=TEST_CREDENTIALS):
        outputs.setdefault(name, []).append(value)
    return outputs


def test_search_params():
    assert search_params(_search_input()) == {"query": "bucket", "pageSize": "5"}
    assert search_params(
        _search_input(sites=["docs.cloud.google.com"], max_results=20, page_token="p2")
    ) == {
        "query": "bucket",
        "pageSize": "20",
        "filter": 'data_source = "docs.cloud.google.com"',
        "pageToken": "p2",
    }


def test_search_query_is_capped_at_google_limit():
    with pytest.raises(ValueError):
        _search_input(query="x" * 501)


@pytest.mark.asyncio
async def test_search_sends_a_page_token_only_when_there_is_another_page():
    # Optional in the schema, and never sent empty: an empty token wired back
    # into Search would start again from the first page.
    output_schema = SearchGoogleDeveloperDocsBlock.Output
    assert "next_page_token" not in output_schema.get_required_fields()
    block = SearchGoogleDeveloperDocsBlock()

    async def last_page(api_key: str, params: dict[str, str]) -> dict:
        return {"results": [{"parent": "documents/web.dev/a"}], "nextPageToken": ""}

    block._search = last_page
    outputs = await _outputs(block, _search_input())
    assert "next_page_token" not in outputs
    assert outputs["document_names"] == [["documents/web.dev/a"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "block_class, input_data, reply, expected",
    [
        (
            SearchGoogleDeveloperDocsBlock,
            {"query": "q"},
            {"results": None},
            {"results": [[]], "document_names": [[]]},
        ),
        (
            AskGoogleDeveloperDocsBlock,
            {"question": "q"},
            {"answer": {"answerText": "A.", "references": None}},
            {"answer": ["A."], "sources": [[]], "document_names": [[]]},
        ),
        (
            GetGoogleDeveloperDocsBlock,
            {"document_names": ["documents/web.dev/a"]},
            {"documents": [None, "x"]},
            {"documents": [[]]},
        ),
    ],
)
async def test_blocks_read_null_lists_and_items_as_empty(
    monkeypatch, block_class: type[Block], input_data: dict, reply: dict, expected
):
    _patch_client(monkeypatch, reply)
    block = block_class()
    input_model = block_class.Input.model_validate(
        {"credentials": TEST_CREDENTIALS_INPUT, **input_data}
    )
    assert await _outputs(block, input_model) == expected


@pytest.mark.asyncio
async def test_search_reports_an_unreadable_reply_instead_of_no_results(monkeypatch):
    _patch_client(
        monkeypatch,
        error=DeveloperKnowledgeError(
            200, "the reply isn't a JSON object", UNREADABLE_REPLY
        ),
    )
    block = SearchGoogleDeveloperDocsBlock()
    outputs: dict[str, list] = {}
    with pytest.raises(BlockExecutionError, match="couldn't be read"):
        async for name, value in block.run(
            _search_input(), credentials=TEST_CREDENTIALS
        ):
            outputs.setdefault(name, []).append(value)
    assert outputs == {}


def _get_input(names: list[str]) -> GetGoogleDeveloperDocsBlock.Input:
    return GetGoogleDeveloperDocsBlock.Input.model_validate(
        {"credentials": TEST_CREDENTIALS_INPUT, "document_names": names}
    )


@pytest.mark.asyncio
async def test_get_normalizes_and_dedupes_names():
    block = GetGoogleDeveloperDocsBlock()
    requested: list[list[str]] = []

    async def batch_get(api_key: str, names: list[str]) -> dict:
        requested.append(names)
        return {"documents": [{"name": name} for name in names]}

    block._batch_get = batch_get
    outputs = await _outputs(
        block,
        _get_input(
            [
                "https://web.dev/articles/vitals#lcp",
                "documents/web.dev/articles/vitals",
                " ",
                "firebase.google.com/docs/auth",
            ]
        ),
    )
    assert requested == [
        ["documents/web.dev/articles/vitals", "documents/firebase.google.com/docs/auth"]
    ]
    assert [doc.name for doc in outputs["documents"][0]] == requested[0]
    assert len(outputs["document"]) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "names, expected",
    [
        ([" "], "at least one"),
        ([f"documents/web.dev/{i}" for i in range(21)], "at most 20"),
    ],
)
async def test_get_rejects_empty_and_oversized_requests(names, expected):
    with pytest.raises(BlockInputError, match=expected):
        await _outputs(GetGoogleDeveloperDocsBlock(), _get_input(names))


def _ask_input(**fields) -> AskGoogleDeveloperDocsBlock.Input:
    return AskGoogleDeveloperDocsBlock.Input.model_validate(
        {"credentials": TEST_CREDENTIALS_INPUT, "question": "How?", **fields}
    )


@pytest.mark.asyncio
async def test_ask_filters_sites_and_skips_references_without_a_chunk():
    block = AskGoogleDeveloperDocsBlock()
    bodies: list[dict] = []

    async def answer(api_key: str, body: dict) -> dict:
        bodies.append(body)
        return {
            "answer": {
                "answerText": "Like this.",
                "references": [
                    {"documentReference": {"documentChunk": {"parent": "documents/a"}}},
                    {"documentReference": {}},
                    {},
                ],
            }
        }

    block._answer = answer
    outputs = await _outputs(block, _ask_input(sites=["firebase.google.com"]))
    assert bodies == [
        {"query": "How?", "filter": 'data_source = "firebase.google.com"'}
    ]
    assert outputs["answer"] == ["Like this."]
    assert [s.document_name for s in outputs["sources"][0]] == ["documents/a"]
    assert outputs["document_names"] == [["documents/a"]]


@pytest.mark.asyncio
async def test_ask_points_to_search_when_the_answer_quota_runs_out():
    block = AskGoogleDeveloperDocsBlock()

    async def answer(api_key: str, body: dict) -> dict:
        raise DeveloperKnowledgeError(429, "Quota exceeded.", "RATE_LIMIT_EXCEEDED")

    block._answer = answer
    with pytest.raises(BlockExecutionError, match="Search Google Developer Docs"):
        await _outputs(block, _ask_input())
