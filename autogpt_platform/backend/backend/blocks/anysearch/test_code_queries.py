"""Precision results and full-read parameter validation."""

import pytest
from pydantic import ValidationError

from backend.blocks.anysearch._api import result_from_dict
from backend.blocks.anysearch.parallel_search import AnySearchParallelSearchBlock
from backend.blocks.anysearch.search import AnySearchBlock
from backend.blocks.anysearch.test_helpers import (
    TEST_CREDENTIALS_INPUT,
    _collect,
    _mock_block,
    _row,
    _search_response,
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tag,content,read_id",
    [
        (
            "code.doc",
            "> read_id: github.com/mpilhlt/pdf-tei-editor#github:361be68d69086d1da3d001923337fe47\n\n# Backend Class Dependencies",
            "github.com/mpilhlt/pdf-tei-editor#github:361be68d69086d1da3d001923337fe47",
        ),
        (
            "code.qa",
            "> read_id: github.com/fastapi/fastapi#issue:4681\n\n",
            "github.com/fastapi/fastapi#issue:4681",
        ),
        (
            "code.snippet",
            "// read_id: github.com/kludex/uvicorn@a99c1b76ee9caea67ff98e2ccc457bd372db193f:uvicorn/config.py\n",
            "github.com/kludex/uvicorn@a99c1b76ee9caea67ff98e2ccc457bd372db193f:uvicorn/config.py",
        ),
    ],
)
async def test_search_code_precision_result_exposes_read_id(tag, content, read_id):
    """First hop of a two-hop code read: the real precision response puts
    read_id on the first content line; the block surfaces it top-level
    while keeping the original content."""
    block = AnySearchBlock()
    _mock_block(
        block,
        {
            "_search": lambda *a, **k: _search_response(
                [
                    {
                        "title": "t",
                        "url": "https://example.test",
                        "content": content,
                        "published_at": "2026-11-13T06:22:57Z",
                    }
                ]
            )
        },
    )

    outputs = await _collect(
        block,
        {
            "credentials": TEST_CREDENTIALS_INPUT,
            "query": "q",
            "domain": "code",
            "sub_domain": tag,
            "sub_domain_params": {"precision": "true"},
        },
    )

    result = outputs["result"]
    assert result.read_id == read_id
    assert result.content == content
    assert result.published_at == "2026-11-13T06:22:57Z"


@pytest.mark.parametrize(
    "params,match",
    [
        (
            {"precision": "true", "read_id": "some-id"},
            "Do not send precision and read_id together",
        ),
        (
            {"precision": True, "read_id": "some-id"},
            "Do not send precision and read_id together",
        ),
        ({"read_id": ""}, "nonempty read_id"),
        ({"read_id": "   "}, "nonempty read_id"),
        ({"read_id": None}, "nonempty read_id"),
        ({"read_id": 42}, "nonempty read_id"),
    ],
)
def test_search_code_read_params_validated(params, match):
    with pytest.raises(ValidationError, match=match):
        AnySearchBlock.Input.model_validate(
            {
                "credentials": TEST_CREDENTIALS_INPUT,
                "query": "q",
                "domain": "code",
                "sub_domain": "code.doc",
                "sub_domain_params": params,
            }
        )


@pytest.mark.parametrize("precision", ["false", False, None])
def test_disabled_precision_allows_a_code_read_id(precision):
    AnySearchBlock.Input.model_validate(
        {
            "credentials": TEST_CREDENTIALS_INPUT,
            "query": "q",
            "domain": "code",
            "sub_domain": "code.doc",
            "sub_domain_params": {"precision": precision, "read_id": "some-id"},
        }
    )


@pytest.mark.parametrize("precision", ["true", True])
def test_precision_enabled_accepts_documented_values(precision):
    result = result_from_dict(
        {"content": "> read_id: github.com/fastapi/fastapi#issue:4681\n"},
        tag="code.qa",
        params={"precision": precision},
    )
    assert result.read_id == "github.com/fastapi/fastapi#issue:4681"


def test_non_code_tag_rejects_a_read_id():
    with pytest.raises(
        ValidationError, match="only supported for code.doc, code.qa and code.snippet"
    ):
        AnySearchBlock.Input.model_validate(
            {
                "credentials": TEST_CREDENTIALS_INPUT,
                "query": "q",
                "domain": "finance",
                "sub_domain": "finance.quote",
                "sub_domain_params": {"read_id": "some-id"},
            }
        )


@pytest.mark.parametrize("read_id", [None, "", "   "])
def test_non_code_tag_allows_empty_read_id(read_id):
    AnySearchBlock.Input.model_validate(
        {
            "credentials": TEST_CREDENTIALS_INPUT,
            "query": "q",
            "domain": "finance",
            "sub_domain": "finance.quote",
            "sub_domain_params": {"read_id": read_id},
        }
    )


@pytest.mark.parametrize(
    "params,match",
    [
        (
            {"precision": "true", "read_id": "some-id"},
            "Do not send precision and read_id together",
        ),
        ({"read_id": ""}, "nonempty read_id"),
        ({"read_id": "   "}, "nonempty read_id"),
        (
            {"read_id": "some-id"},
            "Use a single query to avoid reading the same read_id twice",
        ),
    ],
)
def test_parallel_shared_code_params_validated(params, match):
    with pytest.raises(ValidationError, match=match):
        AnySearchParallelSearchBlock.Input.model_validate(
            {
                "credentials": TEST_CREDENTIALS_INPUT,
                "queries": ["a", "b"],
                "domain": "code",
                "sub_domain": "code.doc",
                "sub_domain_params": params,
            }
        )


@pytest.mark.asyncio
async def test_parallel_blank_query_does_not_count_for_duplicate_read():
    read_id = "github.com/fastapi/fastapi#issue:4681"
    payloads = []

    def spy(creds, payload):
        payloads.append(payload)
        return _search_response([_row()])

    block = AnySearchParallelSearchBlock()
    _mock_block(block, {"_search": spy})
    outputs = await _collect(
        block,
        {
            "queries": ["continue", "   "],
            "sub_domain": "code.qa",
            "sub_domain_params": {"read_id": read_id},
        },
    )

    assert [p["query"] for p in payloads] == ["continue"]
    assert [p["params"] for p in payloads] == [{"read_id": read_id}]
    groups = outputs["results"]
    assert groups[0].error == ""
    assert groups[1].error == "query must not be empty or blank"


@pytest.mark.asyncio
async def test_parallel_single_query_reads_once():
    read_id = "github.com/fastapi/fastapi#issue:4681"
    payloads = []

    def spy(creds, payload):
        payloads.append(payload)
        return _search_response([_row()])

    block = AnySearchParallelSearchBlock()
    _mock_block(block, {"_search": spy})
    await _collect(
        block,
        {
            "queries": ["continue"],
            "sub_domain": "code.qa",
            "sub_domain_params": {"read_id": read_id},
        },
    )
    assert [p["params"] for p in payloads] == [{"read_id": read_id}]
