"""Unit tests for AnySearchBlock (single-query search)."""

import pytest
from pydantic import ValidationError

from backend.blocks.anysearch.search import AnySearchBlock
from backend.blocks.anysearch.test_helpers import (
    TEST_CREDENTIALS_INPUT,
    _collect,
    _mock_block,
    _raise,
    _row,
    _search_response,
)
from backend.util.exceptions import BlockExecutionError, BlockUnknownError


@pytest.mark.asyncio
async def test_search_happy_path():
    block = AnySearchBlock()
    _mock_block(
        block,
        {"_search": lambda *a, **k: _search_response([_row()], request_id="req-x")},
    )

    outputs = await _collect(
        block,
        {"credentials": TEST_CREDENTIALS_INPUT, "query": "q", "max_results": 1},
    )

    assert len(outputs["results"]) == 1
    assert outputs["result"].url == "https://agpt.co"
    assert "AutoGPT" in outputs["context"]
    assert outputs["request_id"] == "req-x"


@pytest.mark.asyncio
async def test_search_forwards_vertical_params():
    captured = {}

    def spy(creds, payload):
        captured.update(payload)
        return _search_response([])

    block = AnySearchBlock()
    _mock_block(block, {"_search": spy})

    outputs = await _collect(
        block,
        {
            "credentials": TEST_CREDENTIALS_INPUT,
            "query": "NVDA earnings",
            "max_results": 3,
            "domain": "finance",
            "sub_domain": "finance.quote",
            "sub_domain_params": {"type": "stock", "symbol": "NVDA"},
        },
    )

    assert captured["tag"] == "finance.quote"
    assert captured["max_results"] == 3
    assert captured["params"] == {"type": "stock", "symbol": "NVDA"}
    assert "domain" not in captured
    assert "sub_domain" not in captured
    assert outputs["results"] == []
    assert "result" not in outputs


@pytest.mark.asyncio
async def test_search_forwards_zone_language_format():
    """zone/language/format pass straight into the /v1/search payload."""
    captured = {}

    def spy(creds, payload):
        captured.update(payload)
        return _search_response([])

    block = AnySearchBlock()
    _mock_block(block, {"_search": spy})

    await _collect(
        block,
        {
            "credentials": TEST_CREDENTIALS_INPUT,
            "query": "q",
            "zone": "cn",
            "language": "zh-CN",
            "format": "markdown",
        },
    )

    assert captured["zone"] == "cn"
    assert captured["language"] == "zh-CN"
    assert captured["format"] == "markdown"


@pytest.mark.asyncio
async def test_search_omits_unset_optional_params():
    captured = {}

    def spy(creds, payload):
        captured.update(payload)
        return _search_response([])

    block = AnySearchBlock()
    _mock_block(block, {"_search": spy})

    await _collect(block, {"credentials": TEST_CREDENTIALS_INPUT, "query": "q"})

    for key in ("tag", "params", "zone", "language", "format"):
        assert key not in captured


def test_domain_requires_matching_sub_domain():
    base = {
        "credentials": TEST_CREDENTIALS_INPUT,
        "query": "q",
        "domain": "finance",
    }

    with pytest.raises(ValidationError, match="sub_domain is required"):
        AnySearchBlock.Input.model_validate(base)

    with pytest.raises(ValidationError, match="must belong"):
        AnySearchBlock.Input.model_validate({**base, "sub_domain": "news.stock"})


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_search_blank_query_rejected_upfront(query):
    with pytest.raises(ValidationError, match="must not be empty or blank"):
        AnySearchBlock.Input.model_validate(
            {"credentials": TEST_CREDENTIALS_INPUT, "query": query}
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
        ({"read_id": ""}, "nonempty read_id"),
        ({"read_id": "   "}, "nonempty read_id"),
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


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["asset", "malware", "threat_intel", "vuln"])
@pytest.mark.parametrize("domain", [None, "security", "cybersecurity"])
async def test_saved_tag_only_changes_the_search_tag(suffix, domain):
    saved = {
        "query": "q",
        "domain": domain,
        "sub_domain": f"security.{suffix}",
        "sub_domain_params": {"domain": "security"},
    }
    block = AnySearchBlock()
    captured = {}

    def spy(creds, payload):
        captured.update(payload)
        return _search_response([])

    _mock_block(block, {"_search": spy})
    await _collect(block, saved)
    assert captured["tag"] == f"cybersecurity.{suffix}"
    assert captured["params"] == {"domain": "security"}
    assert saved["sub_domain"] == f"security.{suffix}"


@pytest.mark.asyncio
async def test_search_old_security_domain_matches_cybersecurity_tag():
    """A workflow saved with domain=security loads as cybersecurity and
    matches cybersecurity.* tags; the tag goes out exactly as entered."""
    captured = {}

    def spy(creds, payload):
        captured.update(payload)
        return _search_response([])

    block = AnySearchBlock()
    _mock_block(block, {"_search": spy})

    await _collect(
        block,
        {
            "credentials": TEST_CREDENTIALS_INPUT,
            "query": "q",
            "domain": "security",
            "sub_domain": "cybersecurity.vuln",
        },
    )

    assert captured["tag"] == "cybersecurity.vuln"


@pytest.mark.asyncio
async def test_search_metadata_output_when_present():
    block = AnySearchBlock()
    _mock_block(
        block,
        {
            "_search": lambda *a, **k: {
                "code": 0,
                "message": "success",
                "request_id": "req-meta",
                "data": {
                    "results": [_row()],
                    "metadata": {"total_results": 1, "search_time_ms": 1846},
                },
            }
        },
    )

    outputs = await _collect(
        block, {"credentials": TEST_CREDENTIALS_INPUT, "query": "q"}
    )

    assert outputs["metadata"].total_results == 1
    assert outputs["metadata"].search_time_ms == 1846


@pytest.mark.asyncio
async def test_search_no_metadata_output_when_absent():
    """Helper responses carry no metadata key: results still flow and
    no metadata output is emitted (nothing fabricated)."""
    block = AnySearchBlock()
    _mock_block(block, {"_search": lambda *a, **k: _search_response([_row()])})

    outputs = await _collect(
        block, {"credentials": TEST_CREDENTIALS_INPUT, "query": "q"}
    )

    assert len(outputs["results"]) == 1
    assert "metadata" not in outputs


@pytest.mark.asyncio
async def test_search_api_error_raises_block_error():
    block = AnySearchBlock()
    _mock_block(block, {"_search": _raise(ValueError("AnySearch API error: boom"))})

    with pytest.raises(BlockExecutionError, match="Search failed"):
        await _collect(
            block,
            {"credentials": TEST_CREDENTIALS_INPUT, "query": "q"},
        )


@pytest.mark.asyncio
async def test_search_unexpected_exception_propagates():
    """The narrowed except no longer converts arbitrary exceptions to a
    block error - an unexpected failure propagates as unknown."""
    block = AnySearchBlock()
    _mock_block(block, {"_search": _raise(RuntimeError("programmer bug"))})

    with pytest.raises(BlockUnknownError, match="programmer bug"):
        await _collect(
            block,
            {"credentials": TEST_CREDENTIALS_INPUT, "query": "q"},
        )


@pytest.mark.asyncio
async def test_search_missing_results_key_raises_block_error():
    """code=0 with data present but no ``results`` key: the envelope
    contract rejects it (the old code silently returned an empty list)."""
    block = AnySearchBlock()
    _mock_block(
        block,
        {
            "_search": lambda *a, **k: {
                "code": 0,
                "message": "success",
                "request_id": "req-miss",
                "data": {},
            }
        },
    )

    with pytest.raises(BlockExecutionError, match="missing data.results.*req-miss"):
        await _collect(
            block,
            {"credentials": TEST_CREDENTIALS_INPUT, "query": "q"},
        )


@pytest.mark.asyncio
async def test_search_malformed_results_raise_block_error():
    block = AnySearchBlock()
    _mock_block(
        block,
        {
            "_search": lambda *a, **k: {
                "code": 0,
                "message": "success",
                "data": {"results": None},
            }
        },
    )

    with pytest.raises(BlockExecutionError, match="Search failed"):
        await _collect(
            block,
            {"credentials": TEST_CREDENTIALS_INPUT, "query": "q"},
        )


@pytest.mark.asyncio
async def test_search_runs_anonymously_without_credentials():
    """Normal entry path: auth=anonymous and no credential - the block
    still executes and the request carries no Authorization header."""
    captured = {}

    def spy(creds, payload):
        captured["creds"] = creds
        return _search_response([_row()])

    block = AnySearchBlock()
    _mock_block(block, {"_search": spy})
    outputs = await _collect(
        block, {"query": "q", "auth": "anonymous"}, credentials=None
    )
    assert captured["creds"] is None
    assert len(outputs["results"]) == 1
