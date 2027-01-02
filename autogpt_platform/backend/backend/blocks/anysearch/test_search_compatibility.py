"""Saved selections, partial failures and optional statistics in both search blocks."""

import pytest
from pydantic import ValidationError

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
@pytest.mark.parametrize("tag", ["security.vuln", "cybersecurity.vuln"])
async def test_parallel_old_security_domain_matches_cybersecurity_tag(tag):
    payloads = []

    def spy(creds, payload):
        payloads.append(payload)
        return _search_response([])

    block = AnySearchParallelSearchBlock()
    _mock_block(block, {"_search": spy})

    await _collect(
        block,
        {
            "credentials": TEST_CREDENTIALS_INPUT,
            "queries": ["a", "b"],
            "domain": "security",
            "sub_domain": tag,
        },
    )

    assert [p["tag"] for p in payloads] == ["cybersecurity.vuln"] * 2


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_search_blank_query_rejected_upfront(query):
    with pytest.raises(ValidationError, match="must not be empty or blank"):
        AnySearchBlock.Input.model_validate(
            {"credentials": TEST_CREDENTIALS_INPUT, "query": query}
        )


@pytest.mark.asyncio
async def test_parallel_blank_entry_keeps_position_and_others_run():
    """Blank entries become error groups in place; valid queries still
    run and no request is sent for the blank ones."""
    sent: list[str] = []

    def fn(creds, payload):
        sent.append(payload["query"])
        return _search_response([_row()])

    block = AnySearchParallelSearchBlock()
    _mock_block(block, {"_search": fn})

    outputs = await _collect(
        block,
        {
            "credentials": TEST_CREDENTIALS_INPUT,
            "queries": ["first", "   ", "", "last"],
            "max_results": 1,
        },
    )

    groups = outputs["results"]
    assert [g.query for g in groups] == ["first", "   ", "", "last"]
    assert groups[0].error == "" and len(groups[0].results) == 1
    for blank in groups[1:3]:
        assert blank.error == "query must not be empty or blank"
        assert blank.results == []
        assert blank.request_id == ""
        assert blank.metadata is None
    assert groups[3].error == "" and len(groups[3].results) == 1
    assert sorted(sent) == ["first", "last"]


@pytest.mark.asyncio
async def test_parallel_all_blank_sends_no_requests():
    sent: list[str] = []

    def fn(creds, payload):
        sent.append(payload["query"])
        return _search_response([_row()])

    block = AnySearchParallelSearchBlock()
    _mock_block(block, {"_search": fn})

    outputs = await _collect(
        block,
        {"credentials": TEST_CREDENTIALS_INPUT, "queries": ["", "  "]},
    )

    assert sent == []
    assert all(
        g.error == "query must not be empty or blank" for g in outputs["results"]
    )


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
async def test_search_malformed_metadata_does_not_block_results():
    block = AnySearchBlock()
    _mock_block(
        block,
        {
            "_search": lambda *a, **k: {
                "code": 0,
                "message": "success",
                "request_id": "req-bad-meta",
                "data": {
                    "results": [_row()],
                    "metadata": {
                        "total_results": {"bad": 1},
                        "search_time_ms": "not-a-number",
                    },
                },
            }
        },
    )

    outputs = await _collect(
        block, {"credentials": TEST_CREDENTIALS_INPUT, "query": "q"}
    )

    assert len(outputs["results"]) == 1
    assert "metadata" not in outputs


@pytest.mark.asyncio
async def test_parallel_malformed_metadata_keeps_results():
    block = AnySearchParallelSearchBlock()
    _mock_block(
        block,
        {
            "_search": lambda *a, **k: {
                "code": 0,
                "message": "success",
                "request_id": "rid-bad-meta",
                "data": {
                    "results": [_row()],
                    "metadata": {
                        "total_results": {"bad": 1},
                        "search_time_ms": "not-a-number",
                    },
                },
            }
        },
    )

    outputs = await _collect(
        block, {"credentials": TEST_CREDENTIALS_INPUT, "queries": ["q"]}
    )

    group = outputs["results"][0]
    assert group.error == ""
    assert len(group.results) == 1
    assert group.metadata is None


@pytest.mark.asyncio
async def test_parallel_groups_carry_metadata_and_published_at():
    """Each succeeded group pins its own service metadata and per-result
    published_at/read_id; a response without metadata leaves it None."""

    def fn(creds, payload):
        if payload["query"] == "meta":
            return {
                "code": 0,
                "message": "success",
                "request_id": "rid-meta",
                "data": {
                    "results": [
                        {
                            **_row(),
                            "published_at": "2026-11-13T06:22:57Z",
                        }
                    ],
                    "metadata": {"total_results": 1, "search_time_ms": 1846},
                },
            }
        return _search_response([_row()])

    block = AnySearchParallelSearchBlock()
    _mock_block(block, {"_search": fn})

    outputs = await _collect(
        block,
        {"credentials": TEST_CREDENTIALS_INPUT, "queries": ["meta", "plain"]},
    )

    groups = outputs["results"]
    assert groups[0].metadata is not None
    assert groups[0].metadata.total_results == 1
    assert groups[0].metadata.search_time_ms == 1846
    assert groups[0].results[0].published_at == "2026-11-13T06:22:57Z"
    assert groups[1].metadata is None
