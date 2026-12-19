import logging

import pytest
from pydantic import SecretStr

from backend.blocks.perplexity_search._api import check_domain_filter
from backend.blocks.perplexity_search._testdata import (
    ROWS,
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    FakeSearch,
    exception_chain_text,
    run_block,
    search_response,
)
from backend.blocks.perplexity_search.api import PerplexitySearchBlock
from backend.util.exceptions import BlockExecutionError

CONTEXT = (
    "Title: Artemis II\n"
    "URL: https://www.nasa.gov/artemis-ii\n"
    "Snippet: Four astronauts fly around the Moon.\n"
    "\n"
    "Title: Launch schedule\n"
    "URL: https://www.nasa.gov/launches\n"
    "Snippet: Dates of the next launches.\n"
    "\n"
    "Title: Space Launch System\n"
    "URL: https://www.nasa.gov/sls\n"
    "Snippet: The rocket for the Artemis flights."
)
MIXED_200 = ["nasa.gov"] + [f"-site{i}.org" for i in range(199)]
LONGEST_EXCLUDE = "-" + "a" * 248 + ".org"


def _block(fake: FakeSearch) -> PerplexitySearchBlock:
    block = PerplexitySearchBlock()
    block._search = fake
    return block


def _validation_error(**inputs) -> str | None:
    return PerplexitySearchBlock.Input.validate_data(
        {"credentials": TEST_CREDENTIALS_INPUT, "query": "Artemis launch", **inputs}
    )


@pytest.mark.asyncio
async def test_run_sends_the_query_and_yields_every_row():
    fake = FakeSearch(search_response(ROWS))
    outputs = await run_block(_block(fake), query="Artemis launch", max_results=3)

    assert fake.payloads == [
        {"query": "Artemis launch", "max_results": 3, "search_type": "web"}
    ]
    assert [[row.model_dump() for row in rows] for rows in outputs["results"]] == [ROWS]
    assert [row.model_dump() for row in outputs["result"]] == ROWS
    assert outputs["context"] == [CONTEXT]
    assert "error" not in outputs


@pytest.mark.asyncio
@pytest.mark.parametrize("recency", ["hour", "day", "week", "month", "year"])
@pytest.mark.parametrize(
    "domains",
    [
        ["perplexity.ai", "github.com"],
        ["-reddit.com", "-pinterest.com"],
        ["nasa.gov", "-reddit.com"],
        MIXED_200,
        [LONGEST_EXCLUDE],
    ],
    ids=["include-only", "exclude-only", "mixed", "mixed-200", "253-characters"],
)
async def test_run_forwards_optional_filters(domains: list[str], recency: str):
    fake = FakeSearch(search_response([]))
    outputs = await run_block(
        _block(fake),
        query="Artemis launch",
        search_type="fast",
        search_domain_filter=domains,
        search_recency_filter=recency,
    )

    assert fake.payloads == [
        {
            "query": "Artemis launch",
            "max_results": 5,
            "search_type": "fast",
            "search_domain_filter": domains,
            "search_recency_filter": recency,
        }
    ]
    assert outputs["results"] == [[]]
    assert "result" not in outputs
    assert outputs["context"] == [""]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "domains, expected",
    [
        (["perplexity.ai", " "], "cannot be blank"),
        (["-reddit.com", "-"], "cannot be blank"),
        (["perplexity.ai", "-"], "cannot be blank"),
        ([" - "], "cannot be blank"),
        ([" - - - "], "cannot be blank"),
        (MIXED_200[:-1] + [" "], "cannot be blank"),
        ([LONGEST_EXCLUDE + "g"], "at most 253 characters"),
        (["nasa.gov", "a" * 250 + ".org"], "at most 253 characters"),
    ],
    ids=[
        "blank",
        "dash-only",
        "mixed-with-dash-only",
        "dash-in-spaces",
        "dashes-in-spaces",
        "blank-at-200",
        "254-characters-with-prefix",
        "254-characters",
    ],
)
async def test_invalid_domain_filter_is_rejected_before_the_request(
    domains: list[str], expected: str
):
    fake = FakeSearch(search_response([]))
    with pytest.raises(BlockExecutionError, match=expected):
        await run_block(
            _block(fake), query="Artemis launch", search_domain_filter=domains
        )
    assert fake.payloads == []


def test_check_domain_filter_keeps_the_entries_unchanged():
    domains = [" nasa.gov ", "-reddit.com", "my-site.org"]
    check_domain_filter(domains)
    assert domains == [" nasa.gov ", "-reddit.com", "my-site.org"]


def test_more_than_two_hundred_domains_fails_the_schema_check():
    # maxItems in the JSON schema rejects the input before the block runs.
    domains = [f"site{i}.com" for i in range(201)]
    error = _validation_error(search_domain_filter=domains)
    assert error == "search_domain_filter: must have at most 200 items"


@pytest.mark.parametrize(
    "domains",
    [
        [],
        ["perplexity.ai"],
        [f"site{i}.com" for i in range(21)],
        MIXED_200,
        ["-reddit.com"],
    ],
    ids=["empty", "single", "twenty-one", "mixed-200", "single-exclude"],
)
def test_valid_domain_filter_passes_the_schema_check(domains: list[str]):
    assert _validation_error(search_domain_filter=domains) is None


def test_domain_filter_schema_declares_the_limit():
    schema = PerplexitySearchBlock.Input.jsonschema()
    assert schema["properties"]["search_domain_filter"]["maxItems"] == 200


@pytest.mark.parametrize("max_results", [0, 21])
def test_max_results_outside_the_api_range_fails_the_schema_check(max_results: int):
    assert _validation_error(max_results=max_results) is not None


@pytest.mark.parametrize("max_results", [1, 20])
def test_max_results_inside_the_api_range_passes_the_schema_check(max_results: int):
    assert _validation_error(max_results=max_results) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("search_type, cost", [("web", 0.005), ("fast", 0.001)])
async def test_run_records_provider_cost(search_type: str, cost: float):
    block = _block(FakeSearch(search_response([])))
    await run_block(block, query="Artemis launch", search_type=search_type)

    assert block.execution_stats.provider_cost == cost
    assert block.execution_stats.provider_cost_type == "cost_usd"


@pytest.mark.asyncio
async def test_client_error_becomes_a_block_error_with_no_cost():
    message = "Perplexity rejected the API key (HTTP 401)."
    block = _block(FakeSearch(search_response([]), error=ValueError(message)))

    with pytest.raises(BlockExecutionError) as exc_info:
        await run_block(block, query="Artemis launch")

    assert str(exc_info.value) == message
    assert block.execution_stats.provider_cost is None


@pytest.mark.asyncio
async def test_key_with_newline_never_reaches_error_output_or_logs(caplog):
    key = "pplx-abc\nX-Injected: 1"
    credentials = TEST_CREDENTIALS.model_copy(update={"api_key": SecretStr(key)})
    caplog.set_level(logging.DEBUG)

    with pytest.raises(BlockExecutionError) as exc_info:
        await run_block(PerplexitySearchBlock(), credentials, query="Artemis launch")

    text = exception_chain_text(exc_info.value)
    assert "cannot be sent in an HTTP header" in text
    assert "pplx-abc" not in text
    assert "pplx-abc" not in caplog.text
    assert "Authorization" not in text
    assert "Authorization" not in caplog.text
