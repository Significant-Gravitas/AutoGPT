"""Which tool gateways a search lists beside its hits, on the real catalog."""

from unittest.mock import patch

import pytest

from backend.copilot.tools import TOOL_GROUPS, TOOL_REGISTRY

from .gateways import gateway_how, gateway_note, select_gateways
from .index import CapabilityIndex, SearchHit, SearchResult
from .models import CapabilityEntry
from .ranking import ConnectionState
from .registry import build_entries

AIMLAPI = "mcp:mcp.aimlapi.com"
COMPOSIO = "mcp:connect.composio.dev"
AIMLAPI_URL = "https://mcp.aimlapi.com/mcp"
COMPOSIO_URL = "https://connect.composio.dev/mcp"
NOTHING = ConnectionState()
WITH_AIMLAPI = ConnectionState(server_urls=frozenset({AIMLAPI_URL}))


@pytest.fixture(scope="module")
def index() -> CapabilityIndex:
    with patch("backend.copilot.tools.bash_exec.has_full_sandbox", return_value=True):
        return CapabilityIndex(
            build_entries(TOOL_REGISTRY, TOOL_GROUPS, include_disabled_blocks=True)
        )


def _gateway_ids(result: SearchResult) -> list[str]:
    return [hit.entry.id for hit in result.gateways]


@pytest.mark.parametrize(
    "query",
    [
        "tiktok profile",
        "TikTok profile",
        "youtube comments",
        "instagram posts",
        "amazon product reviews",
        "app store reviews",
        "stock price",
    ],
)
def test_a_job_only_a_gateway_covers_lists_it_before_it_is_connected(index, query):
    result = index.search(query, connections=NOTHING)
    assert _gateway_ids(result) == [AIMLAPI]
    assert result.gateways[0].connected is False


@pytest.mark.parametrize("connections", [NOTHING, WITH_AIMLAPI], ids=["off", "on"])
@pytest.mark.parametrize(
    "query, leaders",
    [
        ("screenshot website", {"ScreenshotWebPageBlock"}),
        # The platform tool leads where the environment turns it on.
        ("web search", {"web_search", "SearchTheWebBlock"}),
        ("generate a video", {"AIVideoGeneratorBlock"}),
        ("transcribe audio", {"TranscribeYoutubeVideoBlock"}),
    ],
)
def test_a_gateway_never_outranks_what_does_the_job(index, query, leaders, connections):
    result = index.search(query, connections=connections)
    assert result.names[0] in leaders
    assert AIMLAPI not in result.ids


@pytest.mark.parametrize("connections", [NOTHING, WITH_AIMLAPI], ids=["off", "on"])
@pytest.mark.parametrize(
    "query",
    [
        # What Otto searched for Amazon reviews: "customer" reads as Customer.io.
        "Amazon product customer reviews by ASIN",
        "scrape Amazon reviews (Apify, Bright Data, web scraper)",
        "reddit search posts comments",
    ],
)
def test_a_named_service_that_covers_less_does_not_hide_a_gateway(
    index, query, connections
):
    result = index.search(query, connections=connections)
    assert result.service is not None
    assert _gateway_ids(result) == [AIMLAPI]
    assert AIMLAPI not in result.ids


@pytest.mark.parametrize(
    "query", ["google maps reviews", "reddit posts", "linear issue", "notion page"]
)
def test_a_named_service_that_does_the_job_lists_no_connected_gateway(index, query):
    assert _gateway_ids(index.search(query, connections=WITH_AIMLAPI)) == []


def test_a_connected_gateway_is_offered_for_words_it_does_not_hold(index):
    result = index.search("tarot reading", connections=WITH_AIMLAPI)
    assert _gateway_ids(result) == [AIMLAPI]
    assert _gateway_ids(index.search("tarot reading", connections=NOTHING)) == []


@pytest.mark.parametrize(
    "query",
    [
        "reddit posts",
        "google maps reviews",
        "send email",
        "create spreadsheet",
        # One stray word of the query is in what the gateway covers.
        "pagerduty on call",
        "text compare equals",
    ],
)
def test_a_job_the_platform_does_offers_no_unconnected_gateway(index, query):
    assert _gateway_ids(index.search(query, connections=NOTHING)) == []


@pytest.mark.parametrize(
    "query, first",
    [
        ("aiml", AIMLAPI),
        ("aiml tiktok profile", AIMLAPI),
        ("ai ml api", AIMLAPI),
        ("AI/ML API", AIMLAPI),
        ("composio", COMPOSIO),
        ("composio gmail", COMPOSIO),
    ],
)
def test_a_gateway_asked_for_by_name_leads_the_hits(index, query, first):
    result = index.search(query, connections=WITH_AIMLAPI)
    assert result.ids[0] == first
    assert _gateway_ids(result) == []


def test_a_graph_search_or_a_kind_filter_lists_no_gateway(index):
    for options in ({"context": "graph"}, {"kind": "block"}):
        result = index.search("tiktok profile", connections=WITH_AIMLAPI, **options)
        assert result.gateways == []


def _hit(name: str, coverage: float, score: float, connected: bool) -> SearchHit:
    entry = CapabilityEntry(id=name, kind="mcp_server", name=name, purpose=name)
    return SearchHit(entry=entry, score=score, coverage=coverage, connected=connected)


def test_gateways_are_ordered_by_connection_then_fit_and_capped():
    hits = [
        _hit("weak", 1.0, 9.0, False),
        _hit("fit", 2.0, 1.0, False),
        _hit("better fit", 2.0, 2.0, False),
        _hit("connected", 0.0, 0.0, True),
        _hit("third", 2.0, 0.5, False),
    ]
    chosen = select_gateways(hits, best_coverage=2.0, concepts=3)
    assert [hit.entry.name for hit in chosen] == ["connected", "better fit", "fit"]


@pytest.mark.parametrize(
    "coverage, best, concepts, listed",
    [
        (1.0, 1.0, 1, True),  # the whole query
        (1.0, 1.0, 2, False),  # a tie on one word of it
        (2.0, 2.0, 3, True),
        (1.0, 0.5, 3, True),  # nothing else has even that word
        (0.5, 0.0, 1, False),  # a synonym only
        (1.0, 2.0, 2, False),
    ],
)
def test_an_unconnected_gateway_has_to_fit_the_query(coverage, best, concepts, listed):
    hits = [_hit("gateway", coverage, 1.0, connected=False)]
    assert bool(select_gateways(hits, best, concepts)) is listed


@pytest.mark.parametrize(
    "coverage, best, connected, listed",
    [
        (3.0, 1.0, False, True),
        (2.0, 1.0, False, True),
        (2.0, 2.0, False, False),
        (1.0, 0.0, False, False),
        (1.5, 1.0, False, False),
        (1.0, 1.0, True, False),
    ],
)
def test_beside_a_named_service_a_gateway_has_to_cover_more(
    coverage, best, connected, listed
):
    hits = [_hit("gateway", coverage, 1.0, connected)]
    kept = select_gateways(hits, best, concepts=5, service_named=True)
    assert bool(kept) is listed


def test_how_to_use_a_gateway_names_its_calls_or_points_at_its_own_list():
    how = gateway_how(AIMLAPI_URL, AIMLAPI)
    assert (
        how.index('"jev_tool_search"')
        < how.index('"tools_inspect"')
        < how.index('"tools_run"')
    )
    assert f"describe_capability(id='{COMPOSIO}')" in gateway_how(
        COMPOSIO_URL, COMPOSIO
    )
    assert gateway_note("https://mcp.linear.app/mcp", "mcp:mcp.linear.app") == ""
