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
def test_a_job_only_a_gateway_covers_lists_it_once_connected(index, query):
    result = index.search(query, connections=WITH_AIMLAPI)
    assert _gateway_ids(result) == [AIMLAPI]
    assert result.gateways[0].connected is True


@pytest.mark.parametrize(
    "query",
    [
        "tiktok profile",
        "amazon product reviews",
        "stock price",
        "tarot reading",
        "Amazon product customer reviews by ASIN",
        "reddit search posts comments",
        "send email",
    ],
)
def test_a_gateway_the_user_has_not_connected_is_never_offered(index, query):
    result = index.search(query, connections=NOTHING)
    assert _gateway_ids(result) == []
    assert AIMLAPI not in result.ids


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


@pytest.mark.parametrize(
    "query",
    [
        # What Otto searched for Amazon reviews: "customer" reads as Customer.io.
        "Amazon product customer reviews by ASIN",
        "scrape Amazon reviews (Apify, Bright Data, web scraper)",
        "reddit search posts comments",
    ],
)
def test_a_named_service_that_covers_less_does_not_hide_a_gateway(index, query):
    result = index.search(query, connections=WITH_AIMLAPI)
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


@pytest.mark.parametrize("connections", [NOTHING, WITH_AIMLAPI], ids=["off", "on"])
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
def test_a_gateway_asked_for_by_name_leads_the_hits(index, query, first, connections):
    result = index.search(query, connections=connections)
    assert result.ids[0] == first
    assert _gateway_ids(result) == []


@pytest.mark.parametrize(
    "connections",
    [NOTHING, ConnectionState(providers=frozenset({"aiml_api"}))],
    ids=["off", "on"],
)
@pytest.mark.parametrize("query", ["shopping prices", "seo keywords", "web search"])
def test_the_blocks_behind_a_gateway_are_offered_only_for_workflows(
    index, query, connections
):
    def offered(context):
        found = index.search(query, connections=connections, context=context, limit=50)
        return {name for name in found.names if name.startswith("AimlTools")}

    assert offered("direct") == set()
    assert "AimlToolsRunBlock" in offered("graph")


def test_a_graph_search_or_a_kind_filter_lists_no_gateway(index):
    for options in ({"context": "graph"}, {"kind": "block"}):
        result = index.search("tiktok profile", connections=WITH_AIMLAPI, **options)
        assert result.gateways == []


def _hit(name: str, coverage: float, score: float, connected: bool | None) -> SearchHit:
    entry = CapabilityEntry(id=name, kind="mcp_server", name=name, purpose=name)
    return SearchHit(entry=entry, score=score, coverage=coverage, connected=connected)


def test_connected_gateways_are_ordered_by_fit_and_capped():
    hits = [
        _hit("not connected", 3.0, 9.0, False),
        _hit("weak", 0.0, 0.0, True),
        _hit("fit", 2.0, 1.0, True),
        _hit("better fit", 2.0, 2.0, True),
        _hit("best fit", 3.0, 0.5, True),
    ]
    chosen = select_gateways(hits, best_coverage=2.0)
    assert [hit.entry.name for hit in chosen] == ["best fit", "better fit", "fit"]


def test_a_connected_gateway_is_listed_whatever_a_query_without_a_service_says():
    hits = [_hit("gateway", 0.0, 0.0, True)]
    assert select_gateways(hits, best_coverage=3.0) == hits


@pytest.mark.parametrize("connected", [False, None], ids=["off", "unknown"])
@pytest.mark.parametrize("service_named", [False, True], ids=["unnamed", "named"])
@pytest.mark.parametrize("coverage, best", [(3.0, 0.0), (1.0, 1.0), (0.0, 0.0)])
def test_an_unconnected_gateway_is_never_listed(
    coverage, best, service_named, connected
):
    hits = [_hit("gateway", coverage, 1.0, connected)]
    assert select_gateways(hits, best, service_named=service_named) == []


@pytest.mark.parametrize(
    "coverage, best, listed",
    [
        (3.0, 1.0, True),
        (2.0, 1.0, True),
        (2.0, 2.0, False),
        (1.0, 0.0, False),
        (1.5, 1.0, False),
    ],
)
def test_beside_a_named_service_a_gateway_has_to_cover_more(coverage, best, listed):
    hits = [_hit("gateway", coverage, 1.0, True)]
    kept = select_gateways(hits, best, service_named=True)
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
