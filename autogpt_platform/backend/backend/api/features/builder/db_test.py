"""Unit tests for builder search.

Covers the block scoring/index logic that the /builder/search endpoint
depends on. The behavioural tests patch the in-memory block index with a
small set of fake entries so they're deterministic and don't depend on the
real ~400-block registry; one test exercises the real index builder.
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

import backend.api.features.builder.db as db
from backend.api.features.builder.model import SearchEntry
from backend.api.features.builder.routes import sanitize_query
from backend.blocks._base import BlockInfo, BlockType
from backend.util.text import split_camelcase


class _EmptyInputSchema:
    def get_credentials_fields_info(self):
        return {}

    def get_credentials_fields(self):
        return {}


def _block_info(block_id: str, name: str) -> BlockInfo:
    return BlockInfo(
        id=block_id,
        name=name,
        inputSchema={},
        outputSchema={},
        costs=[],
        description="",
        categories=[],
        contributors=[],
        staticOutput=False,
        uiType="",
    )


def _block(block_id: str, name: str, block_type: BlockType):
    class FakeBlock:
        id = block_id
        disabled = False
        categories = []
        input_schema = _EmptyInputSchema()

        def __init__(self):
            self.id = block_id
            self.name = name
            self.block_type = block_type
            self.disabled = False
            self.categories = []
            self.input_schema = _EmptyInputSchema()

        def get_info(self):
            return _block_info(block_id, name)

    return FakeBlock


@pytest.fixture
def mixed_blocks(monkeypatch):
    blocks = {
        "input": _block("input", "Input", BlockType.INPUT),
        "webhook": _block("webhook", "Webhook", BlockType.WEBHOOK),
        "webhook_manual": _block(
            "webhook_manual", "Webhook Manual", BlockType.WEBHOOK_MANUAL
        ),
        "output": _block("output", "Output", BlockType.OUTPUT),
        "standard": _block("standard", "Action", BlockType.STANDARD),
    }
    monkeypatch.setattr(db, "load_all_blocks", lambda: blocks)
    db._get_static_counts.cache_clear()
    return blocks


def test_get_blocks_treats_webhook_triggers_as_input_blocks(mixed_blocks):
    response = db.get_blocks(type="input")

    assert {block.id for block in response.blocks} == {
        "input",
        "webhook",
        "webhook_manual",
    }


def test_get_blocks_excludes_webhook_triggers_from_action_blocks(mixed_blocks):
    response = db.get_blocks(type="action")

    assert {block.id for block in response.blocks} == {"standard"}


@pytest.mark.asyncio
async def test_static_counts_classify_webhook_triggers_as_input_blocks(
    mixed_blocks, monkeypatch
):
    store_agent = SimpleNamespace(
        prisma=lambda: SimpleNamespace(count=AsyncMock(return_value=0))
    )
    monkeypatch.setattr(db.prisma.models, "StoreAgent", store_agent)

    counts = await db._get_static_counts()

    assert counts["input_blocks"] == 3
    assert counts["action_blocks"] == 1
    assert counts["output_blocks"] == 1


def _entry(
    name: str,
    normalized_name: str,
    searchable_text: str,
    *,
    is_integration: bool = False,
    has_llm_model: bool = False,
) -> db._BlockIndexEntry:
    return db._BlockIndexEntry(
        block_info=BlockInfo.model_construct(id=name, name=name),
        normalized_name=normalized_name,
        name_sort_key=name.lower(),
        searchable_text=searchable_text,
        is_integration=is_integration,
        has_llm_model=has_llm_model,
    )


def _patch_index(mocker, entries: list[db._BlockIndexEntry]) -> None:
    mocker.patch.object(
        db,
        "_get_block_search_index",
        return_value=tuple(entries),
    )


# ============================================================================
# Scoring formula — locked so "ranking identical" can't silently regress
# ============================================================================


def test_score_primary_fields_regression():
    # name.startswith(query) -> +90, plus SequenceMatcher(name, query) contribution
    assert (
        db._score_primary_fields("youtube transcript", "get the transcript", "youtube")
        == 120.0
    )
    # unrelated name/description -> small fuzzy-only score, below threshold
    assert db._score_primary_fields("foo bar", "baz", "xyzzy") == 6.25
    # exact name match is the top of the scale
    assert db._score_primary_fields("exact", "some desc", "exact") == pytest.approx(
        177.14285714285714
    )


# ============================================================================
# Block text search — matching, filtering, thresholds
# ============================================================================


def test_text_search_matches_expected_block(mocker):
    _patch_index(
        mocker,
        [
            _entry("YoutubeTranscript", "youtube transcript", "get the transcript"),
            _entry("WeatherForecast", "weather forecast", "current weather conditions"),
            _entry("SendEmail", "send email", "send an email message"),
        ],
    )

    results, blocks, integrations = db._text_search_blocks(
        query="youtube", include_blocks=True, include_integrations=True
    )

    assert [r.item.name for r in results] == ["YoutubeTranscript"]
    assert (blocks, integrations) == (1, 0)


def test_integration_filter(mocker):
    _patch_index(
        mocker,
        [
            _entry("PlainBlock", "plain block", "does things", is_integration=False),
            _entry("ApiBlock", "api block", "calls an api", is_integration=True),
        ],
    )

    blocks_only, b_count, i_count = db._collect_block_results(
        include_blocks=True, include_integrations=False
    )
    assert [r.item.name for r in blocks_only] == ["PlainBlock"]
    assert (b_count, i_count) == (1, 0)

    integrations_only, b_count, i_count = db._collect_block_results(
        include_blocks=False, include_integrations=True
    )
    assert [r.item.name for r in integrations_only] == ["ApiBlock"]
    assert (b_count, i_count) == (0, 1)


def test_threshold_filtering(mocker):
    # A query that only weakly fuzzy-matches scores below
    # MIN_SCORE_FOR_FILTERED_RESULTS and is dropped.
    _patch_index(
        mocker,
        [
            _entry("Calculator", "calculator", "add two numbers together"),
            _entry("Note", "note", "a sticky note"),
        ],
    )
    below, _, _ = db._text_search_blocks(
        query="xyzzy", include_blocks=True, include_integrations=True
    )
    assert below == []

    # An exact-name query clears the threshold.
    _patch_index(mocker, [_entry("ExactName", "exact", "some desc")])
    above, _, _ = db._text_search_blocks(
        query="exact", include_blocks=True, include_integrations=True
    )
    assert [r.item.name for r in above] == ["ExactName"]


def test_query_results_are_subset_of_full_listing(mocker):
    entries = [
        _entry("YoutubeTranscript", "youtube transcript", "get the transcript"),
        _entry("WeatherForecast", "weather forecast", "current weather conditions"),
    ]
    _patch_index(mocker, entries)

    listed, _, _ = db._collect_block_results(
        include_blocks=True, include_integrations=True
    )
    matched, _, _ = db._text_search_blocks(
        query="youtube", include_blocks=True, include_integrations=True
    )

    assert {r.item.name for r in listed} == {"YoutubeTranscript", "WeatherForecast"}
    assert {r.item.name for r in matched} == {"YoutubeTranscript"}
    assert len(matched) < len(listed)


# ============================================================================
# LLM-model bonus — the build-time/query-time split must preserve the +20
# ============================================================================


def test_query_matches_llm_model():
    a_model_name = db.llm_models[0]
    assert db._query_matches_llm_model(a_model_name) is True
    assert db._query_matches_llm_model("definitely-not-a-model-name") is False


def test_llm_model_bonus_adds_twenty():
    # Use a real model name as both the block name and the query so the base
    # score clears the threshold and the only difference is the LLM bonus.
    model_query = db.llm_models[0]
    with_llm = _entry("M", model_query, "", has_llm_model=True)
    without_llm = _entry("M", model_query, "", has_llm_model=False)

    scored_with = db._score_block_entry(with_llm, model_query)
    scored_without = db._score_block_entry(without_llm, model_query)

    assert scored_with is not None and scored_without is not None
    assert scored_with.score - scored_without.score == 20


# ============================================================================
# Index builder — exercised against the real block registry
# ============================================================================


def test_index_excludes_disabled_and_excluded_blocks():
    db._get_block_search_index.cache_clear()
    entries = db._get_block_search_index()
    db._get_block_search_index.cache_clear()

    assert len(entries) > 0
    entry_ids = {entry.block_info.id for entry in entries}
    assert entry_ids.isdisjoint(db.EXCLUDED_BLOCK_IDS)

    sample = entries[0]
    assert sample.normalized_name
    assert sample.block_info.name
    assert sample.normalized_name == split_camelcase(sample.block_info.name).lower()


# ============================================================================
# Orchestration — concurrent branches are all merged (gather regression guard)
# ============================================================================


async def test_build_cached_search_results_merges_all_branches(mocker):
    _patch_index(
        mocker,
        [_entry("YoutubeTranscript", "youtube transcript", "get the transcript")],
    )
    library_item = db._ScoredItem(
        item=BlockInfo.model_construct(id="lib", name="LibAgent"),
        filter_type="my_agents",
        score=100.0,
        sort_key="libagent",
    )
    marketplace_item = db._ScoredItem(
        item=BlockInfo.model_construct(id="mkt", name="StoreAgent"),
        filter_type="marketplace_agents",
        score=80.0,
        sort_key="storeagent",
    )
    mock_library = mocker.patch.object(
        db, "_search_library", return_value=([library_item], {"my_agents": 3})
    )
    mock_marketplace = mocker.patch.object(
        db,
        "_search_marketplace",
        return_value=([marketplace_item], {"marketplace_agents": 9}),
    )

    # Call the undecorated function to bypass the Redis-backed @cached wrapper.
    result = await db._build_cached_search_results.__wrapped__(
        "user-1",
        "youtube",
        ("blocks", "integrations", "marketplace_agents", "my_agents"),
        (),
        None,
        None,
    )

    # Items are merged and ordered by descending score (170 > 100 > 80).
    assert [item.name for item in result.items] == [
        "YoutubeTranscript",
        "LibAgent",
        "StoreAgent",
    ]
    assert result.total_items == {
        "blocks": 1,
        "integrations": 0,
        "marketplace_agents": 9,
        "my_agents": 3,
    }
    # Each branch is awaited exactly once with the expected arguments.
    mock_library.assert_awaited_once_with("user-1", "youtube", "youtube", None, None)
    # The user travels with it, so a query too long for the search engine is
    # reported against whoever searched.
    mock_marketplace.assert_awaited_once_with([], "youtube", "youtube", "user-1")


def test_search_blocks_routes_query_vs_listing(mocker):
    _patch_index(
        mocker,
        [
            _entry("YoutubeTranscript", "youtube transcript", "get the transcript"),
            _entry("WeatherForecast", "weather forecast", "current weather"),
        ],
    )

    # Query present -> text search returns only matching blocks.
    items, totals = db._search_blocks("youtube", "youtube", True, True)
    assert [i.item.name for i in items] == ["YoutubeTranscript"]
    assert totals == {"blocks": 1, "integrations": 0}

    # No query -> full block listing.
    items, totals = db._search_blocks("", "", True, True)
    assert {i.item.name for i in items} == {"YoutubeTranscript", "WeatherForecast"}
    assert totals == {"blocks": 2, "integrations": 0}


def test_block_searchable_text_includes_field_descriptions():
    block: Any = SimpleNamespace(
        description="My Block",
        input_schema=SimpleNamespace(
            model_fields={
                "keyword": SimpleNamespace(description="A searchable keyword"),
                "plain": SimpleNamespace(description=""),  # no description -> skipped
            }
        ),
    )
    assert db._block_searchable_text(block) == "my block keyword: a searchable keyword"


@pytest.mark.asyncio
async def test_update_search_requires_exact_owner_and_org(mocker) -> None:
    """An id from another user or workspace never updates that row; the caller
    gets an entry of their own in this workspace instead."""
    client = MagicMock(
        update_many=AsyncMock(return_value=0),
        create=AsyncMock(return_value=MagicMock(id="new-search")),
    )
    mocker.patch("prisma.models.BuilderSearchHistory.prisma", return_value=client)

    returned = await db.update_search(
        "user-1",
        SearchEntry(search_query="agents", search_id="foreign-search"),
        organization_id="org-1",
        team_id_restriction="team-1",
    )

    assert returned == "new-search"
    created = client.create.await_args.kwargs["data"]
    assert (created["userId"], created["organizationId"], created["teamId"]) == (
        "user-1",
        "org-1",
        "team-1",
    )
    client.update_many.assert_awaited_once_with(
        where={
            "id": "foreign-search",
            "userId": "user-1",
            "organizationId": "org-1",
            "teamId": "team-1",
        },
        data={
            "searchQuery": "agents",
            "filter": [],
            "byCreator": [],
        },
    )


@pytest.mark.asyncio
async def test_get_recent_searches_org_home_uses_only_active_teams(mocker) -> None:
    client = MagicMock(find_many=AsyncMock(return_value=[]))
    mocker.patch("prisma.models.BuilderSearchHistory.prisma", return_value=client)
    mocker.patch.object(
        db,
        "get_user_team_ids",
        AsyncMock(return_value=["team-active"]),
    )

    await db.get_recent_searches("user-1", organization_id="org-1")

    client.find_many.assert_awaited_once_with(
        where={
            "userId": "user-1",
            "organizationId": "org-1",
            "OR": [
                {"teamId": None},
                {"teamId": {"in": ["team-active"]}},
            ],
        },
        order={"updatedAt": "desc"},
        take=5,
    )


@pytest.mark.asyncio
async def test_get_recent_searches_explicit_team_is_exact(mocker) -> None:
    client = MagicMock(find_many=AsyncMock(return_value=[]))
    mocker.patch("prisma.models.BuilderSearchHistory.prisma", return_value=client)

    await db.get_recent_searches(
        "user-1",
        organization_id="org-1",
        team_id_restriction="team-1",
    )

    assert client.find_many.await_args.kwargs["where"] == {
        "userId": "user-1",
        "organizationId": "org-1",
        "teamId": "team-1",
    }


@pytest.mark.asyncio
async def test_builder_library_search_escapes_underscore_exactly_once(mocker):
    """The route no longer pre-escapes, and the library DB layer escapes once,
    so `send_email` is a literal `send\\_email` LIKE pattern (#15660)."""
    mocker.patch("prisma.models.AgentGraph.prisma").return_value.find_many = AsyncMock(
        return_value=[]
    )
    find_many = AsyncMock(return_value=[])
    library_agent = mocker.patch("prisma.models.LibraryAgent.prisma")
    library_agent.return_value.find_many = find_many
    library_agent.return_value.count = AsyncMock(return_value=0)
    mocker.patch(
        "backend.api.features.library.db._fetch_execution_counts",
        new=AsyncMock(return_value={}),
    )
    mocker.patch(
        "backend.api.features.library.db._fetch_schedule_info",
        new=AsyncMock(return_value={}),
    )

    query = sanitize_query("  send_email  ")
    assert query == "send_email"
    await db._search_library("user-1", query, query.lower())

    where = find_many.call_args.kwargs["where"]
    assert {"name": {"contains": r"send\_email", "mode": "insensitive"}} in where["OR"]


@pytest.mark.parametrize(
    "raw, expected",
    [
        (None, None),
        ("  send_email ", "send_email"),
        ("it's 50% [x]", "it's 50% [x]"),
        ("a" * 150, "a" * 100),
    ],
)
def test_builder_sanitize_query_only_trims_and_caps(raw, expected):
    assert sanitize_query(raw) == expected


def test_builder_sanitize_query_rejects_nul():
    with pytest.raises(ValueError):
        sanitize_query("a\x00b")
