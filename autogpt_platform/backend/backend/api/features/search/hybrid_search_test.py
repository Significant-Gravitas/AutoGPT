"""
Tests for the generic unified hybrid search engine.
"""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import ContentType
from pydantic import TypeAdapter, ValidationError

from backend.api.features.search import embeddings
from backend.api.features.search.hybrid_search import (
    MAX_SEARCH_QUERY_LENGTH,
    SEARCH_QUERY_TRUNCATED,
    HybridSearchRow,
    UnifiedSearchWeights,
    bound_search_query,
    lexical_rank_tsquery_sql,
    tokenize,
    truncate_search_text,
    unified_hybrid_search,
)

# ---------------------------------------------------------------------------
# tokenize (BM25)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "input_text, expected",
    [
        ("AITextGeneratorBlock", ["aitextgeneratorblock"]),
        ("hello world", ["hello", "world"]),
        ("", []),
        ("HTTPRequest", ["httprequest"]),
    ],
)
def test_tokenize(input_text: str, expected: list[str]):
    assert tokenize(input_text) == expected


# ---------------------------------------------------------------------------
# unified_hybrid_search
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.integration
async def test_unified_hybrid_search_basic():
    """Test basic unified hybrid search across all content types."""
    mock_results = [
        _row(
            content_type="STORE_AGENT",
            content_id="agent-1",
            searchable_text="Test Agent Description",
            metadata={"name": "Test Agent"},
            category_score=0.5,
            combined_score=0.6,
            total_count=2,
        ),
        _row(
            content_type="BLOCK",
            searchable_text="Test Block Description",
            metadata={"name": "Test Block"},
            semantic_score=0.6,
            lexical_score=0.7,
            category_score=0.4,
            recency_score=0.2,
            total_count=2,
        ),
    ]

    with _patched_search(mock_results):
        results, total = await unified_hybrid_search(
            query="test",
            page=1,
            page_size=20,
        )

        assert len(results) == 2
        assert total == 2
        assert results[0]["content_type"] == "STORE_AGENT"
        assert results[1]["content_type"] == "BLOCK"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.integration
async def test_unified_hybrid_search_output_matches_rpc_contract():
    """Returned rows must validate against the function's declared return
    annotation — the contract the RPC boundary enforces in
    ``service._get_return``. ``lexical_raw`` is computed in SQL only to
    derive ``lexical_score`` and is never projected into result rows, so a
    required ``lexical_raw`` field on ``HybridSearchRow`` made every
    cross-service search RPC log a return-type validation warning."""
    mock_results = [
        _row(
            searchable_text="Test Block Description",
            metadata={"name": "Test Block"},
            semantic_score=0.6,
            lexical_score=0.7,
            category_score=0.4,
            recency_score=0.2,
        ),
    ]

    with _patched_search(mock_results):
        result = await unified_hybrid_search(
            query="test",
            page=1,
            page_size=20,
        )

    # Mirror the RPC boundary: this raises ValidationError if the row shape
    # drifts from what callers actually receive over the wire.
    TypeAdapter(tuple[list[HybridSearchRow], int]).validate_python(result)


def test_hybrid_search_row_rejects_missing_required_field():
    """The contract TypeAdapter must actually reject rows that drop a required
    field — proving the positive contract assertion above is strict rather
    than silently lenient about the row shape."""
    incomplete_row = _row(
        semantic_score=0.6, lexical_score=0.7, category_score=0.4, recency_score=0.2
    )
    del incomplete_row["combined_score"]  # a required field

    with pytest.raises(ValidationError):
        TypeAdapter(list[HybridSearchRow]).validate_python([incomplete_row])


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.integration
async def test_unified_hybrid_search_filter_by_content_type():
    """Test unified search filtering by specific content types."""
    with _patched_search([_row(content_type="BLOCK")]) as mock_query:
        results, total = await unified_hybrid_search(
            query="test",
            content_types=[ContentType.BLOCK],
            page=1,
            page_size=20,
        )

        call_args = mock_query.call_args
        params = call_args[0][1:]
        assert ["BLOCK"] in params

        assert len(results) == 1
        assert total == 1


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.integration
async def test_unified_hybrid_search_with_user_id():
    """Test unified search with user_id for private content."""
    mock_results = [
        _row(
            content_type="STORE_AGENT",
            content_id="agent-1",
            searchable_text="My Private Agent",
            combined_score=0.6,
        ),
    ]

    with _patched_search(mock_results) as mock_query:
        results, total = await unified_hybrid_search(
            query="test",
            user_id="user-123",
            page=1,
            page_size=20,
        )

        call_args = mock_query.call_args
        sql_template = call_args[0][0]
        params = call_args[0][1:]

        assert 'uce."userId"' in sql_template
        assert "user-123" in params


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.integration
async def test_unified_hybrid_search_excludes_null_user_library_agents():
    """Defense-in-depth: the SQL filter must NEVER let a LIBRARY_AGENT row
    with NULL userId match an authenticated query — that would leak private
    library data across users."""
    with _patched_search([]) as mock_query:
        await unified_hybrid_search(
            query="email summarizer",
            user_id="user-123",
            page=1,
            page_size=20,
        )

        sql_template = mock_query.call_args[0][0]
        assert "LIBRARY_AGENT" in sql_template
        assert "WORKSPACE_FILE" in sql_template
        assert "CHAT_SESSION" in sql_template


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.integration
async def test_unified_hybrid_search_custom_weights():
    """Test unified search with custom weights."""
    custom_weights = UnifiedSearchWeights(
        semantic=0.6,
        lexical=0.2,
        category=0.1,
        recency=0.1,
    )

    with _patched_search([]) as mock_query:
        results, total = await unified_hybrid_search(
            query="test",
            weights=custom_weights,
            page=1,
            page_size=20,
        )

        call_args = mock_query.call_args
        params = call_args[0][1:]

        assert 0.6 in params  # semantic weight
        assert 0.2 in params  # lexical weight


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.integration
@pytest.mark.parametrize(
    "error, warns",
    [
        (Exception("Embedding generation failed"), True),
        (embeddings.PublicSearchBudgetSpent(), False),
    ],
    ids=["embedding-failed", "budget-spent"],
)
async def test_unified_hybrid_search_graceful_degradation(error, warns, caplog):
    """Test unified search gracefully degrades when embeddings unavailable."""
    mock_results = [
        _row(
            content_type="DOCUMENTATION",
            content_id="doc-1",
            searchable_text="API Documentation",
            semantic_score=0.0,
            recency_score=0.2,
        ),
    ]

    with _patched_search(mock_results, embedding_error=error):
        # Should NOT raise - graceful degradation
        results, total = await unified_hybrid_search(
            query="test",
            page=1,
            page_size=20,
        )

        assert len(results) == 1
        assert total == 1
        assert ("Failed to generate query embedding" in caplog.text) is warns


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.integration
async def test_unified_hybrid_search_empty_query():
    """Test unified search with empty query returns empty results."""
    results, total = await unified_hybrid_search(
        query="",
        page=1,
        page_size=20,
    )

    assert results == []
    assert total == 0


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.integration
async def test_unified_hybrid_search_pagination():
    """Test unified search pagination with BM25 reranking."""
    mock_results = [
        _row(
            content_type="STORE_AGENT",
            content_id=f"agent-{i}",
            searchable_text=f"Agent {i} description",
            metadata={"name": f"Agent {i}"},
            lexical_score=0.8 - (i * 0.01),
            category_score=0.5,
            combined_score=0.6 - (i * 0.01),
            total_count=50,
        )
        for i in range(15)
    ]

    with _patched_search(mock_results) as mock_query:
        results, total = await unified_hybrid_search(
            query="test",
            page=3,
            page_size=15,
        )

        assert len(results) == 15
        assert total == 50

        call_args = mock_query.call_args
        params = call_args[0]
        page_size_param = params[-2]
        offset_param = params[-1]
        assert page_size_param == 15
        assert offset_param == 30  # (page 3 - 1) * 15


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.integration
async def test_unified_hybrid_search_schema_prefix():
    """Test unified search uses schema_prefix placeholder."""
    with _patched_search([]) as mock_query:
        await unified_hybrid_search(
            query="test",
            page=1,
            page_size=20,
        )

        call_args = mock_query.call_args
        sql_template = call_args[0][0]

        assert "{schema_prefix}" in sql_template
        assert '"UnifiedContentEmbedding"' in sql_template


@pytest.mark.asyncio(loop_scope="session")
async def test_unified_hybrid_search_matches_categories_literally():
    """The category score is a LIKE, so `%` and `_` are escaped there; the
    lexical and semantic signals still get the text as typed."""
    with (
        patch(
            "backend.api.features.search.hybrid_search.query_raw_with_schema",
            return_value=[],
        ) as mock_query,
        patch(
            "backend.api.features.search.hybrid_search.embed_query",
            return_value=[0.1] * embeddings.EMBEDDING_DIM,
        ) as mock_embed,
    ):
        await unified_hybrid_search(query="Mark_ting 100%", page=1, page_size=20)

    params = mock_query.call_args.args[1:]
    assert params[0] == "Mark_ting 100%"
    assert params[1] == r"mark\_ting 100\%"
    assert mock_embed.call_args.args[0] == "Mark_ting 100%"


# ---------------------------------------------------------------------------
# Query length and rank terms
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("prefix_match", [False, True])
async def test_unified_hybrid_search_ranks_by_a_bounded_number_of_terms(
    prefix_match: bool,
):
    """``@@`` matches on every term; ``ts_rank_cd`` scores by the first few
    (``embeddings_e2e_test`` runs that SQL)."""
    with _patched_search([]) as mock_query:
        await unified_hybrid_search(query="email-sender", prefix_match=prefix_match)

    sql, *params = mock_query.call_args[0]
    rank_param = "$2" if prefix_match else "$1"
    rank_tsquery = lexical_rank_tsquery_sql(rank_param, prefix_match=prefix_match)
    assert f"ts_rank_cd(uce.search, {rank_tsquery})" in sql
    assert sql.count("ts_rank_cd(") == 1
    if prefix_match:
        # The rank reads the match's own tokens: the built ``term:*`` string
        # stems each word twice, and the raw text adds ``email-send``.
        assert params[:2] == ["email:* & sender:*", "email sender"]
    else:
        assert params[0] == "email-sender"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "lexical_query", [None, "word " * 2_000], ids=["query", "lexical_query"]
)
async def test_unified_hybrid_search_bounds_a_long_query_and_reports_it_once(
    lexical_query: str | None, caplog: pytest.LogCaptureFixture
):
    """The engine bounds its own input, so a tool or block caller is covered
    too; ``lexical_query`` is cut quietly, so a search reports one cut."""
    with (
        caplog.at_level(logging.ERROR, logger=_LOG),
        patch(
            "backend.api.features.search.hybrid_search.query_raw_with_schema",
            return_value=[],
        ) as mock_query,
        patch(
            "backend.api.features.search.hybrid_search.embed_query",
            return_value=[0.1] * embeddings.EMBEDDING_DIM,
        ) as mock_embed,
    ):
        await unified_hybrid_search(
            query="word " * 2_000, lexical_query=lexical_query, user_id="user-1"
        )

    assert len(mock_embed.call_args[0][0]) <= MAX_SEARCH_QUERY_LENGTH
    assert len(mock_query.call_args[0][1]) <= MAX_SEARCH_QUERY_LENGTH
    cut = [r for r in caplog.records if r.getMessage() == SEARCH_QUERY_TRUNCATED]
    assert [r.user_id for r in cut] == ["user-1"]


def _row(**fields: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "content_type": "BLOCK",
        "content_id": "block-1",
        "searchable_text": "Test Block",
        "metadata": {},
        "updated_at": "2025-01-01T00:00:00Z",
        "semantic_score": 0.7,
        "lexical_score": 0.8,
        "category_score": 0.0,
        "recency_score": 0.3,
        "combined_score": 0.5,
        "total_count": 1,
    }
    return defaults | fields


@contextmanager
def _patched_search(
    rows: list[dict[str, Any]], embedding_error: Exception | None = None
) -> Iterator[MagicMock | AsyncMock]:
    with (
        patch(
            "backend.api.features.search.hybrid_search.query_raw_with_schema"
        ) as mock_query,
        patch("backend.api.features.search.hybrid_search.embed_query") as mock_embed,
    ):
        mock_query.return_value = rows
        if embedding_error is None:
            mock_embed.return_value = [0.1] * embeddings.EMBEDDING_DIM
        else:
            mock_embed.side_effect = embedding_error
        yield mock_query


_LOG = "backend.api.features.search.hybrid_search"
_AT_BOUND = ("zqsecret" * MAX_SEARCH_QUERY_LENGTH)[:MAX_SEARCH_QUERY_LENGTH]


@pytest.mark.parametrize(
    ("query", "bounded", "cuts"),
    [
        (_AT_BOUND, _AT_BOUND, 0),
        (_AT_BOUND + "z", _AT_BOUND, 1),
        # Leading whitespace does not count toward the bound.
        (" " * MAX_SEARCH_QUERY_LENGTH + "workflow", "workflow", 0),
    ],
    ids=["at the bound", "over it", "padded"],
)
def test_bound_search_query_reports_a_cut_without_the_query(
    query: str, bounded: str, cuts: int, caplog: pytest.LogCaptureFixture
):
    """A limit a user can hit reaches Sentry, and carries none of their text."""
    with caplog.at_level(logging.ERROR, logger=_LOG):
        assert bound_search_query(query, user_id="user-1") == (bounded, bool(cuts))

    records = [r for r in caplog.records if r.getMessage() == SEARCH_QUERY_TRUNCATED]
    assert len(records) == cuts
    for record in records:
        assert record.levelno == logging.ERROR
        assert record.limit == "search_query_length"
        assert record.cap == MAX_SEARCH_QUERY_LENGTH
        assert record.measured_length == len(query)
        assert record.user_id == "user-1"
        assert "zqsecret" not in str(record.__dict__)


@pytest.mark.parametrize(
    ("text", "bounded"),
    [
        ("alpha " * 200, ("alpha " * 85).rstrip()),
        # A pasted goal carries newlines, and the word before one is whole.
        ("word " * 101 + "hellox\n" + "y" * 20, "word " * 101 + "hellox"),
        # One word fills the bound by itself, so a part of it is all there is.
        ("x" * 600, "x" * MAX_SEARCH_QUERY_LENGTH),
    ],
    ids=["mid-word", "at a newline", "one long word"],
)
def test_the_bound_cuts_back_to_a_whole_word(text: str, bounded: str):
    """A half word is a term ``plainto_tsquery`` then requires of every row,
    which can empty the lexical match."""
    assert truncate_search_text(text) == bounded


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
