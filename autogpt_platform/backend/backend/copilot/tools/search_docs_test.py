"""Tests for SearchDocsTool URL construction.

The doc URL shape (extension STRIPPED) is load-bearing: agpt.co serves
rendered pages at the extension-less path, while the .md variant returns a
soft-404 (HTTP 200 + "Page Not Found" body). A regression re-introducing
the extension must not ship silently.
"""

import logging
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.api.features.search.hybrid_search import (
    MAX_SEARCH_QUERY_LENGTH,
    SEARCH_QUERY_CUT_NOTICE,
    SEARCH_QUERY_TRUNCATED,
)
from backend.copilot.tools.search_docs import SearchDocsTool
from backend.util.docs import DOCS_BASE_URL, make_doc_url


def test_doc_url_strips_md_extension():
    url = make_doc_url("platform/block-sdk-guide.md")
    assert url == f"{DOCS_BASE_URL}/platform/block-sdk-guide"


@pytest.mark.asyncio
async def test_search_result_doc_url_shape(mocker):
    """Behavioral check through the tool: a search hit's doc_url must be the
    extension-less rendered-page URL."""
    row = {
        "metadata": {
            "path": "platform/block-sdk-guide.md",
            "doc_title": "Block SDK Guide",
            "section_title": "Intro",
        },
        "searchable_text": "how to build blocks",
        "combined_score": 0.9,
    }
    db = MagicMock()
    db.unified_hybrid_search = AsyncMock(return_value=([row], 1))
    mocker.patch(
        "backend.copilot.tools.search_docs.search",
        return_value=db,
    )
    tool = SearchDocsTool()
    session = MagicMock()
    session.session_id = "sess-1"
    result = await tool._execute(user_id="user-1", session=session, query="blocks")

    assert result.results, getattr(result, "message", result)
    assert result.results[0].doc_url == f"{DOCS_BASE_URL}/platform/block-sdk-guide"


@pytest.mark.parametrize("external_caller", [True, False])
@pytest.mark.asyncio
async def test_a_failed_search_tells_an_external_caller_no_internals(
    mocker, external_caller
):
    db = MagicMock()
    db.unified_hybrid_search = AsyncMock(
        side_effect=RuntimeError("embeddings at http://10.0.0.7:8080 refused")
    )
    mocker.patch("backend.copilot.tools.search_docs.search", return_value=db)
    session = MagicMock(session_id="sess-1", external_caller=external_caller)

    result = await SearchDocsTool()._execute(
        user_id="user-1", session=session, query="blocks"
    )

    assert ("10.0.0.7" in result.message) is not external_caller


@pytest.mark.asyncio
async def test_a_query_longer_than_the_bound_is_cut_and_said_in_the_answer(
    mocker, caplog: pytest.LogCaptureFixture
):
    """The tool declares no length, so the model is told what was searched
    rather than reporting a result as covering words that never reached the
    index."""
    db = MagicMock()
    db.unified_hybrid_search = AsyncMock(return_value=([], 0))
    mocker.patch("backend.copilot.tools.search_docs.search", return_value=db)
    session = MagicMock()
    session.session_id = "sess-1"

    with caplog.at_level(
        logging.ERROR, logger="backend.api.features.search.hybrid_search"
    ):
        result = await SearchDocsTool()._execute(
            user_id="user-1", session=session, query="zqsecret " * 200
        )

    assert (
        f"Only the first {MAX_SEARCH_QUERY_LENGTH} characters of the query"
        " were searched." in result.message
    )
    assert len(db.unified_hybrid_search.await_args.kwargs["query"]) == (
        MAX_SEARCH_QUERY_LENGTH
    )
    cut = [r for r in caplog.records if r.getMessage() == SEARCH_QUERY_TRUNCATED]
    assert [r.user_id for r in cut] == ["user-1"]


@pytest.mark.asyncio
async def test_a_cut_query_is_said_in_an_answer_that_found_something(
    mocker, caplog: pytest.LogCaptureFixture
):
    """The notice belongs on a successful answer as much as on an empty one:
    results can look like they cover words that never reached the index."""
    db = MagicMock()
    db.unified_hybrid_search = AsyncMock(
        return_value=(
            [
                {
                    "metadata": {"path": "platform/getting-started"},
                    "searchable_text": "how to begin",
                    "combined_score": 0.9,
                }
            ],
            1,
        )
    )
    mocker.patch("backend.copilot.tools.search_docs.search", return_value=db)
    session = MagicMock()
    session.session_id = "sess-1"

    with caplog.at_level(
        logging.ERROR, logger="backend.api.features.search.hybrid_search"
    ):
        result = await SearchDocsTool()._execute(
            user_id="user-1", session=session, query="zqsecret " * 200
        )

    assert result.count == 1
    assert SEARCH_QUERY_CUT_NOTICE in result.message
