"""A search answers with what a direct read of each result would."""

import logging
from unittest.mock import AsyncMock

import fastapi
import pytest
import pytest_mock
from fastapi import Response
from prisma.enums import APIKeyPermission

from backend.api.features.search.hybrid_search import (
    MAX_SEARCH_QUERY_LENGTH,
    SEARCH_QUERY_TRUNCATED,
)
from backend.blocks.basic import StoreValueBlock
from backend.blocks.collections import AddToCollectionBlock

from .models import SearchContentType
from .pagination import PageRequest
from .search import search
from .tenancy import TenantContext

_AUTH = TenantContext(
    user_id="user-1",
    scopes=list(APIKeyPermission),
    type="api_key",
    organization_id="org-a",
)


def _row(content_type: str, content_id: str) -> dict:
    return {
        "content_type": content_type,
        "content_id": content_id,
        "searchable_text": "text",
        "metadata": None,
        "updated_at": None,
        "combined_score": 1.0,
    }


async def test_library_agents_outside_the_organization_are_left_out(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The index records the user, not the organization, of a library agent."""
    mocker.patch("backend.api.external.v2.search.enforce", new_callable=AsyncMock)
    mocker.patch(
        "backend.api.external.v2.search.unified_hybrid_search",
        new_callable=AsyncMock,
        return_value=(
            [
                _row("LIBRARY_AGENT", "mine-in-a"),
                _row("LIBRARY_AGENT", "mine-in-b"),
                _row("LIBRARY_AGENT", "untagged"),
                _row("LIBRARY_AGENT", "deleted"),
                _row("BLOCK", "block-1"),
            ],
            5,
        ),
    )
    mocker.patch(
        "backend.api.external.v2.search.library_db.get_library_agent_organizations",
        new_callable=AsyncMock,
        return_value={"mine-in-a": "org-a", "mine-in-b": "org-b", "untagged": None},
    )

    found = await search(
        response=Response(),
        query="report",
        content_types=[SearchContentType.LIBRARY_AGENT, SearchContentType.BLOCK],
        category=None,
        page=PageRequest(limit=25),
        auth=_AUTH,
    )

    assert [r.content_id for r in found.items] == ["mine-in-a", "untagged", "block-1"]


async def test_blocks_behind_a_feature_flag_are_left_out_even_where_it_is_on(
    mocker: pytest_mock.MockFixture,
) -> None:
    flagged, plain = AddToCollectionBlock().id, StoreValueBlock().id
    mocker.patch("backend.api.external.v2.search.enforce", new_callable=AsyncMock)
    mocker.patch(
        "backend.api.external.v2.search.unified_hybrid_search",
        new_callable=AsyncMock,
        return_value=([_row("BLOCK", flagged), _row("BLOCK", plain)], 2),
    )
    mocker.patch(
        "backend.util.feature_flag.is_feature_enabled",
        AsyncMock(return_value=True),
    )

    found = await search(
        response=Response(),
        query="collection",
        content_types=[SearchContentType.BLOCK],
        category=None,
        page=PageRequest(limit=25),
        auth=_AUTH,
    )

    assert [r.content_id for r in found.items] == [plain]


@pytest.fixture
def engine(mocker: pytest_mock.MockFixture) -> AsyncMock:
    mocker.patch("backend.api.external.v2.search.enforce", new_callable=AsyncMock)
    mocker.patch(
        "backend.api.external.v2.search.library_db.get_library_agent_organizations",
        new_callable=AsyncMock,
        return_value={},
    )
    return mocker.patch(
        "backend.api.external.v2.search.unified_hybrid_search",
        new_callable=AsyncMock,
        return_value=([_row("BLOCK", "block-1")], 1),
    )


@pytest.mark.parametrize(
    ("query", "notices"),
    [
        (
            "zqsecret " * 200,
            [
                f"Only the first {MAX_SEARCH_QUERY_LENGTH} characters of the query "
                "were searched."
            ],
        ),
        ("report", None),
    ],
    ids=["over the bound", "within it"],
)
async def test_a_query_cut_to_the_bound_is_said_on_the_page(
    engine: AsyncMock,
    query: str,
    notices: list[str] | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """This route takes any length, so a cut it makes has to come back in the
    answer; the two web search routes refuse the request instead."""
    with caplog.at_level(
        logging.ERROR, logger="backend.api.features.search.hybrid_search"
    ):
        found = await search(
            response=Response(),
            query=query,
            content_types=[SearchContentType.BLOCK],
            category=None,
            page=PageRequest(limit=25),
            auth=_AUTH,
        )

    assert found.notices == notices
    assert engine.await_args.kwargs["query"] == query[:MAX_SEARCH_QUERY_LENGTH]
    cut = [r for r in caplog.records if r.getMessage() == SEARCH_QUERY_TRUNCATED]
    assert [r.user_id for r in cut] == (["user-1"] if notices else [])


async def test_a_refused_request_reports_no_cut(
    engine: AsyncMock, caplog: pytest.LogCaptureFixture
) -> None:
    """The bound sits below the permission checks, so a request this route
    refuses never reports a cut, and never reaches the engine."""
    without_library = TenantContext(
        user_id="user-1", scopes=[], type="api_key", organization_id="org-a"
    )

    with caplog.at_level(
        logging.ERROR, logger="backend.api.features.search.hybrid_search"
    ), pytest.raises(fastapi.HTTPException) as refused:
        await search(
            response=Response(),
            query="zqsecret " * 200,
            content_types=[SearchContentType.LIBRARY_AGENT],
            category=None,
            page=PageRequest(limit=25),
            auth=without_library,
        )

    assert refused.value.status_code == 403
    engine.assert_not_awaited()
    assert [r for r in caplog.records if r.getMessage() == SEARCH_QUERY_TRUNCATED] == []
