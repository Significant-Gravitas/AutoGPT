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
    SearchReach,
)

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
_PINNED = _AUTH.model_copy(
    update={"team_id": "team-1", "team_id_restriction": "team-1"}
)

# Where each of the user's rows lives; "deleted" is gone, so it has no scope.
_AGENTS = {
    "mine-in-a": ("org-a", None),
    "mine-in-team-1": ("org-a", "team-1"),
    "mine-in-team-2": ("org-a", "team-2"),
    "mine-in-b": ("org-b", None),
    "untagged": (None, None),
}
_FILES = {
    "file-in-a": ("org-a", None),
    "file-in-team-1": ("org-a", "team-1"),
    "file-in-team-2": ("org-a", "team-2"),
    "file-in-b": ("org-b", "team-b"),
    "file-untagged": (None, None),
}


def _row(content_type: str, content_id: str) -> dict:
    return {
        "content_type": content_type,
        "content_id": content_id,
        "searchable_text": "text",
        "metadata": None,
        "updated_at": None,
        "combined_score": 1.0,
    }


async def _found(mocker: pytest_mock.MockFixture, auth: TenantContext) -> list[str]:
    """What the search answers."""
    rows = [
        *(_row("LIBRARY_AGENT", i) for i in [*_AGENTS, "deleted"]),
        *(_row("WORKSPACE_FILE", i) for i in _FILES),
        _row("BLOCK", "block-1"),
    ]
    mocker.patch("backend.api.external.v2.search.enforce", new_callable=AsyncMock)
    mocker.patch(
        "backend.api.external.v2.search.unified_hybrid_search",
        new_callable=AsyncMock,
        return_value=(rows, len(rows)),
    )
    mocker.patch(
        "backend.api.external.v2.search.library_db.get_library_agent_scopes",
        new_callable=AsyncMock,
        side_effect=lambda _user, ids: {i: _AGENTS[i] for i in ids if i in _AGENTS},
    )
    mocker.patch(
        "backend.api.external.v2.search.get_workspace_file_scopes",
        new_callable=AsyncMock,
        side_effect=lambda _user, ids: {i: _FILES[i] for i in ids if i in _FILES},
    )
    found = await search(
        response=Response(),
        query="report",
        content_types=[
            SearchContentType.LIBRARY_AGENT,
            SearchContentType.WORKSPACE_FILE,
            SearchContentType.BLOCK,
        ],
        category=None,
        page=PageRequest(limit=25),
        auth=auth,
    )
    return [r.content_id for r in found.items]


async def test_rows_outside_the_organization_are_left_out(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The index records the user, not the organization, of a library agent or
    a workspace file, so a file in another organization is left out, as a
    direct read of it would answer 404."""
    assert await _found(mocker, _AUTH) == [
        "mine-in-a",
        "mine-in-team-1",
        "mine-in-team-2",
        "untagged",
        "file-in-a",
        "file-in-team-1",
        "file-in-team-2",
        "file-untagged",
        "block-1",
    ]


async def test_a_key_pinned_to_a_team_finds_only_that_teams_rows(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Library agents and workspace files alike: not the organization's home,
    another team's or untagged ones."""
    assert await _found(mocker, _PINNED) == [
        "mine-in-team-1",
        "file-in-team-1",
        "block-1",
    ]


@pytest.fixture
def engine(mocker: pytest_mock.MockFixture) -> AsyncMock:
    mocker.patch("backend.api.external.v2.search.enforce", new_callable=AsyncMock)
    for lookup in (
        "library_db.get_library_agent_scopes",
        "get_workspace_file_scopes",
    ):
        mocker.patch(
            f"backend.api.external.v2.search.{lookup}",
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


@pytest.mark.parametrize("auth", [_AUTH, _PINNED], ids=["unpinned", "pinned"])
async def test_the_engine_keeps_to_the_keys_reach(
    engine: AsyncMock, auth: TenantContext
) -> None:
    """So it scores, counts and pages only the library agents and workspace
    files the key reaches, not a page the answer then thins out."""
    await search(
        response=Response(),
        query="report",
        content_types=[SearchContentType.WORKSPACE_FILE],
        category=None,
        page=PageRequest(limit=25),
        auth=auth,
    )

    assert engine.await_args.kwargs["reach"] == SearchReach(
        organization_id="org-a", team_id_restriction=auth.team_id_restriction
    )
