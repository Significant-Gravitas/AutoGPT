"""A search answers with what a direct read of each result would."""

from unittest.mock import AsyncMock

import pytest_mock
from fastapi import Response
from prisma.enums import APIKeyPermission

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
