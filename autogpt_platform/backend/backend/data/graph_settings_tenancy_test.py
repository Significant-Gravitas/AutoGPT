from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data import graph


@pytest.mark.parametrize(
    ("organization_id", "team_id"),
    [("org-1", None), ("org-1", "team-a")],
)
@pytest.mark.asyncio
async def test_graph_settings_use_exact_execution_scope(
    mocker, organization_id: str, team_id: str | None
) -> None:
    entry = MagicMock(
        userId="user-1",
        agentGraphVersion=3,
        isArchived=False,
        settings={
            "human_in_the_loop_safe_mode": False,
            # A setting stored before it was retired is ignored.
            "sensitive_action_safe_mode": True,
        },
    )
    client = MagicMock(find_many=AsyncMock(return_value=[entry]))
    mocker.patch.object(graph.LibraryAgent, "prisma", return_value=client)

    settings = await graph.get_graph_settings(
        user_id="user-1",
        graph_id="graph-1",
        graph_version=3,
        organization_id=organization_id,
        team_id=team_id,
    )

    client.find_many.assert_awaited_once_with(
        where={
            "OR": [{"userId": "user-1"}, {"userId": None}],
            "agentGraphId": "graph-1",
            "organizationId": organization_id,
            "teamId": team_id,
            "isDeleted": False,
        },
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    assert settings.human_in_the_loop_safe_mode is False
