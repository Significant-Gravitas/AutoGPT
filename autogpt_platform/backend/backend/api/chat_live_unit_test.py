from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth import RequestContext
from fastapi import HTTPException

from backend.api.features.chat import routes


def _context(team_id: str | None = "team") -> RequestContext:
    return RequestContext(
        user_id="user",
        org_id="org",
        team_id=team_id,
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("denied", [None, ("org", "team-b")])
async def test_list_sessions_checks_every_workspace_it_lists_from(
    monkeypatch: pytest.MonkeyPatch, denied: tuple[str, str] | None
) -> None:
    """A list holds no lease: it checks, once, that the reader may still view
    the org and each team it lists chats from, and lists nothing if one is
    gone."""
    now = datetime.now(UTC)
    session = SimpleNamespace(
        session_id="session",
        started_at=now,
        updated_at=now,
        title="title",
        chat_status="idle",
        metadata=SimpleNamespace(source_platform="web"),
        is_pinned=False,
        is_multiplayer=False,
        expert_id=None,
        organization_id="org",
        team_id="team-a",
    )
    checked: list[tuple[str, str | None]] = []

    async def has_access(_user_id, organization_id, team_id, access) -> bool:
        assert access == "view"
        checked.append((organization_id, team_id))
        return (organization_id, team_id) != denied

    class Pipeline:
        def hget(self, *_args) -> None:
            return None

        async def execute(self) -> list[str]:
            return ["running"]

    redis = SimpleNamespace(pipeline=lambda **_kwargs: Pipeline())
    get_sessions = AsyncMock(return_value=([session], 1))
    monkeypatch.setattr(routes, "has_live_resource_access", has_access)
    monkeypatch.setattr(
        routes, "get_user_team_ids", AsyncMock(return_value=["team-b", "team-a"])
    )
    monkeypatch.setattr(routes, "get_user_sessions", get_sessions)
    monkeypatch.setattr(routes, "get_redis_async", AsyncMock(return_value=redis))

    listing = routes.list_sessions(
        user_id="user",
        ctx=_context(team_id=None),
        limit=50,
        offset=0,
        expert_id=None,
        pinned_first=True,
    )

    if denied is not None:
        with pytest.raises(HTTPException) as refused:
            await listing
        assert refused.value.status_code == 404
        get_sessions.assert_not_awaited()
    else:
        response = await listing
        assert response.total == 1
        assert response.sessions[0].is_processing is True
    assert sorted(checked, key=str) == sorted(
        [("org", None), ("org", "team-a"), ("org", "team-b")], key=str
    )
