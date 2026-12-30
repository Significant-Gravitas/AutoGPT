"""The parts of organizations the rollout leaves out have no door, with
organizations on: for an account the flag turns them on for, and for one an
admin granted them. The app mounts none of their routes, and shared memory
stays off. Their code stays in place. Including a part means deleting its
lines here, in the change that opens its door."""

import pytest
from fastapi import APIRouter
from fastapi.routing import APIRoute

from backend.api.features.chat import participants
from backend.api.features.orgs import memory_routes
from backend.api.features.orgs.rollout import org_collaboration_enabled
from backend.api.request_path.conftest import Accounts
from backend.api.rest_api import app
from backend.copilot.graphiti.rollout import shared_memory_enabled
from backend.data import org_access

# Each left-out part's routes.
LEFT_OUT_ROUTES: dict[str, APIRouter] = {
    "shared memory": memory_routes.router,
    "shared chats, slices 1-3": participants.router,
}


@pytest.mark.parametrize("part", sorted(LEFT_OUT_ROUTES))
def test_the_app_mounts_no_route_of_a_left_out_part(part: str) -> None:
    endpoints = {
        route.endpoint
        for route in LEFT_OUT_ROUTES[part].routes
        if isinstance(route, APIRoute)
    }
    mounted = [
        route.path
        for route in app.routes
        if isinstance(route, APIRoute) and route.endpoint in endpoints
    ]

    assert endpoints, f"{part} has no routes left to keep out"
    assert mounted == []


@pytest.mark.asyncio(loop_scope="session")
async def test_shared_memory_stays_off_with_the_organization_flag_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")

    assert await org_collaboration_enabled("user-1")
    assert not await shared_memory_enabled("user-1")


@pytest.mark.real_org_access
@pytest.mark.asyncio(loop_scope="session")
async def test_shared_memory_stays_off_for_an_account_granted_organizations(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FORCE_FLAG_SHOW_ORG_SETTINGS", raising=False)
    me = await accounts.personal()
    await org_access.grant_org_access(me.user_id, me.user_id, "closed doors")

    assert await org_collaboration_enabled(me.user_id)
    assert not await shared_memory_enabled(me.user_id)
