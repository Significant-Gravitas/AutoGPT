from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, cast

import pytest
from autogpt_libs.auth import OrgAction, RequestContext, TeamAction
from fastapi import FastAPI, HTTPException
from fastapi.params import Depends as DependsParameter
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient

from backend.api import live_auth
from backend.data import request_scopes


def _context() -> RequestContext:
    return RequestContext(
        user_id="user",
        org_id="org",
        team_id="team",
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=True,
        is_team_admin=True,
        is_team_billing_manager=True,
        seat_status="ACTIVE",
    )


def _dependency(marker: DependsParameter):
    assert marker.scope == "function"
    assert marker.dependency is not None
    return marker.dependency


def test_live_dependency_finalizes_before_stream_body_is_consumed() -> None:
    events: list[str] = []

    async def dependency() -> AsyncIterator[None]:
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    app = FastAPI()

    @app.get("/")
    async def stream(
        _guard: Annotated[None, live_auth.live_dependency(dependency)],
    ) -> StreamingResponse:
        events.append("endpoint")

        async def body() -> AsyncIterator[bytes]:
            events.append("body")
            yield b"ok"

        return StreamingResponse(body())

    with TestClient(app) as client:
        assert client.get("/").content == b"ok"

    assert events == ["enter", "endpoint", "exit", "body"]


def _viewer() -> RequestContext:
    """Someone who only views the team (`team_access`), not in it."""
    return RequestContext(
        user_id="user",
        org_id="org",
        team_id="team",
        is_org_owner=False,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
        org_is_personal=False,
        team_view_only=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "org_action, team_action, hold_until_return, holds, keeps_checks",
    [
        (OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS, None, True, False),
        (OrgAction.EXECUTE_RESOURCES, TeamAction.EXECUTE_AGENTS, None, True, False),
        (OrgAction.CREATE_RESOURCES, TeamAction.DELETE_AGENTS, None, True, False),
        (OrgAction.SHARE_RESOURCES, TeamAction.VIEW_EXECUTIONS, None, True, False),
        (OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS, None, False, True),
        (OrgAction.VIEW_RESOURCES, TeamAction.VIEW_EXECUTIONS, None, False, True),
        (OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS, True, True, False),
        (OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS, False, False, False),
    ],
    ids=[
        "a write holds",
        "a run holds",
        "a delete holds",
        "a share holds",
        "a view lets go",
        "a view of runs lets go",
        "a view that writes holds",
        "a write that checks again lets go",
    ],
)
@pytest.mark.parametrize(
    "caller", [_context, _viewer], ids=["a member", "someone who only views"]
)
async def test_the_live_resource_dependency_holds_its_barrier_unless_it_only_views(
    monkeypatch: pytest.MonkeyPatch,
    org_action: OrgAction,
    team_action: TeamAction,
    hold_until_return: bool | None,
    holds: bool,
    keeps_checks: bool,
    caller: Callable[[], RequestContext],
) -> None:
    """Held while the handler runs, or let go once checked: decided by the
    route's two actions (`tenancy.only_views`), or what it passes, never by
    who is asking. Only a route that only views and lets go keeps what its
    barriers check, for its handler's view barriers to answer from; one that
    writes and lets go checks again under a barrier of its own."""
    active = False
    bounded = None

    @asynccontextmanager
    async def barrier(*_args, bounded_wait: bool = False):
        nonlocal active, bounded
        active, bounded = True, bounded_wait
        try:
            yield True
        finally:
            active = False

    monkeypatch.setattr(live_auth, "live_resource_permission_barrier", barrier)
    dependency = _dependency(
        cast(
            DependsParameter,
            live_auth.requires_live_resource_permission(
                org_action, team_action, hold_until_return=hold_until_return
            ),
        )
    )
    ctx = caller()
    with request_scopes.request_scope_record():
        iterator = dependency(user_id="user", ctx=ctx)

        assert await anext(iterator) == ctx
        assert active is holds
        # It admits the request, so a wait for a slot there is bounded.
        assert bounded is True
        scope = (ctx.user_id, ctx.org_id or "", ctx.team_id)
        request_scopes.record_checked_read(scope, ctx)
        kept = request_scopes.checked_context(*scope) is not None
        await iterator.aclose()
    assert active is False
    assert kept is keeps_checks


@pytest.mark.asyncio
async def test_live_resource_dependency_rejects_revoked_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @asynccontextmanager
    async def barrier(*_args, bounded_wait: bool = False):
        yield False

    monkeypatch.setattr(live_auth, "live_resource_permission_barrier", barrier)
    dependency = _dependency(
        cast(
            DependsParameter,
            live_auth.requires_live_resource_permission(
                OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS
            ),
        )
    )

    with pytest.raises(HTTPException, match="Resource scope is inactive"):
        await anext(dependency(user_id="user", ctx=_context()))


@pytest.mark.asyncio
async def test_live_org_dependency_holds_requested_permission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = None

    @asynccontextmanager
    async def barrier(
        user_id: str, org_id: str, action: OrgAction, bounded_wait: bool = False
    ):
        nonlocal seen
        seen = (user_id, org_id, action, bounded_wait)
        yield True

    monkeypatch.setattr(live_auth, "live_org_permission_barrier", barrier)
    dependency = _dependency(
        cast(
            DependsParameter,
            live_auth.requires_live_org_permission(OrgAction.MANAGE_BILLING),
        )
    )
    iterator = dependency(ctx=_context())

    assert await anext(iterator) == _context()
    assert seen == ("user", "org", OrgAction.MANAGE_BILLING, True)
    await iterator.aclose()


@pytest.mark.asyncio
async def test_live_actor_org_dependency_uses_membership_only_barrier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = None

    @asynccontextmanager
    async def barrier(
        user_id: str, org_id: str, action: OrgAction, bounded_wait: bool = False
    ):
        nonlocal seen
        seen = (user_id, org_id, action, bounded_wait)
        yield True

    monkeypatch.setattr(live_auth, "live_actor_org_permission_barrier", barrier)
    dependency = _dependency(
        cast(
            DependsParameter,
            live_auth.requires_live_actor_org_permission(OrgAction.MANAGE_MEMBERS),
        )
    )
    iterator = dependency(ctx=_context())

    assert await anext(iterator) == _context()
    assert seen == ("user", "org", OrgAction.MANAGE_MEMBERS, True)
    await iterator.aclose()
