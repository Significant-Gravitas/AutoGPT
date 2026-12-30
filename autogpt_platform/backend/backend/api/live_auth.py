from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import TypeVar, cast

import autogpt_libs.auth as autogpt_auth_lib
from fastapi import Depends, HTTPException, Security
from fastapi.params import Depends as DependsParameter

from backend.api.org_rollout import require_personal_scope_without_collaboration
from backend.data.request_scopes import answer_views_from_checks
from backend.data.spend_view import SpendView, live_spend_view
from backend.data.tenancy import (
    ORG_ROLE_REFUSAL,
    get_user_team_ids,
    live_actor_org_permission_barrier,
    live_org_context_barrier,
    live_org_permission_barrier,
    live_resource_permission_barrier,
    only_views,
)
from backend.integrations.credential_scope import credential_scope

_T = TypeVar("_T")

# A caller who isn't (or no longer is) an active member of the organization
# the request names.
INACTIVE_ORGANIZATION_ACCESS = "Organization access is inactive"


def live_dependency(
    dependency: Callable[..., AsyncIterator[_T]],
) -> DependsParameter:
    return Depends(dependency, scope="function")


def requires_live_resource_permission(
    org_action: autogpt_auth_lib.OrgAction,
    team_action: autogpt_auth_lib.TeamAction,
    *,
    hold_until_return: bool | None = None,
) -> autogpt_auth_lib.RequestContext:
    """The request's scope, checked for *org_action* and *team_action* under
    the scope's locks (`live_resource_permission_barrier`).

    *hold_until_return*: keep those locks until the handler returns, so a
    membership change waits for it, and what it writes lands before the
    change or not at all. By default every route holds them, except one whose
    two actions only view (`only_views`): it lets go once checked, so a slow
    handler keeps no request slot, and the view barriers in its handler
    answer from that check (`answer_views_from_checks`). It writes nothing,
    so nothing can land after a change; a view under way when one commits
    finishes. A route that writes though it only views passes ``True``. One
    that creates or runs and passes ``False`` checks again under a barrier of
    its own after it acts; its handler's barriers never answer from this
    check. `backend/util/architecture_live_views_test.py` lists every route
    that lets go, and every one that only views and holds."""
    views = only_views(org_action, team_action)
    hold = not views if hold_until_return is None else hold_until_return

    async def dependency(
        user_id: str = Security(autogpt_auth_lib.get_user_id),
        ctx: autogpt_auth_lib.RequestContext = Security(
            autogpt_auth_lib.requires_resource_permission(org_action, team_action)
        ),
    ) -> AsyncIterator[autogpt_auth_lib.RequestContext]:
        if views and not hold:
            answer_views_from_checks()
        # The check that admits the request: refused with 503 rather than
        # queued when every request slot stays taken.
        async with live_resource_permission_barrier(
            user_id,
            ctx.org_id,
            ctx.team_id,
            org_action,
            team_action,
            bounded_wait=True,
        ) as still_member:
            if not still_member:
                raise HTTPException(403, detail="Resource scope is inactive")
            if hold:
                with credential_scope(ctx.org_id):
                    yield ctx
                return
        with credential_scope(ctx.org_id):
            yield ctx

    return cast(autogpt_auth_lib.RequestContext, live_dependency(dependency))


def requires_live_org_permission(
    action: autogpt_auth_lib.OrgAction,
) -> autogpt_auth_lib.RequestContext:
    async def dependency(
        ctx: autogpt_auth_lib.RequestContext = Security(
            autogpt_auth_lib.requires_org_permission(action)
        ),
    ) -> AsyncIterator[autogpt_auth_lib.RequestContext]:
        if ctx.org_id is None:
            raise HTTPException(403, detail=INACTIVE_ORGANIZATION_ACCESS)
        async with live_org_permission_barrier(
            ctx.user_id, ctx.org_id, action, bounded_wait=True
        ) as still_member:
            if not still_member:
                raise HTTPException(403, detail=INACTIVE_ORGANIZATION_ACCESS)
            with credential_scope(ctx.org_id):
                yield ctx

    return cast(autogpt_auth_lib.RequestContext, live_dependency(dependency))


def requires_live_org_context(
    action: autogpt_auth_lib.OrgAction,
) -> autogpt_auth_lib.RequestContext:
    """`requires_live_org_permission`, giving the handler the caller's roles as
    the live check read them, not as they were before it: for a route whose
    answer differs by role. The roles stay as read until the handler returns."""

    async def dependency(
        ctx: autogpt_auth_lib.RequestContext = Security(
            autogpt_auth_lib.requires_org_permission(action)
        ),
    ) -> AsyncIterator[autogpt_auth_lib.RequestContext]:
        if ctx.org_id is None:
            raise HTTPException(403, detail=INACTIVE_ORGANIZATION_ACCESS)
        async with live_org_context_barrier(
            ctx.user_id, ctx.org_id, bounded_wait=True
        ) as live_ctx:
            if live_ctx is None:
                raise HTTPException(403, detail=INACTIVE_ORGANIZATION_ACCESS)
            with credential_scope(ctx.org_id):
                yield require_live_org_role(live_ctx, action)

    return cast(autogpt_auth_lib.RequestContext, live_dependency(dependency))


def requires_live_spend_view() -> SpendView:
    """The caller's view of the active organization's charges
    (`backend.data.spend_view`), from their membership read live, which stays
    held while the route reads them. Every member has one; a caller who isn't
    a member is refused."""

    async def spend_view_dependency(
        ctx: autogpt_auth_lib.RequestContext = Security(
            autogpt_auth_lib.requires_org_permission(
                autogpt_auth_lib.OrgAction.VIEW_ORG
            )
        ),
    ) -> AsyncIterator[SpendView]:
        async with held_spend_view(ctx.user_id, ctx.org_id) as view:
            with credential_scope(view.organization_id):
                yield view

    return cast(SpendView, live_dependency(spend_view_dependency))


@asynccontextmanager
async def held_spend_view(
    user_id: str, organization_id: str | None
) -> AsyncIterator[SpendView]:
    """*user_id*'s view of *organization_id*'s charges, from their roles read
    under its live-tenancy locks, which stay held while the caller reads
    (`backend.data.spend_view.live_spend_view`); refused with 403 when they
    aren't an active member there. The app's routes and the External API
    refuse alike through it."""
    if organization_id is None:
        raise HTTPException(403, detail=INACTIVE_ORGANIZATION_ACCESS)
    async with live_spend_view(user_id, organization_id, bounded_wait=True) as view:
        if view is None:
            raise HTTPException(403, detail=INACTIVE_ORGANIZATION_ACCESS)
        yield view


def requires_live_actor_org_permission(
    action: autogpt_auth_lib.OrgAction,
) -> autogpt_auth_lib.RequestContext:
    async def dependency(
        ctx: autogpt_auth_lib.RequestContext = Security(
            autogpt_auth_lib.requires_org_permission(action)
        ),
    ) -> AsyncIterator[autogpt_auth_lib.RequestContext]:
        if ctx.org_id is None:
            raise HTTPException(403, detail=INACTIVE_ORGANIZATION_ACCESS)
        async with live_actor_org_permission_barrier(
            ctx.user_id, ctx.org_id, action, bounded_wait=True
        ) as still_member:
            if not still_member:
                raise HTTPException(403, detail=INACTIVE_ORGANIZATION_ACCESS)
            with credential_scope(ctx.org_id):
                yield ctx

    return cast(autogpt_auth_lib.RequestContext, live_dependency(dependency))


def require_live_org_role(
    live_ctx: autogpt_auth_lib.RequestContext | None,
    action: autogpt_auth_lib.OrgAction,
) -> autogpt_auth_lib.RequestContext:
    """*live_ctx*, the caller's membership an organization route read under
    the organization's locks (`live_org_context_barrier`), once it allows
    *action*. Refused with 403: their access was revoked when the membership
    is gone, and their role doesn't allow it when it doesn't."""
    if live_ctx is None:
        raise HTTPException(403, detail="Organization access was revoked")
    if not autogpt_auth_lib.check_org_permission(live_ctx, action):
        raise HTTPException(403, detail=ORG_ROLE_REFUSAL)
    return live_ctx


async def resolve_write_team_id(
    user_id: str, organization_id: str | None, team_id: str | None
) -> str | None:
    """Validate an explicitly-requested team_id for a create/save.

    Returns ``team_id`` when the caller is an ACTIVE member of a team that
    belongs to ``organization_id`` (which is what makes it stampable), and
    ``None`` when no team was requested (org-home). Raises HTTP 400 for a
    team the caller may not write into — a team in another org, or one the
    caller is not an active member of. Org admins are not exempt: creating
    into a team requires membership (join the team first).

    Validation convention across the write paths: caller-supplied team ids
    (request body / query param) always go through here, while
    ``ctx.team_id`` arrives pre-validated by ``get_request_context`` (which
    resolves an unusable X-Team-Id header to None) and is therefore trusted
    directly. ``create_api_key`` is the one exception — see the comment
    there.
    """
    if team_id is None:
        return None
    if not organization_id:
        raise HTTPException(
            status_code=400,
            detail="No organization context available for team assignment.",
        )
    if team_id not in await get_user_team_ids(user_id, organization_id):
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid team_id: it must be a team in your organization that "
                "you are an active member of."
            ),
        )
    await require_personal_scope_without_collaboration(
        user_id, organization_id, team_id
    )
    return team_id
