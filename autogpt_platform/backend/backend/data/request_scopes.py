"""What a request has verified about its caller, kept for that request only.

The request context (`backend.api.org_rollout.get_rollout_request_context`)
reads the caller's membership once, with whether the org is personal and the
team its default (`autogpt_libs.auth.models.RequestContext`). It records that
answer here under the scope it is for, and under the org's home, which the same
org membership proves. A live-tenancy barrier on a recorded scope that needs no
locks (`backend.data.lease_policy.request_needs_locks`) answers from the record
and doesn't touch the database (`backend.data.tenancy`).

The record is one dict per request, made fresh for each request by
`backend.api.middleware.request_scopes`, so it dies with the request: nothing
is kept between requests. Outside a request there is no record, and every
barrier takes the locked path.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from autogpt_libs.auth.models import RequestContext

Scope = tuple[str, str, str | None]

_verified: ContextVar[dict[Scope, RequestContext] | None] = ContextVar(
    "verified_request_scopes", default=None
)


@contextmanager
def request_scope_record() -> Iterator[None]:
    """Keep a record for the request handled inside this block."""
    token = _verified.set({})
    try:
        yield
    finally:
        _verified.reset(token)


def forget_request_scopes() -> None:
    """For work that outlives the request it started in: it has no record
    (`backend.data.tenancy.context_without_live_tenancy_scopes`)."""
    _verified.set(None)


def record_request_context(ctx: RequestContext) -> None:
    """Record what the request context verified: its scope, and its org's
    home when it has a team. Nothing is recorded outside a request."""
    record = _verified.get()
    if record is None:
        return
    record[(ctx.user_id, ctx.org_id, ctx.team_id)] = ctx
    if ctx.team_id is not None:
        record.setdefault(
            (ctx.user_id, ctx.org_id, None),
            RequestContext(
                user_id=ctx.user_id,
                org_id=ctx.org_id,
                team_id=None,
                is_org_owner=ctx.is_org_owner,
                is_org_admin=ctx.is_org_admin,
                is_org_billing_manager=ctx.is_org_billing_manager,
                is_team_admin=False,
                is_team_billing_manager=False,
                seat_status=ctx.seat_status,
                org_is_personal=ctx.org_is_personal,
                team_is_default=False,
            ),
        )


def verified_context(
    user_id: str, organization_id: str, team_id: str | None
) -> RequestContext | None:
    """The context this request verified for the scope, or None."""
    record = _verified.get()
    if record is None:
        return None
    return record.get((user_id, organization_id, team_id))
