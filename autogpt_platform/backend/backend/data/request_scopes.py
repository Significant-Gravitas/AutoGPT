"""What a request has verified about its caller, kept for that request only.

The request context (`backend.api.org_rollout.get_rollout_request_context`)
reads the caller's membership once, with whether the org is personal and the
team its default (`autogpt_libs.auth.models.RequestContext`). It records that
answer here under the scope it is for, and under the org's home, which the same
org membership proves. A live-tenancy barrier on a recorded scope that needs no
locks (`backend.data.lease_policy.request_needs_locks`) answers from the record
and doesn't touch the database (`backend.data.tenancy`).

A request that only views keeps a second record: what its barriers read under
a scope's locks (`record_checked_read`). Its live check opens that record
(`answer_views_from_checks`) and lets go of its locks once it has checked
(`backend.api.live_auth`); from then on a barrier that only views a scope
checked there answers from that read (`checked_context`), and one that creates,
runs or deletes, and a lease, take the locks again. Every other request, one
that writes or one of the External API's, never opens it: each of its barriers
takes its scope's locks and holds them while it is open, so a write under any
of them, a view barrier's included, holds them while it writes.

Both records are made fresh for each request by
`backend.api.middleware.request_scopes`, so they die with the request: nothing
is kept between requests. Outside a request there is no record, and every
barrier takes the locked path.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from autogpt_libs.auth.models import RequestContext

Scope = tuple[str, str, str | None]


class _CheckedReads:
    """What the request's own barriers read under a scope's locks, by scope,
    kept once the request's live check opens the record for a route that
    only views (`answer_views_from_checks`), and shut until then. Unlike the
    verified record, written once when the request context is resolved,
    these are written by barriers as the request runs, so the record shuts
    for good when the request ends: a task that outlives the request and
    still holds it neither records into it nor answers from it."""

    __slots__ = ("reads", "open", "ended")

    def __init__(self) -> None:
        self.reads: dict[Scope, RequestContext] = {}
        self.open = False
        self.ended = False


_verified: ContextVar[dict[Scope, RequestContext] | None] = ContextVar(
    "verified_request_scopes", default=None
)
_checked: ContextVar[_CheckedReads | None] = ContextVar(
    "checked_request_scopes", default=None
)


@contextmanager
def request_scope_record() -> Iterator[None]:
    """Keep a record for the request handled inside this block."""
    record: dict[Scope, RequestContext] = {}
    checked = _CheckedReads()
    token = _verified.set(record)
    checked_token = _checked.set(checked)
    try:
        yield
    finally:
        # Tasks the request started hold these same records: empty them, and
        # shut the one barriers write for good, so none of them answers from
        # them or records into them once the request is over.
        record.clear()
        checked.ended = True
        checked.open = False
        checked.reads.clear()
        _checked.reset(checked_token)
        _verified.reset(token)


def in_request() -> bool:
    """Whether this runs inside a request: one with a record, made fresh for
    it, which work outliving the request no longer has."""
    return _verified.get() is not None


def forget_request_scopes() -> None:
    """For work that outlives the request it started in: it has no record
    (`backend.data.tenancy.context_without_live_tenancy_scopes`)."""
    _verified.set(None)
    _checked.set(None)


def answer_views_from_checks() -> None:
    """Open this request's record of what its barriers read under a scope's
    locks, so a barrier that only views a scope checked there answers from
    that read. For the live check of a route that only views, which lets go
    of its locks once it has checked (`backend.api.live_auth`), before it
    checks: a request that writes needs each of its barriers to hold its
    scope's locks while it is open, so it never calls this. Nothing opens
    outside a request, or after it."""
    checked = _checked.get()
    if checked is not None and not checked.ended:
        checked.open = True


def record_request_context(ctx: RequestContext) -> None:
    """Record what the request context verified: its scope, and its org's
    home when it has a team. Nothing is recorded outside a request."""
    record = _verified.get()
    if record is None:
        return
    record[(ctx.user_id, ctx.org_id, ctx.team_id)] = ctx
    if ctx.team_id is not None:
        record.setdefault((ctx.user_id, ctx.org_id, None), ctx.at_org_home())


def verified_context(
    user_id: str, organization_id: str, team_id: str | None
) -> RequestContext | None:
    """The context this request verified for the scope, or None."""
    record = _verified.get()
    if record is None:
        return None
    return record.get((user_id, organization_id, team_id))


def record_checked_read(scope: Scope, ctx: RequestContext | None) -> None:
    """Record what one of the request's own barriers read under *scope*'s
    locks: *ctx*, and its org's home when the scope has a team, since the
    team's locks include the org's and the read the org membership.

    The latest read of the caller's org membership stands. A read that found
    them no longer in the scope (*ctx* None: out of the org, or of the team)
    forgets everything recorded for that org, whichever part ended, since
    none of it is proven any more; one with other org roles forgets the
    entries read with the old ones. Nothing is recorded outside a request
    that opened the record (`answer_views_from_checks`), or after it."""
    checked = _checked.get()
    if checked is None or not checked.open:
        return
    user_id, organization_id, team_id = scope
    home = ctx.at_org_home() if ctx is not None else None
    for other in [s for s in checked.reads if s[:2] == (user_id, organization_id)]:
        if home is None or checked.reads[other].at_org_home() != home:
            del checked.reads[other]
    if ctx is None or home is None:
        return
    checked.reads[scope] = ctx
    if team_id is not None:
        checked.reads[(user_id, organization_id, None)] = home


def checked_context(
    user_id: str, organization_id: str, team_id: str | None
) -> RequestContext | None:
    """What this request last read under the scope's locks, or None: always
    None in a request that didn't open the record, and once it is over."""
    checked = _checked.get()
    if checked is None or not checked.open:
        return None
    return checked.reads.get((user_id, organization_id, team_id))
