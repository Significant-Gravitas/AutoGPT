"""Whether a request's live-tenancy barrier takes the locks
(`backend.data.tenancy`, docs/engineering/live-access-checks.md)."""

from autogpt_libs.auth.models import RequestContext


def request_needs_locks(verified: RequestContext) -> bool:
    """Whether a request's live-tenancy barrier on a scope the request's own
    context verified (*verified*, `backend.data.request_scopes`) takes the
    locks (`backend.data.tenancy`).

    A personal org's owner takes none at the org's home or in its default
    team: no change can end their access there, so none waits on their
    requests. That is the scope an account may act in with organizations off,
    and the rollout check answers from the same predicate
    (`RequestContext.in_own_personal_scope`). A non-default workspace of that
    org can be archived or left, so it takes the locks, as everyone else
    does. The membership was still read and checked for this request. A scope
    the request didn't verify isn't asked about here: it always takes the
    locks.
    """
    return scope_needs_locks(verified.in_own_personal_scope())


def scope_needs_locks(in_own_personal_scope: bool) -> bool:
    """`request_needs_locks`'s rule, for a request that verified whether its
    scope is the caller's own personal one some other way: the External
    API's check of a key or token (`backend.api.external.middleware`), which
    learns it as it binds the credential to the scope it acts in
    (`backend.api.org_rollout.resolve_credential_scope`)."""
    return not in_own_personal_scope
