"""Who a call to the database manager writes for, carried with the call.

Work outside a request wraps a write it makes for someone in
`acting_for(user_id, organization_id, team_id, access)`. Each call the
database manager's clients send inside carries that scope in one header
(`acting_for_headers`), and the database manager checks a write on its list
against it in the call that writes (`backend.data.scoped_writes`). A header,
not a body field: a server without the check ignores it, so either side of a
rollout can go first.

A write sent without a scope is a close-out: a run's final status, its stats,
a refund. Those land whatever the caller's access is by then. Work that sets
its scope around everything it does, as an Otto turn does around its stream
and its tools, sends its close-outs inside `closing_out`.

Some work sets its scope in a context it runs in from then on, rather than
around a block (`set_acting_for`): an Otto turn's stream, whose steps each run in
the one context it was given.

Only calls that cross the database manager's RPC surface are checked. A
process with Prisma connected calls the same functions in process
(`backend.data.db_accessors` picks the local module there), which no wrapper
sees, so a scope set there checks nothing: a write made that way needs a
barrier of its own, as a request's handlers have.

The database manager reads the header with `ActingForMiddleware` and
`call_scope`, which never look at the caller's own `acting_for`: across
processes there is none, and a test that serves the app in process mustn't
see one either.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import Context, ContextVar

from pydantic import BaseModel, ConfigDict, ValidationError
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.data.tenancy import ResourceAccess

ACTING_FOR_HEADER = "X-Acting-For"
_HEADER_KEY = ACTING_FOR_HEADER.lower().encode("latin-1")

# How much each access asks of a member, to rank them: create and execute ask
# the same (the roles that have one have the other), delete the most. A test
# pins it to the role tables (`autogpt_libs.auth.permissions`).
ACCESS_STRICTNESS: dict[ResourceAccess, int] = {
    "view": 0,
    "execute": 1,
    "create": 1,
    "delete": 2,
}


class ActingFor(BaseModel):
    """The scope a write is made for: whose access, where, and what kind."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    user_id: str
    organization_id: str | None
    team_id: str | None
    access: ResourceAccess


_acting_for: ContextVar[ActingFor | None] = ContextVar("acting_for", default=None)
_call_scope_header: ContextVar[str | None] = ContextVar(
    "call_scope_header", default=None
)


@contextmanager
def acting_for(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
) -> Iterator[None]:
    """Send *user_id*'s scope with every database manager call made inside, so
    a write on the database manager's list is checked against it in the call
    that makes it, and refused (`LiveResourceAccessRevoked`) once that access
    is gone."""
    token = _acting_for.set(
        ActingFor(
            user_id=user_id,
            organization_id=organization_id,
            team_id=team_id,
            access=access,
        )
    )
    try:
        yield
    finally:
        _acting_for.reset(token)


def access_to_act_for(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    *accesses: ResourceAccess,
) -> ResourceAccess:
    """The access to send with *user_id*'s scope in the organization and
    team (`acting_for`): the strictest of *accesses* (`ACCESS_STRICTNESS`),
    and of the access already acted for when that is this same user,
    organization and team, so work nested in other work never loosens what
    its caller acts for. A scope for anyone or anywhere else is replaced,
    not kept. Of two that ask the same, the first."""
    outer = _acting_for.get()
    if outer is not None and (
        outer.user_id,
        outer.organization_id,
        outer.team_id,
    ) == (user_id, organization_id, team_id):
        accesses = (*accesses, outer.access)
    return max(accesses, key=ACCESS_STRICTNESS.__getitem__)


def set_acting_for(
    context: Context,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
) -> None:
    """`acting_for` for *context*, a context made for work that runs in it
    from now on, as a stream's steps do (`Context.run`). It keeps no token to
    undo, so it sets the scope only there: never in the context its caller
    runs in, which `Context.run` refuses to enter a second time."""
    scope = ActingFor(
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
        access=access,
    )
    context.run(_acting_for.set, scope)


@contextmanager
def closing_out() -> Iterator[None]:
    """Send the database manager calls made inside without a scope, inside
    `acting_for` too: close-out writes for work already done, which land
    whatever the caller's access is by then, such as a turn's debit for what
    its model used, or a block run's settlement or refund. A scope set
    around work that makes both kinds of write, as Otto's turns set theirs,
    would otherwise reach these too, and a refusal would leave the usage
    unbilled."""
    token = _acting_for.set(None)
    try:
        yield
    finally:
        _acting_for.reset(token)


def acting_for_headers() -> dict[str, str]:
    """The header a database manager call made here carries: the scope it is
    made for, if any."""
    scope = _acting_for.get()
    return {} if scope is None else {ACTING_FOR_HEADER: scope.model_dump_json()}


def forget_acting_for() -> None:
    """For work that outlives what started it: it starts without the scope
    (`backend.data.db_accessors.context_without_live_leases`). Run it only in
    a copied `Context` (`Context.run`): it keeps no token to undo, so in the
    caller's own context it would drop the scope for the rest of the caller's
    `acting_for` block."""
    _acting_for.set(None)


class ActingForMiddleware:
    """Keeps the scope a call names, its ``X-Acting-For`` header as sent,
    while the service answers the call (`call_scope`)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        sent = next(
            (value for name, value in scope["headers"] if name == _HEADER_KEY), None
        )
        token = _call_scope_header.set(None if sent is None else sent.decode("latin-1"))
        try:
            await self.app(scope, receive, send)
        finally:
            _call_scope_header.reset(token)


def call_scope() -> ActingFor | None:
    """The scope the call being answered names, or None when it names none.

    Raises:
        ValueError: the header is there but isn't a scope.
    """
    sent = _call_scope_header.get()
    if sent is None:
        return None
    try:
        return ActingFor.model_validate_json(sent)
    except ValidationError as error:
        raise ValueError(f"Malformed {ACTING_FOR_HEADER} header") from error
