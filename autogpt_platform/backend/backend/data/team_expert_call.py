"""That a team's expert is at work, carried with a call to the database manager.

`credential_scope.acting_as` says so in the process the expert works in, and a context
variable doesn't cross to another one. Each call the database manager's clients make
inside carries it in a header, as `backend.data.acting_for` carries whom a write is for:
a server that doesn't know the header ignores it, so either side of a rollout can go
first."""

from contextvars import ContextVar

from starlette.types import ASGIApp, Receive, Scope, Send

from backend.integrations.credential_scope import acting_team_expert

TEAM_EXPERT_HEADER = "X-Team-Expert"
_HEADER_KEY = TEAM_EXPERT_HEADER.lower().encode("latin-1")
_call_is_an_experts: ContextVar[bool] = ContextVar("call_is_an_experts", default=False)


def team_expert_headers() -> dict[str, str]:
    """The header a database manager call made here carries, if any."""
    return {} if acting_team_expert() is None else {TEAM_EXPERT_HEADER: "1"}


def a_teams_expert_asks() -> bool:
    """Whether a team's expert is at work here, or in the process whose call is being
    answered."""
    return acting_team_expert() is not None or _call_is_an_experts.get()


class TeamExpertCallMiddleware:
    """Keeps what a call's header says while the service answers it."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        token = _call_is_an_experts.set(
            any(name == _HEADER_KEY for name, _ in scope["headers"])
        )
        try:
            await self.app(scope, receive, send)
        finally:
            _call_is_an_experts.reset(token)
