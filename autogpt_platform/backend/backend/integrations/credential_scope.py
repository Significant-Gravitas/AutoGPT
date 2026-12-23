"""Trusted request/worker scope for private connections, never navigation state.

None means the original personal organization, including old persisted jobs.
The store passes this value explicitly over DB RPC; ContextVars never cross it.

`acting_as` says that the work is a team's expert's. Until it ends, nobody's own
connections can be read or written (`backend.integrations.expert_connections`).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum

from pydantic import BaseModel, ConfigDict


class CurrentCredentialScope(Enum):
    CURRENT = "current"


class TeamExpertActor(BaseModel):
    """An expert a team owns, at work for *user_id*, who started the work."""

    model_config = ConfigDict(frozen=True)

    expert_id: str
    organization_id: str
    team_id: str
    user_id: str


class PersonalConnectionsClosedError(Exception):
    """Work for a team's expert went to a person's own connections. Not a
    ValueError, which callers read as "no such connection" and look further."""

    def __init__(self) -> None:
        super().__init__("A team's expert uses only the connections its team gave it")


_team_expert: ContextVar[TeamExpertActor | None] = ContextVar(
    "credential_team_expert", default=None
)
_organization_id: ContextVar[str | None] = ContextVar(
    "credential_organization_id", default=None
)


def credential_organization_id() -> str | None:
    return _organization_id.get()


@contextmanager
def credential_scope(organization_id: str | None) -> Iterator[None]:
    token = _organization_id.set(organization_id)
    try:
        yield
    finally:
        _organization_id.reset(token)


def acting_team_expert() -> TeamExpertActor | None:
    return _team_expert.get()


def acting_team_expert_id() -> str | None:
    actor = acting_team_expert()
    return actor.expert_id if actor else None


@contextmanager
def acting_as(actor: TeamExpertActor | None) -> Iterator[None]:
    """The work inside is *actor*'s. None changes nothing, so a scope entered
    inside a team's expert's work never opens a person's connections again.
    For what runs inside other work, as a tool call does in its turn."""
    if actor is None:
        yield
        return
    with acting_only_as(actor):
        yield


@contextmanager
def acting_only_as(actor: TeamExpertActor | None) -> Iterator[None]:
    """The work inside is *actor*'s, or with None a person's, whatever it was
    started from. For what is work of its own and asked who acts itself: a turn,
    a step, a lookup of the swap proxy."""
    token = _team_expert.set(actor)
    try:
        yield
    finally:
        _team_expert.reset(token)
