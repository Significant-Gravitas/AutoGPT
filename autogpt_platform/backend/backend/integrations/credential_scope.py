"""Trusted request/worker scope for private connections, never navigation state.

None means the original personal organization, including old persisted jobs.
The store passes this value explicitly over DB RPC; ContextVars never cross it.

A request, a turn and a run each set it. Work outside them, such as a schedule
being saved, names the organization itself (``store.scoped``): with neither, the
personal organization is read, and that is logged as an error, because in any
other organization it answers "no such connection" to somebody who has one.

`acting_as` says that the work is a team's expert's. Until it ends, nobody's own
connections can be read or written (`backend.integrations.expert_connections`).
"""

import logging
import os
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)


class CurrentCredentialScope(Enum):
    CURRENT = "current"


class TeamExpertActor(BaseModel):
    """An expert a team owns, at work for *user_id*, who started the work."""

    model_config = ConfigDict(frozen=True)

    expert_id: str
    organization_id: str
    team_id: str
    user_id: str
    # Which of the connections it was given this work may use; None for all of them.
    # A run of one of its routines, which nobody watches, has a list of its own.
    only_connections: frozenset[str] | None = None

    def may_use(self, connection_id: str) -> bool:
        return self.only_connections is None or connection_id in self.only_connections

    def limited_to(self, connection_ids: Iterable[str] | None) -> "TeamExpertActor":
        """The same with no other connections than these, never with more than it
        has. None limits nothing."""
        if connection_ids is None:
            return self
        only = frozenset(filter(self.may_use, connection_ids))
        return self.model_copy(update={"only_connections": only})


class PersonalConnectionsClosedError(Exception):
    """Work for a team's expert went to a person's own connections. Not a
    ValueError, which callers read as "no such connection" and look further."""

    def __init__(self) -> None:
        super().__init__("A team's expert uses only the connections its team gave it")


_team_expert: ContextVar[TeamExpertActor | None] = ContextVar(
    "credential_team_expert", default=None
)


class _Unset(Enum):
    UNSET = "unset"


_organization_id: ContextVar[str | None | _Unset] = ContextVar(
    "credential_organization_id", default=_Unset.UNSET
)
# Each place is logged once per process: some would be on every call.
_logged_places: set[str] = set()
_PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
# What only passes the read on: the store, and the SDK's wrapper of it.
_ON_THE_WAY = (f"{_PACKAGE}integrations{os.sep}", f"{_PACKAGE}sdk{os.sep}")


def credential_organization_id() -> str | None:
    organization_id = _organization_id.get()
    if organization_id is _Unset.UNSET:
        _log_unnamed_organization()
        return None
    return organization_id


def _log_unnamed_organization() -> None:
    place = _reading_place()
    if place in _logged_places:
        return
    _logged_places.add(place)
    logger.error(
        f"Connections read with no organization named, at {place}: reading the "
        "personal one's"
    )


def _reading_place() -> str:
    """Our own code that asked for the read. Walks the bare frames, not a
    traceback, which reads source files: this runs on every such read."""
    last = "unknown"
    frame = sys._getframe(2)
    while frame is not None:
        path = frame.f_code.co_filename
        if path.startswith(_PACKAGE):
            last = f"{os.path.basename(path)}:{frame.f_lineno}"
            if not path.startswith(_ON_THE_WAY):
                break
        frame = frame.f_back
    return last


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


def usable_here(connection_ids: Iterable[str]) -> set[str]:
    """Those of an expert's connections that the work this is called in may use."""
    actor = acting_team_expert()
    return {id for id in connection_ids if actor is None or actor.may_use(id)}


@contextmanager
def acting_as(actor: TeamExpertActor | None) -> Iterator[None]:
    """The work inside is *actor*'s. None changes nothing, so a scope entered
    inside a team's expert's work never opens a person's connections again, and one
    for the same expert never more than the work around it may use.
    For what runs inside other work, as a tool call does in its turn."""
    if actor is None:
        yield
        return
    around = acting_team_expert()
    if around is not None and around.expert_id == actor.expert_id:
        actor = actor.limited_to(around.only_connections)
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
