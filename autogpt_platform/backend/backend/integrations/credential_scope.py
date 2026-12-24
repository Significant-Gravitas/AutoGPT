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
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from pathlib import Path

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


def credential_organization_id() -> str | None:
    organization_id = _organization_id.get()
    if organization_id is _Unset.UNSET:
        _log_unnamed_organization()
        return None
    return organization_id


def _log_unnamed_organization() -> None:
    integrations = Path(__file__).parent
    package = integrations.parent
    ours = [
        frame
        for frame in reversed(traceback.extract_stack(limit=40)[:-2])
        if package in Path(frame.filename).parents
    ]
    # What only passes the read on: the store, and the SDK's wrapper of it.
    on_the_way = {integrations, package / "sdk"}
    callers = [
        frame
        for frame in ours
        if not on_the_way.intersection(Path(frame.filename).parents)
    ]
    frame = (callers or ours[-1:] or [None])[0]
    place = f"{Path(frame.filename).name}:{frame.lineno}" if frame else "unknown"
    if place in _logged_places:
        return
    _logged_places.add(place)
    logger.error(
        f"Connections read with no organization named, at {place}: reading the "
        "personal one's"
    )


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
