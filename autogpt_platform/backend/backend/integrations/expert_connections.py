"""Where a turn or a run gets its connections from.

As a person, or as an expert of theirs, it reads the person's own store
(`IntegrationCredentialsManager`). As an expert a team owns it reads only what
that expert was granted (`backend.data.team_expert_connections`), and the
person's store stays closed: while `acting_as` holds a team's expert,
`IntegrationCredentialsStore` refuses to read or write anybody's own connections
(`PersonalConnectionsClosedError`). So code that goes to the person's store
without asking here fails; it doesn't lend the expert a member's connection.

`turn_connections` is that question. Its manager takes a ``user_id`` where the
ordinary one does, so callers read, lease and refresh the same way for both.
"""

import logging
from collections.abc import Awaitable, Callable, Coroutine, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, NoReturn, TypeVar

from backend.data.db_accessors import (
    chat_db,
    experts_db,
    team_expert_connections_db,
)
from backend.data.model import Credentials, OAuth2Credentials, is_sdk_default
from backend.data.shared_credentials import SharedCredential
from backend.data.team_expert_connections import ChatTeamExpert
from backend.integrations.credential_lease import CredentialLease
from backend.integrations.credential_scope import (
    PersonalConnectionsClosedError,
    TeamExpertActor,
    acting_team_expert,
)
from backend.integrations.credentials_store import (
    IntegrationCredentialsStore,
    is_system_credential,
)
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.shared_credentials_store import SharedCredentialsStore
from backend.util.cache import cached
from backend.util.exceptions import ExpertNotFoundError
from backend.util.retry import create_retry_decorator
from backend.util.service import UNANSWERED_CALL_ERRORS, MissingRouteError

logger = logging.getLogger(__name__)
T = TypeVar("T")

# An expert's owner type never changes, so this only bounds the memory.
_OWNER_TYPE_CACHE_SECONDS = 300


def turn_connections(
    own: IntegrationCredentialsManager | None = None,
) -> IntegrationCredentialsManager:
    """The manager to read, lease and refresh this turn's or run's connections
    through: the person's (*own*, or a new one), or a team's expert's."""
    actor = acting_team_expert()
    if actor is None:
        return own or IntegrationCredentialsManager()
    return TeamExpertConnections(actor)


# What `one_look` read, by whose it is.
_looked_at: ContextVar[dict[TeamExpertActor, list[Credentials]] | None] = ContextVar(
    "_looked_at", default=None
)


@contextmanager
def one_look() -> Iterator[None]:
    """Inside, what a team's expert was given is read once, for work that asks about
    several connections one after the other. Only for work over in a moment. If it
    hands out keys, it asks `granted_now` once more at the end: some of them may
    have waited for others."""
    token = _looked_at.set({})
    try:
        yield
    finally:
        _looked_at.reset(token)


def _worth_another_try(error: BaseException) -> bool:
    return isinstance(error, UNANSWERED_CALL_ERRORS) and not isinstance(
        error, MissingRouteError
    )


async def team_expert_actor(
    user_id: str | None,
    expert_id: str | None,
    *,
    only: Iterable[str] | None = None,
) -> TeamExpertActor | None:
    """What to pass `acting_as` where work for *expert_id* starts: the team's
    expert, or None for a person's own, whose checks ask for its owner and so
    find no team's.

    One that is gone was a person's own: a team's is only ever archived, and its
    row keeps the team from being deleted. Its work goes on as a person's, and
    what asks for its connections finds no expert.

    *only* is which of its connections the work may use, where it is a run of one
    of its routines (`ChatSessionMetadata.run_connection_ids`).

    Raises:
        ExpertNotFoundError: a team owns it and *user_id*, or nobody, may not
            start work with it; or nothing can say whose it is.
    """
    if expert_id is None or not await _is_teams(user_id, expert_id):
        return None
    if user_id is None:
        raise ExpertNotFoundError(expert_id)
    actor = await team_expert_connections_db().team_expert_actor(user_id, expert_id)
    return actor.limited_to(only)


async def granted_now(actor: TeamExpertActor) -> frozenset[str]:
    """The connections the expert may use at this moment, by id."""
    ids = await team_expert_connections_db().team_expert_connection_ids(
        actor.user_id, actor.expert_id
    )
    return frozenset(filter(actor.may_use, ids))


async def own_connections() -> list[Credentials]:
    """The connections of the team's expert at work that this work may use, without
    the platform's own keys. None for a person, or for a person's own expert."""
    actor = acting_team_expert()
    if actor is None:
        return []
    found = await TeamExpertConnectionsStore(actor).get_all_creds(actor.user_id)
    return [each for each in found if not _is_the_platforms(each.id)]


async def chat_actor(
    user_id: str, session_id: str, *, box: str | None = None
) -> TeamExpertActor | None:
    """The team's expert the chat is with, at work for *user_id*, for work that
    knows only the chat: what its own computer asks for, from the proxy or the
    page. None for any other chat.

    With *box*, the computer that asks, the answer is kept for a while. Not
    without it: a chat's id can be used again once the chat is deleted, for one
    with another expert, which gets a computer of its own.

    Raises:
        ExpertNotFoundError: as `team_expert_actor`.
    """
    try:
        chat = await (
            _team_expert_of_box(session_id, box)
            if box
            else _team_expert_of_chat(session_id)
        )
        expert_id = chat.expert_id if chat else None
        only = chat.only_connections if chat else None
    except MissingRouteError:
        # An older database manager can say which expert the chat has, and
        # `team_expert_actor` refuses one that isn't known to be the person's.
        stored = await chat_db().get_chat_session_metadata(session_id)
        expert_id = stored.expert_id if stored else None
        only = stored.metadata.run_connection_ids if stored else None
        if stored and stored.metadata.team_expert and expert_id is None:
            raise ExpertNotFoundError(session_id)
    return await team_expert_actor(user_id, expert_id, only=only)


async def connections_of_chat(session_id: str, expert_id: str) -> list[str] | None:
    """Which of the team expert's connections work from its chat may use: those of the
    run, if the chat is one of a routine's, and None, all of them, for a member's. None
    of them once the chat is gone: nobody can say any more which it was."""
    chat = await _team_expert_of_chat(session_id)
    if chat is None or chat.expert_id != expert_id:
        return []
    return chat.only_connections


@cached(maxsize=10_000, ttl_seconds=_OWNER_TYPE_CACHE_SECONDS, cache_none=False)
async def _team_expert_of_box(session_id: str, _box: str) -> ChatTeamExpert | None:
    return await _team_expert_of_chat(session_id)


@create_retry_decorator(max_attempts=2, max_wait=0.5, retry_if=_worth_another_try)
async def _team_expert_of_chat(session_id: str) -> ChatTeamExpert | None:
    return await team_expert_connections_db(should_retry=False).team_expert_of_chat(
        session_id
    )


async def _is_teams(user_id: str | None, expert_id: str) -> bool:
    try:
        return bool(await _is_team_expert(expert_id))
    except MissingRouteError:
        # An older database manager can't say whose the expert is, but it knows
        # the person's own. Any other might be a team's, so its work is refused.
        own = user_id and await experts_db().get_expert(
            user_id, expert_id, include_workflows=False, include_archived=True
        )
        if not own:
            raise ExpertNotFoundError(expert_id)
        return False


# Asked by every tool call, step and turn of every expert, a person's own too, so
# a lost answer is asked for again, once and soon. Here, not by the client, which
# would go on asking an older database manager for a route it lacks.
@cached(maxsize=10_000, ttl_seconds=_OWNER_TYPE_CACHE_SECONDS, cache_none=False)
@create_retry_decorator(max_attempts=2, max_wait=0.5, retry_if=_worth_another_try)
async def _is_team_expert(expert_id: str) -> bool | None:
    return await team_expert_connections_db(should_retry=False).is_team_expert(
        expert_id
    )


class TeamExpertConnectionsStore(SharedCredentialsStore):
    """The connections one team's expert was granted, with the platform's own
    keys, as a person's store lists them with theirs. Read afresh each time, but
    once in `one_look`.
    Like the store it extends, it refuses every change to the list, and like a
    person's (`IntegrationCredentialsStore`) it reads the whole list: the store
    it extends reads one connection at a time, of an owner it's told."""

    def __init__(self, actor: TeamExpertActor) -> None:
        super().__init__()
        self._actor = actor
        self._organization_id = actor.organization_id
        self._scope_bound = True

    def scoped(self, organization_id: str | None) -> IntegrationCredentialsStore:
        if organization_id != self._actor.organization_id:
            raise PersonalConnectionsClosedError()
        return self

    async def _get_persisted_user_creds_unlocked(
        self, user_id: str
    ) -> list[Credentials]:
        _check_starter(self._actor, user_id)
        looked, whose = _looked_at.get(), self._actor
        if looked is not None and whose in looked:
            return [c.model_copy(deep=True) for c in looked[whose]]
        granted = await team_expert_connections_db().list_team_expert_connections(
            self._actor.user_id, self._actor.expert_id
        )
        found = [
            shared.credentials
            for shared in granted
            if self._actor.may_use(shared.credentials.id)
        ]
        if looked is not None:
            looked[whose] = [c.model_copy(deep=True) for c in found]
        return found

    async def get_all_creds(self, user_id: str) -> list[Credentials]:
        return await IntegrationCredentialsStore.get_all_creds(self, user_id)

    async def get_creds_by_id(
        self, user_id: str, credentials_id: str
    ) -> Credentials | None:
        return await IntegrationCredentialsStore.get_creds_by_id(
            self, user_id, credentials_id
        )

    async def _store_updated_creds(
        self, user_id: str, persisted: list[Credentials], updated: Credentials
    ) -> None:
        # A refresh writes through the owner's own store (`TeamExpertConnections`).
        _refuse()


class TeamExpertConnections(IntegrationCredentialsManager):
    """`IntegrationCredentialsManager` for a team's expert. The ``user_id`` its
    methods take has to be the person's who started the work, and says nothing
    about whose the connection is: each finds its owner, the team or the
    organization, and reads, leases and refreshes it under that owner's locks, as
    every other user of the connection does. It adds, changes and deletes none.

    What it hands out goes through `_if_still_granted`: the owner's side can wait,
    for a lock or for a provider, longer than the expert has the connection."""

    def __init__(self, actor: TeamExpertActor) -> None:
        self._actor = actor
        self.store = TeamExpertConnectionsStore(actor)

    def scoped(self, organization_id: str | None) -> IntegrationCredentialsManager:
        if organization_id != self._actor.organization_id:
            raise PersonalConnectionsClosedError()
        return self

    def shared(self, organization_id: str) -> IntegrationCredentialsManager:
        # Every connection of the team's, granted to the expert or not.
        _refuse()

    async def get(
        self,
        user_id: str,
        credentials_id: str,
        lock: bool = True,
        allow_sdk_default: bool = False,
    ) -> Credentials | None:
        _check_starter(self._actor, user_id)
        granted = await self.granted(credentials_id)
        if granted is None:
            if not _is_the_platforms(credentials_id):
                return None
            return await super().get(user_id, credentials_id, lock, allow_sdk_default)
        return await self._if_still_granted(
            credentials_id,
            self._owners().get(granted.owner_key, credentials_id, lock),
        )

    async def acquire_lease(
        self,
        user_id: str,
        credentials_id: str,
        allow_sdk_default: bool = False,
        *,
        refresh: bool = True,
    ) -> CredentialLease:
        _check_starter(self._actor, user_id)
        granted = await self.granted(credentials_id)
        if granted is None:
            # Not left to the lookup below: it would lease a connection given a
            # moment later under this person's lock instead of its owner's.
            if not _is_the_platforms(credentials_id):
                raise ValueError(f"Credentials #{credentials_id} not found")
            return await super().acquire_lease(
                user_id, credentials_id, allow_sdk_default, refresh=refresh
            )
        lease = await self._if_still_granted(
            credentials_id,
            self._owners().acquire_lease(
                granted.owner_key, credentials_id, refresh=refresh
            ),
            let_go=CredentialLease.release,
        )
        if lease is None:
            raise ValueError(f"Credentials #{credentials_id} not found")
        return lease

    async def refresh_if_needed(
        self, user_id: str, credentials: OAuth2Credentials, lock: bool = True
    ) -> OAuth2Credentials:
        _check_starter(self._actor, user_id)
        granted = await self.granted(credentials.id)
        if granted is None:
            raise ValueError("Credentials are unavailable in this organization")
        refreshed = await self._if_still_granted(
            credentials.id,
            self._owners().refresh_if_needed(granted.owner_key, credentials, lock),
        )
        if refreshed is None:
            raise ValueError("Credentials are unavailable in this organization")
        return refreshed

    def cached_getter(
        self, user_id: str, allow_sdk_default: bool = False
    ) -> Callable[[str], Coroutine[Any, Any, Credentials | None]]:
        # It reads the list once and goes on handing out what it found.
        _refuse()

    async def create(self, user_id: str, credentials: Credentials) -> None:
        _refuse()

    async def update(self, user_id: str, updated: Credentials) -> Credentials:
        _refuse()

    async def delete(self, user_id: str, credentials_id: str) -> None:
        _refuse()

    async def granted(self, credentials_id: str) -> SharedCredential | None:
        """The connection and who owns it, if the expert was granted it and this work
        may use it."""
        if not self._actor.may_use(credentials_id):
            return None
        return await team_expert_connections_db().get_team_expert_connection(
            self._actor.user_id, self._actor.expert_id, credentials_id
        )

    async def _if_still_granted(
        self,
        credentials_id: str,
        handed: Awaitable[T],
        *,
        let_go: Callable[[T], Awaitable[None]] | None = None,
    ) -> T | None:
        """What the owner's side *handed* over, or None once the expert no longer
        has the connection; then, and on an error, *let_go* of it.

        Raises:
            ExpertNotFoundError: the person may no longer start work with the
                expert, or it's gone.
        """
        value = await handed
        still = False
        try:
            still = credentials_id in await granted_now(self._actor)
        finally:
            if not still and value is not None and let_go is not None:
                await let_go(value)
        return value if still else None

    def _owners(self) -> IntegrationCredentialsManager:
        return IntegrationCredentialsManager().shared(self._actor.organization_id)


def _is_the_platforms(credentials_id: str) -> bool:
    # A default key that may not be used included, which is refused by name.
    return is_system_credential(credentials_id) or is_sdk_default(credentials_id)


def _check_starter(actor: TeamExpertActor, user_id: str) -> None:
    # Work that inherited the expert's scope but is for someone else.
    if user_id != actor.user_id:
        _refuse()


def _refuse() -> NoReturn:
    raise PersonalConnectionsClosedError()
