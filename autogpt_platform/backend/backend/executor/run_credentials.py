"""The credentials a run may name: its starter's own, and the connections of a
team or the organization that the starter may use in the run's organization.

A run looks in its starter's own store first, so a run on their own
connections costs and risks nothing more than before. A connection that isn't
there resolves to a team's or the organization's only when it lives in the
run's organization and the starter's role there lets them use it
(`backend.data.shared_credential_access.get_usable_shared_credential`); that
role is read again every time a run validates or a node reads it, so someone
removed from the team stops being able to use it at the next node. Anything
else reads as unknown, as a missing connection does.

Nothing else: a run never reads another person's own store, so whoever runs a
workflow someone shared with them uses their own connections.

A run as a team's expert reads neither: only what that expert was granted
(`backend.integrations.expert_connections`), whatever its starter may use.
"""

import asyncio
import logging
from typing import Awaitable, Callable, TypeVar

from backend.data.db_accessors import shared_credential_access_db
from backend.data.model import Credentials
from backend.integrations.credential_scope import acting_team_expert
from backend.integrations.credentials_store import (
    CredentialsSnapshot,
    is_system_credential,
)
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.expert_connections import turn_connections

logger = logging.getLogger(__name__)

T = TypeVar("T")


class RunCredentials(CredentialsSnapshot):
    """`CredentialsSnapshot` of a run's starter, loaded by *load_own*, which
    also finds the team's and the organization's connections they may use in
    *organization_id*. Each is looked up once however many nodes name it, and
    a lookup that raised is shared the same way, so an outage costs one call
    per connection."""

    def __init__(
        self,
        load_own: Callable[[], Awaitable[list[Credentials]]],
        user_id: str,
        organization_id: str | None,
    ):
        super().__init__(load_own)
        self._user_id = user_id
        self._organization_id = organization_id
        self._shared: dict[str, asyncio.Task[Credentials | None]] = {}

    async def get(self, credentials_id: str) -> Credentials | None:
        own = await super().get(credentials_id)
        organization_id = self._organization_id
        if own is not None or organization_id is None:
            return own
        if acting_team_expert() is not None:
            return None
        lookup = self._shared.get(credentials_id)
        if lookup is None:
            lookup = asyncio.ensure_future(
                self._shared_credentials(organization_id, credentials_id)
            )
            self._shared[credentials_id] = lookup
        return await asyncio.shield(lookup)

    @property
    def failed(self) -> bool:
        """Also when looking up a team's or the organization's connection
        raised: it, or the call to it, couldn't be read, as when the
        person's own couldn't."""
        return super().failed or any(
            lookup.done() and not lookup.cancelled() and lookup.exception() is not None
            for lookup in self._shared.values()
        )

    async def _shared_credentials(
        self, organization_id: str, credentials_id: str
    ) -> Credentials | None:
        shared = await shared_credential_access_db().get_usable_shared_credential(
            self._user_id, organization_id, credentials_id
        )
        return shared.credentials if shared else None


async def read_run_credentials(
    read: Callable[[IntegrationCredentialsManager, str], Awaitable[T]],
    creds_manager: IntegrationCredentialsManager,
    *,
    user_id: str,
    organization_id: str | None,
    credentials_id: str,
) -> tuple[T, str]:
    """``read(manager, key)`` for a node of *user_id*'s run, and the store key
    it read under.

    It reads through the person's own store, and only when that raises
    ``ValueError`` (no such connection there) through the store of the team
    or organization that owns *credentials_id*, if they may use it in
    *organization_id*; otherwise the own store's error stands. As a team's
    expert it reads only what the expert was granted."""
    actor = acting_team_expert()
    if actor is not None:
        return await read(turn_connections(), user_id), f"expert:{actor.expert_id}"
    try:
        return await read(creds_manager, user_id), user_id
    except ValueError:
        source = await shared_source(
            creds_manager, user_id, organization_id, credentials_id
        )
        if source is None:
            raise
    manager, owner_key = source
    return await read(manager, owner_key), owner_key


async def shared_source(
    creds_manager: IntegrationCredentialsManager,
    user_id: str,
    organization_id: str | None,
    credentials_id: str,
) -> tuple[IntegrationCredentialsManager, str] | None:
    """The manager and owner key to read *credentials_id* through when it's a
    team's or the organization's connection *user_id* may use in
    *organization_id*; None otherwise."""
    if organization_id is None or is_system_credential(credentials_id):
        return None
    shared = await shared_credential_access_db().get_usable_shared_credential(
        user_id, organization_id, credentials_id
    )
    if shared is None:
        return None
    logger.debug(
        "Run of user %s uses connection #%s of %s",
        user_id[:12],
        credentials_id,
        shared.owner_key,
    )
    return creds_manager.shared(organization_id), shared.owner_key
