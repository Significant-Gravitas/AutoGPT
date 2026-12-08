"""The credentials a run may name: its starter's own, and the connections of a
team or the organization that the starter may use in the run's organization.

A connection that isn't the starter's resolves to a team's or the
organization's only when it lives in the run's organization and the starter's
role there lets them use it
(`backend.data.shared_credential_access.get_usable_shared_credential`); that
role is read again every time a run validates or a node resolves it, so
someone removed from the team stops being able to use it at the next node.
Anything else reads as unknown, as a missing connection does.

In an OWNER-mode run (a grant), the workflow owner's references are read in
the owner's store only and never come here; fields the person running it
fills in themselves resolve as in their own run.
"""

import logging
from typing import Awaitable, Callable

from backend.data import shared_credential_access
from backend.data.db import prisma
from backend.data.model import Credentials
from backend.data.shared_credentials import SharedCredential
from backend.integrations.credentials_store import (
    CredentialsSnapshot,
    is_system_credential,
)
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util.clients import get_database_manager_async_client

logger = logging.getLogger(__name__)


class RunCredentials(CredentialsSnapshot):
    """`CredentialsSnapshot` of a run's starter, loaded by *load_own*, which
    also finds the team's and the organization's connections they may use in
    *organization_id*, each looked up once however many nodes name it."""

    def __init__(
        self,
        load_own: Callable[[], Awaitable[list[Credentials]]],
        user_id: str,
        organization_id: str | None,
    ):
        super().__init__(load_own)
        self._user_id = user_id
        self._organization_id = organization_id
        self._shared: dict[str, Credentials | None] = {}
        self._shared_failed = False

    async def get(self, credentials_id: str) -> Credentials | None:
        own = await super().get(credentials_id)
        if own is not None or self._organization_id is None:
            return own
        if credentials_id not in self._shared:
            try:
                shared = await usable_shared_credential(
                    self._user_id, self._organization_id, credentials_id
                )
            except Exception:
                self._shared_failed = True
                raise
            self._shared[credentials_id] = shared.credentials if shared else None
        return self._shared[credentials_id]

    @property
    def failed(self) -> bool:
        """Also when looking up a team's or the organization's connection
        raised: it, or the call to it, couldn't be read, as when the
        person's own couldn't."""
        return super().failed or self._shared_failed


async def credentials_source(
    creds_manager: IntegrationCredentialsManager,
    user_id: str,
    organization_id: str | None,
    credentials_id: str,
) -> tuple[IntegrationCredentialsManager, str]:
    """The manager and store key a node of *user_id*'s run reads
    *credentials_id* through: the store of the team or organization that owns
    it when they may use it there, else their own, which reports it missing if
    it isn't theirs either.

    The shared side is one row looked up by id, which finds nothing for the
    person's own connections, so the common case costs no second read of
    their whole list."""
    if organization_id is None or is_system_credential(credentials_id):
        return creds_manager, user_id
    shared = await usable_shared_credential(user_id, organization_id, credentials_id)
    if shared is None:
        return creds_manager, user_id
    logger.debug(
        "Run of user %s uses connection #%s of %s",
        user_id[:12],
        credentials_id,
        shared.owner_key,
    )
    return creds_manager.shared(organization_id), shared.owner_key


async def usable_shared_credential(
    user_id: str, organization_id: str, credentials_id: str
) -> SharedCredential | None:
    """`get_usable_shared_credential`, from any process."""
    if prisma.is_connected():
        return await shared_credential_access.get_usable_shared_credential(
            user_id, organization_id, credentials_id
        )
    return await get_database_manager_async_client().get_usable_shared_credential(
        user_id, organization_id, credentials_id
    )
