"""The credentials store for the connections a team or an organization owns.

`IntegrationCredentialsManager` refreshes a sign-in under per-connection locks
and stores the result through its store. Bound to this store
(`IntegrationCredentialsManager.shared`), the same machinery serves a team's or
the organization's connections: wherever the store and the manager take a
``user_id``, this store takes the owner's key
(`backend.data.shared_credentials.shared_owner_key`), so every list and lock
is the owner's. It reads one owner's rows and writes a refreshed one back on
its own. Adding, giving and removing a connection go through
`backend.data.shared_credential_access`, where the caller's role is checked,
never through this store.
"""

from backend.data import shared_credentials
from backend.data.db import prisma
from backend.data.model import Credentials, OAuth2Credentials
from backend.integrations.credentials_store import IntegrationCredentialsStore
from backend.util.clients import get_database_manager_async_client
from backend.util.exceptions import InvalidInputError


async def get_near_expiry_shared_oauth_credentials(
    refresh_before: int,
) -> list[tuple[str, str, OAuth2Credentials]]:
    """`backend.data.shared_credentials`'s sweep, from any process."""
    if prisma.is_connected():
        return await shared_credentials.get_near_expiry_shared_oauth_credentials(
            refresh_before
        )
    return await get_database_manager_async_client().get_near_expiry_shared_oauth_credentials(
        refresh_before
    )


class SharedCredentialsStore(IntegrationCredentialsStore):
    """`IntegrationCredentialsStore` over one owner's connections, keyed by
    the owner's key where the base class takes a user id."""

    @property
    def _owner_organization_id(self) -> str:
        """The organization this store reads and writes in; a team's or an
        organization's connections are never read outside one."""
        if self.organization_id is None:
            raise ValueError("A shared credentials store needs an organization")
        return self.organization_id

    async def _get_persisted_user_creds_unlocked(
        self, user_id: str
    ) -> list[Credentials]:
        if prisma.is_connected():
            return await shared_credentials.get_owner_credentials(
                user_id, self._owner_organization_id
            )
        return list(
            await get_database_manager_async_client().get_owner_credentials(
                owner_key=user_id, organization_id=self._owner_organization_id
            )
        )

    async def get_all_creds(self, user_id: str) -> list[Credentials]:
        """The owner's connections. The platform's own keys are offered to a
        person, never listed as a team's or an organization's."""
        return await self._get_persisted_user_creds_unlocked(user_id)

    async def _store_updated_creds(
        self, user_id: str, persisted: list[Credentials], updated: Credentials
    ) -> None:
        if prisma.is_connected():
            await shared_credentials.update_owner_credential(
                user_id, self._owner_organization_id, updated
            )
            return
        await get_database_manager_async_client().update_owner_credential(
            owner_key=user_id,
            organization_id=self._owner_organization_id,
            updated=updated,
        )

    async def _set_user_integration_creds(
        self, user_id: str, credentials: list[Credentials]
    ) -> None:
        raise InvalidInputError(
            "A team's or an organization's connections are added and removed "
            "one at a time, by someone whose role there allows it"
        )
