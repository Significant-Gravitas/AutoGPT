"""The credentials store for the connections a team or an organization owns.

`IntegrationCredentialsManager` refreshes a sign-in under per-connection locks
and stores the result through its store. Bound to this store
(`IntegrationCredentialsManager.shared`), the same machinery serves a team's or
the organization's connections: wherever the store and the manager take a
``user_id``, this store takes the owner's key
(`backend.data.shared_credentials.shared_owner_key`), so every list and lock
is the owner's.

It reads one owner's rows (the whole list, or one connection on its own) and
writes a refreshed or re-marked one back on its own: that is all a lease, a
refresh and the idle sweep need. Adding, giving and removing a connection go
through `backend.data.shared_credential_access`, where the caller's role is
checked, so this store refuses them, and it refuses what only a person has: an
integrations record, with its sign-in state and managed credentials.
"""

from typing import NoReturn

from backend.data import shared_credentials
from backend.data.db import prisma
from backend.data.model import Credentials, OAuth2Credentials, UserIntegrations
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

    async def get_creds_by_id(
        self, user_id: str, credentials_id: str
    ) -> Credentials | None:
        """The one connection, read and decrypted on its own rather than
        picked out of the owner's whole list: a lease, a refresh and its
        reload each read it this way."""
        if prisma.is_connected():
            return await shared_credentials.get_owner_credential(
                user_id, self._owner_organization_id, credentials_id
            )
        return await get_database_manager_async_client().get_owner_credential(
            owner_key=user_id,
            organization_id=self._owner_organization_id,
            credential_id=credentials_id,
        )

    async def _persisted_with(
        self, user_id: str, credentials_id: str
    ) -> tuple[list[Credentials], Credentials | None]:
        # `_store_updated_creds` writes the one row back, so no list is read.
        return [], await self.get_creds_by_id(user_id, credentials_id)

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

    async def add_creds(self, user_id: str, credentials: Credentials) -> None:
        _refuse_change()

    async def delete_creds_by_id(self, user_id: str, credentials_id: str) -> None:
        _refuse_change()

    async def upsert_single_provider_creds(
        self, user_id: str, credentials: Credentials
    ) -> Credentials:
        _refuse_change()

    async def add_managed_credential(
        self, user_id: str, credential: Credentials
    ) -> None:
        _refuse_change()

    async def _set_user_integration_creds(
        self,
        user_id: str,
        credentials: list[Credentials],
        *,
        removed_id: str | None = None,
        replaced_provider: str | None = None,
    ) -> None:
        _refuse_change()

    async def get_user_integrations(self, user_id: str) -> UserIntegrations:
        return await self._get_user_integrations(user_id)

    async def _get_user_integrations(self, user_id: str) -> UserIntegrations:
        # Behind the integrations record's readers and writers, the sign-in
        # state tokens included.
        raise InvalidInputError(
            "A team or an organization has no integrations record of its own: "
            "sign-ins and managed credentials belong to a person's account"
        )


def _refuse_change() -> NoReturn:
    raise InvalidInputError(
        "A team's or an organization's connections are added and removed "
        "one at a time, by someone whose role there allows it"
    )
