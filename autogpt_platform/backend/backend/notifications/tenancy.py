import logging
from collections.abc import AsyncIterator, Awaitable
from contextlib import asynccontextmanager
from typing import TypeVar

from backend.data.db_accessors import (
    LIVE_LEASE_IDLE_SECONDS,
    LiveResourceAccessRevoked,
    LiveResourceLeaseGuard,
    acquire_named_live_resource_scopes_lease,
    end_live_lease,
)
from backend.data.notifications import NotificationScope
from backend.util.clients import get_database_manager_async_client

logger = logging.getLogger(__name__)
T = TypeVar("T")


def normalize_scopes(scopes: list[NotificationScope]) -> list[NotificationScope]:
    keys = {(scope.organization_id, scope.team_id) for scope in scopes}
    return [
        NotificationScope(organization_id=organization_id, team_id=team_id)
        for organization_id, team_id in sorted(
            keys, key=lambda scope: tuple(part or "" for part in scope)
        )
    ]


def scope_keys(scopes: list[NotificationScope]) -> set[tuple[str | None, str | None]]:
    return {(scope.organization_id, scope.team_id) for scope in scopes}


def scope_org_ids(scopes: list[NotificationScope]) -> list[str | None]:
    """The orgs a notification is delivered in, which decide whether the
    leases on its sources are held (`backend.data.lease_policy`)."""
    return sorted({scope.organization_id for scope in scopes}, key=lambda o: o or "")


@asynccontextmanager
async def authorized_notification_scopes(
    user_id: str,
    candidate_scopes: list[NotificationScope],
) -> AsyncIterator[tuple[list[NotificationScope], tuple[LiveResourceLeaseGuard, ...]]]:
    db_client = get_database_manager_async_client(should_retry=False)
    normalized = normalize_scopes(candidate_scopes)
    authorized = [scope for scope in normalized if scope.organization_id is None]
    remote_scopes: list[tuple[str, str | None]] = [
        (scope.organization_id, scope.team_id)
        for scope in normalized
        if scope.organization_id is not None
    ]
    guards: tuple[LiveResourceLeaseGuard, ...] = ()

    try:
        if remote_scopes:
            lease_id, remote_authorized = (
                await acquire_named_live_resource_scopes_lease(
                    db_client,
                    user_id,
                    remote_scopes,
                    "execute",
                    idle_seconds=LIVE_LEASE_IDLE_SECONDS,
                )
            )
            guard = LiveResourceLeaseGuard(db_client, lease_id)
            # The guard is used for as long as the caller holds the scopes,
            # so it renews the lease all that time.
            guard.start_heartbeat()
            guards = (guard,)
            authorized.extend(
                NotificationScope(organization_id=organization_id, team_id=team_id)
                for organization_id, team_id in remote_authorized
            )
            authorized_remote_keys: set[tuple[str, str | None]] = {
                (scope.organization_id, scope.team_id)
                for scope in authorized
                if scope.organization_id is not None
            }
            denied = set(remote_scopes) - authorized_remote_keys
            if denied:
                logger.info(
                    "Dropping %s revoked notification scopes for user %s",
                    len(denied),
                    user_id,
                )

        yield normalize_scopes(authorized), guards
    finally:
        if guards and not await end_live_lease(
            guards[0], db_client.release_live_resource_lease
        ):
            raise LiveResourceAccessRevoked("notification_lease_lost")


async def run_with_notification_guards(
    action: Awaitable[T], guards: tuple[LiveResourceLeaseGuard, ...]
) -> T:
    guarded_action = action
    for guard in reversed(guards):
        guarded_action = guard.run(guarded_action)
    return await guarded_action
