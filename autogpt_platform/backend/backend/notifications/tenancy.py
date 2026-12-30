import asyncio
import logging

from backend.data.notifications import NotificationScope
from backend.util.clients import get_database_manager_async_client

logger = logging.getLogger(__name__)


def normalize_scopes(scopes: list[NotificationScope]) -> list[NotificationScope]:
    keys = scope_keys(scopes)
    return [
        NotificationScope(organization_id=organization_id, team_id=team_id)
        for organization_id, team_id in sorted(
            keys, key=lambda scope: tuple(part or "" for part in scope)
        )
    ]


def scope_key(scope: NotificationScope) -> tuple[str | None, str | None]:
    """What tells one notification scope from another."""
    return scope.organization_id, scope.team_id


def scope_keys(scopes: list[NotificationScope]) -> set[tuple[str | None, str | None]]:
    return {scope_key(scope) for scope in scopes}


async def authorized_notification_scopes(
    user_id: str,
    candidate_scopes: list[NotificationScope],
) -> list[NotificationScope]:
    """The scopes of *candidate_scopes* a notification may still speak for:
    every one with no organization, and each organization's where
    *user_id*'s access stands, read once, a plain check that holds nothing.
    An email under way is sent whatever changes while it is
    (`backend.notifications.briefing_runner`)."""
    normalized = normalize_scopes(candidate_scopes)
    remote = [scope for scope in normalized if scope.organization_id is not None]
    if not remote:
        return normalized
    db_client = get_database_manager_async_client(should_retry=False)
    allowed = await asyncio.gather(
        *(
            db_client.has_live_resource_access(
                user_id, scope.organization_id, scope.team_id, "execute"
            )
            for scope in remote
        )
    )
    denied = scope_keys([scope for scope, ok in zip(remote, allowed) if not ok])
    if denied:
        logger.info(
            "Dropping %s revoked notification scopes for user %s",
            len(denied),
            user_id,
        )
    return [scope for scope in normalized if scope_key(scope) not in denied]
