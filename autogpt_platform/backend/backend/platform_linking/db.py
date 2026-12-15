"""Platform link DB operations.

Directly accessed by the ``AgentServer`` / ``DatabaseManager`` pods (which
hold the Prisma connection). Other services go through
``backend.data.db_accessors.platform_linking_db`` so calls are transparently
routed via ``DatabaseManagerAsyncClient`` when no local Prisma is available.
"""

import asyncio
import logging
import secrets
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from prisma.errors import UniqueViolationError
from prisma.models import PlatformLink, PlatformLinkToken, PlatformUserLink

from backend.copilot.db import get_chat_session_metadata
from backend.data import lease_holder
from backend.data.db import query_raw_with_schema, transaction
from backend.data.lease_holder import (
    LeaseHolder,
    require_held_here,
    require_routable,
)
from backend.data.lease_mode import is_unheld, unheld_lease_id
from backend.data.lease_policy import holds_platform_link_lease
from backend.data.workspace import get_workspace, get_workspace_file
from backend.data.workspace_scope import (
    WorkspaceAccessDeniedError,
    WorkspaceScope,
    resolve_expert_workspace_scope,
)
from backend.util.exceptions import (
    LinkAlreadyExistsError,
    LinkFlowMismatchError,
    LinkTokenExpiredError,
    NotAuthorizedError,
    NotFoundError,
)
from backend.util.settings import Settings
from backend.util.workspace import WorkspaceManager

from .models import (
    ConfirmLinkResponse,
    ConfirmUserLinkResponse,
    CreateLinkTokenRequest,
    CreateUserLinkTokenRequest,
    DeleteLinkResponse,
    LinkTokenInfoResponse,
    LinkTokenResponse,
    LinkTokenStatusResponse,
    LinkType,
    Platform,
    PlatformLinkInfo,
    PlatformUserLinkInfo,
    ResolveResponse,
    WorkspaceArtifact,
)

logger = logging.getLogger(__name__)

LINK_TOKEN_EXPIRY_MINUTES = 30
PLATFORM_LINK_LEASE_TIMEOUT = timedelta(minutes=31)
_platform_link_leases: dict[
    str, tuple[asyncio.Event, asyncio.Task[None], asyncio.Future[None]]
] = {}


def _link_base_url() -> str:
    return Settings().config.platform_link_base_url


def _platform_link_scope(
    platform: str,
    platform_server_id: str | None,
    platform_user_id: str,
) -> str:
    if platform_server_id is not None:
        return f"platform-link:{platform}:server:{platform_server_id}"
    return f"platform-link:{platform}:user:{platform_user_id}"


async def _lock_platform_link_scope(
    tx,
    platform: str,
    platform_server_id: str | None,
    platform_user_id: str,
    *,
    shared: bool,
) -> None:
    scope = _platform_link_scope(platform, platform_server_id, platform_user_id)
    lock = "pg_advisory_xact_lock_shared" if shared else "pg_advisory_xact_lock"
    await tx.execute_raw(f"SELECT {lock}(hashtextextended($1, 0))", scope)


async def acquire_platform_link_lease(
    platform: str,
    platform_server_id: str | None,
    platform_user_id: str,
    *,
    lease_id: str | None = None,
) -> str:
    """A lease on the platform link's scope, under *lease_id* when the caller
    names it after the database manager holding it
    (`backend.data.lease_holder`). Held only when every lease is
    (`backend.data.lease_policy.holds_platform_link_lease`)."""
    if not holds_platform_link_lease(lease_id):
        return unheld_lease_id(lease_id)
    require_routable()
    if lease_id is None:
        lease_id = str(uuid4())
    require_held_here(lease_id)
    if (taken := _platform_link_leases.get(lease_id)) is not None:
        # The same name again: a retry of an acquire whose answer was lost.
        # It joins that lease rather than taking a second lock nobody would
        # release.
        await asyncio.shield(taken[2])
        return lease_id
    release = asyncio.Event()
    ready: asyncio.Future[None] = asyncio.get_running_loop().create_future()

    async def hold() -> None:
        try:
            async with transaction(timeout=PLATFORM_LINK_LEASE_TIMEOUT) as tx:
                await _lock_platform_link_scope(
                    tx,
                    platform,
                    platform_server_id,
                    platform_user_id,
                    shared=True,
                )
                if not ready.done():
                    ready.set_result(None)
                await release.wait()
        except BaseException as error:
            if not ready.done():
                ready.set_exception(error)
            else:
                logger.exception("Platform link lease %s failed", lease_id)
        finally:
            if _platform_link_leases.get(lease_id) is entry:
                del _platform_link_leases[lease_id]

    task = asyncio.create_task(hold(), name=f"platform-link-lease:{lease_id}")
    # Registered while it waits for its lock, so a release, or a retry under
    # the same name, finds it.
    entry = (release, task, ready)
    _platform_link_leases[lease_id] = entry
    try:
        await asyncio.shield(ready)
    except BaseException:
        release.set()
        await task
        raise
    return lease_id


async def live_lease_holder() -> LeaseHolder | None:
    """Where this process holds the platform-link leases it grants, asked by
    a named acquire whose `platform_linking_db()` is this module, as the
    database manager answers its clients."""
    return await lease_holder.live_lease_holder()


async def release_platform_link_lease(lease_id: str) -> bool:
    if is_unheld(lease_id):
        return True
    require_held_here(lease_id)
    lease = _platform_link_leases.get(lease_id)
    if lease is None:
        return False
    release, task, _ = lease
    release.set()
    await task
    return True


async def is_platform_link_lease_active(lease_id: str) -> bool:
    if is_unheld(lease_id):
        return True
    require_held_here(lease_id)
    lease = _platform_link_leases.get(lease_id)
    return lease is not None and not lease[1].done()


# ── Owner lookups ─────────────────────────────────────────────────────
# These return the owning AutoGPT user_id (or None). Using scalars instead
# of Prisma models keeps everything RPC-safe — Prisma objects are rejected
# by AppService's result validator.


# A link's owner unless their account is closed, in one query: the bot's
# link guard asks this once a second for each conversation it streams
# (`is_platform_link_owner`).
_OPEN_SERVER_LINK_OWNER = """
SELECT link."userId" AS user_id
FROM {schema_prefix}"PlatformLink" link
WHERE link.platform = $1::{schema_prefix}"PlatformType"
  AND link."platformServerId" = $2
  AND NOT EXISTS (
    SELECT 1 FROM {schema_prefix}"AccountDeletionRequest" closed
    WHERE closed."userId" = link."userId"
  )
"""
_OPEN_USER_LINK_OWNER = """
SELECT link."userId" AS user_id
FROM {schema_prefix}"PlatformUserLink" link
WHERE link.platform = $1::{schema_prefix}"PlatformType"
  AND link."platformUserId" = $2
  AND NOT EXISTS (
    SELECT 1 FROM {schema_prefix}"AccountDeletionRequest" closed
    WHERE closed."userId" = link."userId"
  )
"""


async def find_server_link_owner(
    platform: str, platform_server_id: str, *, open_only: bool = False
) -> str | None:
    """The user who linked the server; with *open_only*, None for a closed
    account, read in the same query."""
    if open_only:
        return await _open_owner(_OPEN_SERVER_LINK_OWNER, platform, platform_server_id)
    link = await PlatformLink.prisma().find_first(
        where={"platform": platform, "platformServerId": platform_server_id}
    )
    return link.userId if link else None


async def find_user_link_owner(
    platform: str, platform_user_id: str, *, open_only: bool = False
) -> str | None:
    """The user who linked the DMs; *open_only* as in find_server_link_owner."""
    if open_only:
        return await _open_owner(_OPEN_USER_LINK_OWNER, platform, platform_user_id)
    link = await PlatformUserLink.prisma().find_unique(
        where={
            "platform_platformUserId": {
                "platform": platform,
                "platformUserId": platform_user_id,
            }
        }
    )
    return link.userId if link else None


async def _open_owner(query: str, platform: str, platform_id: str) -> str | None:
    rows = await query_raw_with_schema(query, platform, platform_id)
    return rows[0]["user_id"] if rows else None


async def resolve_server_link(
    platform: str, platform_server_id: str
) -> ResolveResponse:
    owner = await find_server_link_owner(platform, platform_server_id)
    return ResolveResponse(linked=owner is not None)


async def resolve_user_link(
    platform: str, platform_user_id: str, include_account: bool = False
) -> ResolveResponse:
    if not include_account:
        owner = await find_user_link_owner(platform, platform_user_id)
        return ResolveResponse(linked=owner is not None)
    link = await PlatformUserLink.prisma().find_unique(
        where={
            "platform_platformUserId": {
                "platform": platform,
                "platformUserId": platform_user_id,
            }
        },
        include={"User": True},
    )
    if not link:
        return ResolveResponse(linked=False)
    email = link.User.email if link.User else None
    return ResolveResponse(linked=True, account_hint=mask_email(email))


def mask_email(email: str | None) -> str | None:
    """Mask an email for showing to its owner: 'bently@agpt.co' -> 'b***@agpt.co'."""
    if not email or "@" not in email:
        return None
    local, domain = email.rsplit("@", 1)
    if not local or not domain:
        return None
    return f"{local[0]}***@{domain}"


# ── Token creation ────────────────────────────────────────────────────


async def create_server_link_token(
    request: CreateLinkTokenRequest,
) -> LinkTokenResponse:
    platform = request.platform.value

    if await find_server_link_owner(platform, request.platform_server_id):
        raise LinkAlreadyExistsError(
            "This server is already linked to an AutoGPT account."
        )

    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=LINK_TOKEN_EXPIRY_MINUTES
    )

    # Atomic: invalidate pending tokens + create the new one, so two racing
    # create calls can't leave two valid tokens for the same target.
    async with transaction() as tx:
        await PlatformLinkToken.prisma(tx).update_many(
            where={
                "platform": platform,
                "linkType": LinkType.SERVER.value,
                "platformServerId": request.platform_server_id,
                "usedAt": None,
            },
            data={"usedAt": datetime.now(timezone.utc)},
        )
        await PlatformLinkToken.prisma(tx).create(
            data={
                "token": token,
                "platform": platform,
                "linkType": LinkType.SERVER.value,
                "platformServerId": request.platform_server_id,
                "platformUserId": request.platform_user_id,
                "platformUsername": request.platform_username,
                "serverName": request.server_name,
                "channelId": request.channel_id,
                "expiresAt": expires_at,
            }
        )

    logger.info(
        "Created SERVER link token for %s server %s (expires %s)",
        platform,
        request.platform_server_id,
        expires_at.isoformat(),
    )

    return LinkTokenResponse(
        token=token,
        expires_at=expires_at,
        link_url=f"{_link_base_url()}/{token}?platform={platform}",
    )


async def create_user_link_token(
    request: CreateUserLinkTokenRequest,
) -> LinkTokenResponse:
    platform = request.platform.value

    if await find_user_link_owner(platform, request.platform_user_id):
        raise LinkAlreadyExistsError(
            "Your DMs with the bot are already linked to an AutoGPT account."
        )

    token = secrets.token_urlsafe(32)
    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=LINK_TOKEN_EXPIRY_MINUTES
    )

    async with transaction() as tx:
        await PlatformLinkToken.prisma(tx).update_many(
            where={
                "platform": platform,
                "linkType": LinkType.USER.value,
                "platformUserId": request.platform_user_id,
                "usedAt": None,
            },
            data={"usedAt": datetime.now(timezone.utc)},
        )
        await PlatformLinkToken.prisma(tx).create(
            data={
                "token": token,
                "platform": platform,
                "linkType": LinkType.USER.value,
                "platformUserId": request.platform_user_id,
                "platformUsername": request.platform_username,
                "expiresAt": expires_at,
            }
        )

    logger.info(
        "Created USER link token for %s (expires %s)", platform, expires_at.isoformat()
    )

    return LinkTokenResponse(
        token=token,
        expires_at=expires_at,
        link_url=f"{_link_base_url()}/{token}?platform={platform}",
    )


# ── Token status / info ───────────────────────────────────────────────


async def get_link_token_status(token: str) -> LinkTokenStatusResponse:
    link_token = await PlatformLinkToken.prisma().find_unique(where={"token": token})

    if not link_token:
        raise NotFoundError("Token not found.")

    if link_token.usedAt is not None:
        # A superseded token (invalidated by create_*_token) has usedAt set
        # without a backing link row — report expired, not linked.
        if link_token.linkType == LinkType.USER.value:
            owner = await find_user_link_owner(
                link_token.platform, link_token.platformUserId
            )
        else:
            owner = (
                await find_server_link_owner(
                    link_token.platform, link_token.platformServerId
                )
                if link_token.platformServerId
                else None
            )
        return LinkTokenStatusResponse(status="linked" if owner else "expired")

    if link_token.expiresAt.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc):
        return LinkTokenStatusResponse(status="expired")

    return LinkTokenStatusResponse(status="pending")


async def get_link_token_info(token: str) -> LinkTokenInfoResponse:
    link_token = await PlatformLinkToken.prisma().find_unique(where={"token": token})

    if not link_token or link_token.usedAt is not None:
        raise NotFoundError("Token not found.")

    if link_token.expiresAt.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc):
        raise LinkTokenExpiredError("Token expired.")

    return LinkTokenInfoResponse(
        platform=link_token.platform,
        link_type=LinkType(link_token.linkType),
        server_name=link_token.serverName,
    )


# ── Confirmation (user-facing, JWT-authed) ────────────────────────────


def _enforce_verified_identity(
    token_platform_user_id: str, verified_platform_user_id: str | None
) -> None:
    """When the caller carries a platform-verified identity (Telegram
    login_url payload), the token must have been minted for that same
    platform user — a forwarded/leaked link URL then fails instead of
    binding to whoever opened it.

    A DM link may come without one: the bot falls back to a plain URL button
    when Telegram refuses the sign-in button (its domain isn't registered with
    @BotFather, or the link isn't HTTPS). Requiring one there would not stop
    an attacker, who can send on the URL their own tap opened, signed identity
    and all, and it would break DM linking. A group's link does need it
    (`confirm_server_link`)."""
    if verified_platform_user_id is not None and (
        token_platform_user_id != verified_platform_user_id
    ):
        raise NotAuthorizedError("This link was created for a different platform user.")


async def confirm_server_link(
    token: str, user_id: str, verified_platform_user_id: str | None = None
) -> ConfirmLinkResponse:
    link_token = await PlatformLinkToken.prisma().find_unique(where={"token": token})

    if not link_token:
        raise NotFoundError("Token not found.")
    if link_token.linkType != LinkType.SERVER.value:
        raise LinkFlowMismatchError("This link is for a different linking flow.")
    if link_token.usedAt is not None:
        raise LinkTokenExpiredError("This link has already been used.")
    if link_token.expiresAt.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc):
        raise LinkTokenExpiredError("This link has expired.")
    if not link_token.platformServerId:
        raise LinkFlowMismatchError("Server token missing server ID.")
    if (
        link_token.platform == Platform.TELEGRAM.value
        and verified_platform_user_id is None
    ):
        # The bot posts a group's link in the group itself, so only the
        # identity Telegram signs onto the button tells the admin who ran
        # /setup apart from any other member who opens it.
        raise NotAuthorizedError(
            "Open this link with the button in your Telegram group, so "
            "Telegram can confirm it's you."
        )
    _enforce_verified_identity(link_token.platformUserId, verified_platform_user_id)

    owner = await find_server_link_owner(
        link_token.platform, link_token.platformServerId
    )
    if owner:
        detail = (
            "This server is already linked to your account."
            if owner == user_id
            else "This server is already linked to another AutoGPT account."
        )
        raise LinkAlreadyExistsError(detail)

    # Atomic consume + create so a failed create doesn't burn the token.
    now = datetime.now(timezone.utc)
    try:
        async with transaction() as tx:
            updated = await PlatformLinkToken.prisma(tx).update_many(
                where={"token": token, "usedAt": None, "expiresAt": {"gt": now}},
                data={"usedAt": now},
            )
            if updated == 0:
                raise LinkTokenExpiredError("This link has already been used.")
            await PlatformLink.prisma(tx).create(
                data={
                    "userId": user_id,
                    "platform": link_token.platform,
                    "platformServerId": link_token.platformServerId,
                    "ownerPlatformUserId": link_token.platformUserId,
                    "serverName": link_token.serverName,
                }
            )
    except UniqueViolationError as exc:
        raise LinkAlreadyExistsError(
            "This server was just linked by another request."
        ) from exc

    logger.info(
        "Linked %s server %s to user ...%s",
        link_token.platform,
        link_token.platformServerId,
        user_id[-8:],
    )

    return ConfirmLinkResponse(
        success=True,
        platform=link_token.platform,
        platform_server_id=link_token.platformServerId,
        server_name=link_token.serverName,
    )


async def confirm_user_link(
    token: str, user_id: str, verified_platform_user_id: str | None = None
) -> ConfirmUserLinkResponse:
    link_token = await PlatformLinkToken.prisma().find_unique(where={"token": token})

    if not link_token:
        raise NotFoundError("Token not found.")
    if link_token.linkType != LinkType.USER.value:
        raise LinkFlowMismatchError("This link is for a different linking flow.")
    if link_token.usedAt is not None:
        raise LinkTokenExpiredError("This link has already been used.")
    if link_token.expiresAt.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc):
        raise LinkTokenExpiredError("This link has expired.")
    _enforce_verified_identity(link_token.platformUserId, verified_platform_user_id)

    owner = await find_user_link_owner(link_token.platform, link_token.platformUserId)
    if owner:
        detail = (
            "Your DMs are already linked to your account."
            if owner == user_id
            else "This platform user is already linked to another AutoGPT account."
        )
        raise LinkAlreadyExistsError(detail)

    now = datetime.now(timezone.utc)
    try:
        async with transaction() as tx:
            updated = await PlatformLinkToken.prisma(tx).update_many(
                where={"token": token, "usedAt": None, "expiresAt": {"gt": now}},
                data={"usedAt": now},
            )
            if updated == 0:
                raise LinkTokenExpiredError("This link has already been used.")
            await PlatformUserLink.prisma(tx).create(
                data={
                    "userId": user_id,
                    "platform": link_token.platform,
                    "platformUserId": link_token.platformUserId,
                    "platformUsername": link_token.platformUsername,
                }
            )
    except UniqueViolationError as exc:
        raise LinkAlreadyExistsError(
            "Your DMs were just linked by another request."
        ) from exc

    logger.info(
        "Linked %s DMs to AutoGPT user ...%s", link_token.platform, user_id[-8:]
    )

    return ConfirmUserLinkResponse(
        success=True,
        platform=link_token.platform,
        platform_user_id=link_token.platformUserId,
    )


# ── Listing ───────────────────────────────────────────────────────────


async def list_server_links(user_id: str) -> list[PlatformLinkInfo]:
    links = await PlatformLink.prisma().find_many(
        where={"userId": user_id},
        order={"linkedAt": "desc"},
    )
    return [
        PlatformLinkInfo(
            id=link.id,
            platform=link.platform,
            platform_server_id=link.platformServerId,
            owner_platform_user_id=link.ownerPlatformUserId,
            server_name=link.serverName,
            linked_at=link.linkedAt,
        )
        for link in links
    ]


async def list_user_links(user_id: str) -> list[PlatformUserLinkInfo]:
    links = await PlatformUserLink.prisma().find_many(
        where={"userId": user_id},
        order={"linkedAt": "desc"},
    )
    return [
        PlatformUserLinkInfo(
            id=link.id,
            platform=link.platform,
            platform_user_id=link.platformUserId,
            platform_username=link.platformUsername,
            linked_at=link.linkedAt,
        )
        for link in links
    ]


# ── Backfill ──────────────────────────────────────────────────────────


async def refresh_server_link_name(
    platform: str, platform_server_id: str, server_name: str
) -> None:
    """Update the display name on a PlatformLink row, keyed by platform + server ID.

    Called by chat-bot adapters when they learn (or re-learn) a server's
    display name — e.g. Discord's on_ready / on_guild_join events. The bot
    only knows the platform-side identifiers, not the AutoGPT PlatformLink
    UUID, so we key off (platform, platform_server_id), which is unique.

    No-ops if no matching link exists (the bot is in a server the user
    never linked) or the row's name already matches. Best-effort: DB errors
    are logged but not raised — refreshing a display name is never
    critical-path.
    """
    if not server_name:
        return
    try:
        # `serverName: {"not": ...}` excludes NULL rows in SQL (`NULL != 'x'`
        # is NULL, not true), so we OR in the explicit NULL case to make
        # sure first-time backfills land for legacy links.
        await PlatformLink.prisma().update_many(
            where={
                "platform": platform,
                "platformServerId": platform_server_id,
                "OR": [
                    {"serverName": None},
                    {"serverName": {"not": server_name}},
                ],
            },
            data={"serverName": server_name},
        )
    except Exception as exc:
        logger.warning(
            "Failed to refresh server_name for %s server %s: %s",
            platform,
            platform_server_id,
            exc,
        )


# ── Deletion ──────────────────────────────────────────────────────────


async def delete_server_link(link_id: str, user_id: str) -> DeleteLinkResponse:
    link = await PlatformLink.prisma().find_unique(where={"id": link_id})
    if not link:
        raise NotFoundError("Link not found.")
    if link.userId != user_id:
        raise NotAuthorizedError("Not your link.")

    async with transaction() as tx:
        await _lock_platform_link_scope(
            tx,
            link.platform,
            link.platformServerId,
            link.ownerPlatformUserId,
            shared=False,
        )
        current = await PlatformLink.prisma(tx).find_unique(where={"id": link_id})
        if current is None:
            raise NotFoundError("Link not found.")
        if current.userId != user_id:
            raise NotAuthorizedError("Not your link.")
        await PlatformLink.prisma(tx).delete(where={"id": link_id})
    logger.info(
        "Unlinked %s server %s from user ...%s",
        link.platform,
        link.platformServerId,
        user_id[-8:],
    )
    return DeleteLinkResponse(success=True)


async def delete_user_link(link_id: str, user_id: str) -> DeleteLinkResponse:
    link = await PlatformUserLink.prisma().find_unique(where={"id": link_id})
    if not link:
        raise NotFoundError("Link not found.")
    if link.userId != user_id:
        raise NotAuthorizedError("Not your link.")

    async with transaction() as tx:
        await _lock_platform_link_scope(
            tx,
            link.platform,
            None,
            link.platformUserId,
            shared=False,
        )
        current = await PlatformUserLink.prisma(tx).find_unique(where={"id": link_id})
        if current is None:
            raise NotFoundError("Link not found.")
        if current.userId != user_id:
            raise NotAuthorizedError("Not your link.")
        await PlatformUserLink.prisma(tx).delete(where={"id": link_id})
    logger.info("Unlinked %s DMs from AutoGPT user ...%s", link.platform, user_id[-8:])
    return DeleteLinkResponse(success=True)


# ── Cleanup ──────────────────────────────────────────────────────────

# Keep recently-expired rows for debugging.
LINK_TOKEN_RETENTION_HOURS = 24


async def fetch_workspace_artifact(
    session_id: str, file_id: str, max_bytes: int
) -> WorkspaceArtifact | None:
    """Resolve a workspace file ID to bytes, scoped to a chat session's owner.

    Returns ``None`` when the file doesn't exist, doesn't belong to the
    session's owning user, or is larger than ``max_bytes``. The bot uses
    ``None`` as the trigger to fall back to a link-to-chat button.

    The session→user→workspace→file chain is load-bearing: the LLM emits
    arbitrary ``workspace://`` URIs in the chat stream, so we must never
    serve a file just because the bot claimed an ID — only files owned by
    the same user the session belongs to are returned. An expert session is
    further confined to that expert's file scope, exactly like the copilot
    tools; a file outside it is treated as not found.
    """
    session = await get_chat_session_metadata(session_id)
    if session is None:
        logger.debug("fetch_workspace_artifact: session %s not found", session_id)
        return None
    workspace = await get_workspace(session.user_id)
    if workspace is None:
        logger.debug(
            "fetch_workspace_artifact: no workspace for session %s", session_id
        )
        return None
    file = await get_workspace_file(
        file_id,
        workspace.id,
        session.organization_id,
        session.team_id,
    )
    if file is None or file.session_id != session_id:
        # File isn't owned by the session's user — expected when the LLM emits
        # a stale or hallucinated workspace URI, so debug rather than warn.
        logger.debug(
            "fetch_workspace_artifact: file %s not in workspace for session %s",
            file_id,
            session_id,
        )
        return None
    if file.size_bytes > max_bytes:
        logger.debug(
            "fetch_workspace_artifact: file %s is %d bytes, over %d cap",
            file_id,
            file.size_bytes,
            max_bytes,
        )
        return None

    scope: WorkspaceScope | None = None
    if session.expert_id is not None:
        scope = await resolve_expert_workspace_scope(session.user_id, session.expert_id)
        scope = scope.with_session(session_id)
    manager = WorkspaceManager(
        user_id=session.user_id,
        workspace_id=workspace.id,
        session_id=session_id,
        organization_id=session.organization_id,
        team_id=session.team_id,
        access="execute",
        scope=scope,
    )
    try:
        content = await manager.read_file_by_id(file_id)
    except WorkspaceAccessDeniedError:
        logger.warning(
            "fetch_workspace_artifact: file %s is outside the scope of expert "
            "session %s",
            file_id,
            session_id,
        )
        return None
    except FileNotFoundError:
        # DB row exists but the storage blob is gone — genuinely unexpected,
        # so keep this one at warning level.
        logger.warning(
            "fetch_workspace_artifact: file %s db row present but storage "
            "blob missing",
            file_id,
        )
        return None
    return WorkspaceArtifact(
        file_id=file_id,
        filename=file.name,
        mime_type=file.mime_type or "application/octet-stream",
        size_bytes=file.size_bytes,
        content=content,
    )


async def cleanup_expired_platform_link_tokens() -> int:
    """Delete PlatformLinkToken rows expired beyond the retention window."""
    cutoff = datetime.now(timezone.utc) - timedelta(hours=LINK_TOKEN_RETENTION_HOURS)
    deleted = await PlatformLinkToken.prisma().delete_many(
        where={"expiresAt": {"lt": cutoff}}
    )
    if deleted > 0:
        logger.info("Cleaned up %d expired platform link tokens", deleted)
    return deleted
