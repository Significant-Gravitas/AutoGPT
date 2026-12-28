"""Orchestration, Redis caching, and PII-free PostHog analytics for inbox discovery."""

import asyncio
import logging
from collections.abc import Sequence
from typing import Any, Protocol

import httpx

from backend.data import redis_client
from backend.data.model import OAuth2Credentials
from backend.integrations.credential_scope import credential_organization_id
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.inbox_discovery.catalog import SUPPORTED_TOOL_CATALOG
from backend.integrations.inbox_discovery.classifier import classify_inbox_headers
from backend.integrations.inbox_discovery.gmail_scanner import (
    has_gmail_search_scope,
    scan_gmail_inbox,
)
from backend.integrations.inbox_discovery.microsoft_scanner import (
    has_microsoft_mail_read_scope,
    scan_microsoft_inbox,
)
from backend.integrations.inbox_discovery.models import (
    Confidence,
    DetectedTool,
    InboxDiscoveryResult,
    MailProvider,
)
from backend.integrations.providers import ProviderName, provider_key
from backend.util import product_analytics
from backend.util.feature_flag import Flag, is_feature_enabled
from backend.util.posthog_events import PostHogEvent

logger = logging.getLogger(__name__)


class AsyncKVClient(Protocol):
    async def get(self, name: str) -> Any: ...

    async def set(
        self, name: str, value: Any, *, ex: int | None = None, nx: bool = False
    ) -> Any: ...

    async def delete(self, *names: str) -> Any: ...

    async def sadd(self, name: str, *values: str) -> Any: ...

    async def smembers(self, name: str) -> Any: ...

    async def expire(self, name: str, time: int) -> Any: ...


CACHE_KEY_PREFIX = "inbox-tool-discovery:"
LOCK_KEY_PREFIX = "inbox-tool-discovery:lock:"
# A Redis set of slugs: each dismissal adds one member, so two at once both
# land.
DISMISSED_KEY_PREFIX = "inbox-tool-discovery:dismissed-set:"
CACHE_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days
LOCK_TTL_SECONDS = 60
REDIS_READ_TIMEOUT_S = 1.0
_ALL_MAIL_PROVIDERS: tuple[MailProvider, ...] = ("google", "microsoft")
# Only a tool the catalog can detect can be dismissed, which also bounds the
# set a person can grow.
_DISMISSABLE_SLUGS = frozenset(entry.slug for entry in SUPPORTED_TOOL_CATALOG)

_creds_manager = IntegrationCredentialsManager()
# Held so background scans are never garbage-collected mid-flight.
_active_scans: set[asyncio.Task[None]] = set()


def _cache_key(owner: str) -> str:
    return f"{CACHE_KEY_PREFIX}{owner}"


def _lock_key(owner: str, provider: MailProvider) -> str:
    return f"{LOCK_KEY_PREFIX}{owner}:{provider}"


def _dismissed_key(owner: str) -> str:
    return f"{DISMISSED_KEY_PREFIX}{owner}"


async def _results_owner(
    user_id: str, *, timeout_s: float = REDIS_READ_TIMEOUT_S
) -> str | None:
    """Whose discovery the keys above hold: the person, in the organization
    whose connections the scan reads (`credential_organization_id`). None
    when it can't be told whether that organization is their personal one.

    Connections are kept per person and organization, so what one
    organization's mailbox shows stays in that organization. The person's
    personal organization keeps the key every discovery had before
    organizations, the person alone, so their cache and dismissals still
    apply. With None nothing is read or written: a guessed key could file a
    result or a dismissal where the next read doesn't look.
    """
    organization_id = credential_organization_id()
    if organization_id is None:
        return user_id
    try:
        async with asyncio.timeout(timeout_s):
            personal = await _creds_manager.store.is_personal_scope(user_id)
    except Exception:
        logger.debug(
            "Inbox discovery could not tell whether organization %s is user %s's "
            "personal one",
            organization_id,
            user_id,
            exc_info=True,
        )
        return None
    return user_id if personal else f"{user_id}:{organization_id}"


async def get_dismissed_tool_slugs(
    user_id: str,
    *,
    redis: AsyncKVClient | redis_client.AsyncRedisClient | None = None,
    timeout_s: float = REDIS_READ_TIMEOUT_S,
) -> set[str]:
    """Read tool slugs the user dismissed during onboarding, in the
    organization this runs in. Never raises."""
    if not user_id:
        return set()
    owner = await _results_owner(user_id, timeout_s=timeout_s)
    if owner is None:
        return set()
    return await _read_dismissed_tool_slugs(owner, redis=redis, timeout_s=timeout_s)


async def _read_dismissed_tool_slugs(
    owner: str,
    *,
    redis: AsyncKVClient | redis_client.AsyncRedisClient | None,
    timeout_s: float,
) -> set[str]:
    try:
        client = redis or await asyncio.wait_for(
            redis_client.get_redis_async(), timeout=timeout_s
        )
        members = await asyncio.wait_for(
            client.smembers(_dismissed_key(owner)), timeout=timeout_s
        )
    except Exception:
        logger.debug(
            "Inbox discovery dismissed slugs read failed for %s",
            owner,
            exc_info=True,
        )
        return set()
    slugs: set[str] = set()
    for member in members or ():
        text = member.decode("utf-8") if isinstance(member, bytes) else str(member)
        if text.strip():
            slugs.add(text.strip().lower())
    return slugs


async def dismiss_detected_tool(
    user_id: str,
    slug: str,
    *,
    redis: AsyncKVClient | None = None,
    timeout_s: float = REDIS_READ_TIMEOUT_S,
) -> bool:
    """Persist dismissal of a detected tool slug for this user, in the
    organization this runs in. Never raises.

    False, storing nothing, for a slug the catalog cannot detect, or when it
    can't be told whose dismissals these are (`_results_owner`).
    """
    normalized = slug.strip().lower()
    if not user_id or normalized not in _DISMISSABLE_SLUGS:
        return False
    owner = await _results_owner(user_id, timeout_s=timeout_s)
    if owner is None:
        return False
    try:
        client = redis or await asyncio.wait_for(
            redis_client.get_redis_async(), timeout=timeout_s
        )
        key = _dismissed_key(owner)
        await asyncio.wait_for(client.sadd(key, normalized), timeout=timeout_s)
        await asyncio.wait_for(client.expire(key, CACHE_TTL_SECONDS), timeout=timeout_s)
        return True
    except Exception:
        logger.warning(
            "Failed to persist dismissed tool slug for user %s",
            user_id,
            exc_info=True,
        )
        return False


def credential_has_mail_read_scope(provider: str, scopes: Sequence[str]) -> bool:
    """Return True if *provider* and *scopes* support inbox tool discovery."""
    key = provider_key(provider)
    if key == ProviderName.GOOGLE.value:
        return has_gmail_search_scope(scopes)
    if key == ProviderName.MICROSOFT.value:
        return has_microsoft_mail_read_scope(scopes)
    return False


class _CacheUnreadable(Exception):
    """Redis could not be read, as opposed to holding no entry."""


async def get_cached_inbox_discovery(
    user_id: str,
    *,
    redis: AsyncKVClient | None = None,
    timeout_s: float = REDIS_READ_TIMEOUT_S,
) -> InboxDiscoveryResult | None:
    """Read the user's cached PII-free inbox discovery result, in the
    organization this runs in. Never raises."""
    if not user_id:
        return None
    owner = await _results_owner(user_id, timeout_s=timeout_s)
    if owner is None:
        return None
    return await _get_cached_inbox_discovery(owner, redis=redis, timeout_s=timeout_s)


async def _get_cached_inbox_discovery(
    owner: str, *, redis: AsyncKVClient | None, timeout_s: float
) -> InboxDiscoveryResult | None:
    try:
        return await _read_cached_inbox_discovery(
            owner, redis=redis, timeout_s=timeout_s
        )
    except _CacheUnreadable:
        logger.debug("Inbox discovery cache read failed for %s", owner, exc_info=True)
        return None


async def _read_cached_inbox_discovery(
    owner: str,
    *,
    redis: AsyncKVClient | None = None,
    timeout_s: float = REDIS_READ_TIMEOUT_S,
) -> InboxDiscoveryResult | None:
    """The cached result, or None when there is none or it is corrupt.

    Raises:
        _CacheUnreadable: when Redis could not be read.
    """
    try:
        client = redis or await asyncio.wait_for(
            redis_client.get_redis_async(), timeout=timeout_s
        )
        raw = await asyncio.wait_for(client.get(_cache_key(owner)), timeout=timeout_s)
    except Exception as exc:
        raise _CacheUnreadable from exc
    if not raw:
        return None
    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        return InboxDiscoveryResult.model_validate_json(text)
    except Exception:
        logger.warning("Corrupt inbox discovery cache entry for %s", owner)
        return None


async def _write_cached_inbox_discovery(
    owner: str,
    result: InboxDiscoveryResult,
    *,
    redis: AsyncKVClient | None = None,
) -> None:
    try:
        client = redis or await asyncio.wait_for(
            redis_client.get_redis_async(), timeout=REDIS_READ_TIMEOUT_S
        )
        await asyncio.wait_for(
            client.set(
                _cache_key(owner),
                result.model_dump_json(),
                ex=CACHE_TTL_SECONDS,
            ),
            timeout=REDIS_READ_TIMEOUT_S,
        )
    except Exception:
        logger.warning(
            "Failed to cache inbox discovery result for %s",
            owner,
            exc_info=True,
        )


async def _try_acquire_scan_lock(
    owner: str,
    provider: MailProvider,
    *,
    redis: AsyncKVClient | None = None,
) -> bool:
    try:
        client = redis or await asyncio.wait_for(
            redis_client.get_redis_async(), timeout=REDIS_READ_TIMEOUT_S
        )
        acquired = await asyncio.wait_for(
            client.set(_lock_key(owner, provider), "1", ex=LOCK_TTL_SECONDS, nx=True),
            timeout=REDIS_READ_TIMEOUT_S,
        )
        return bool(acquired)
    except Exception:
        # Fail open if Redis is unavailable; the scan itself is still bounded.
        return True


async def _release_scan_lock(
    owner: str,
    provider: MailProvider,
    *,
    redis: AsyncKVClient | None = None,
) -> None:
    try:
        client = redis or await asyncio.wait_for(
            redis_client.get_redis_async(), timeout=REDIS_READ_TIMEOUT_S
        )
        await asyncio.wait_for(
            client.delete(_lock_key(owner, provider)), timeout=REDIS_READ_TIMEOUT_S
        )
    except Exception:
        pass


async def _find_eligible_credential(
    user_id: str,
    provider: MailProvider,
    *,
    creds_manager: IntegrationCredentialsManager,
) -> OAuth2Credentials | None:
    """The first stored *provider* connection that can read mail: the one
    mailbox discovery scans for that provider."""
    provider_name = (
        ProviderName.GOOGLE if provider == "google" else ProviderName.MICROSOFT
    )
    stored = await creds_manager.store.get_creds_by_provider(user_id, provider_name)
    for cred in stored:
        if not isinstance(cred, OAuth2Credentials):
            continue
        if not credential_has_mail_read_scope(provider, cred.scopes):
            continue
        refreshed = await creds_manager.get(user_id, cred.id)
        if isinstance(refreshed, OAuth2Credentials) and credential_has_mail_read_scope(
            provider, refreshed.scopes
        ):
            return refreshed
    return None


def _track_discovery(
    user_id: str,
    result: InboxDiscoveryResult,
    *,
    trigger: str,
) -> None:
    """Send PostHog the scan's counts only.

    Which tools a mailbox shows is data read from Gmail or Outlook, so no
    tool name leaves for a third party; only how many were found.
    """
    if len(result.scanned_providers) >= 2:
        mail_provider = "both"
    elif result.scanned_providers:
        mail_provider = result.scanned_providers[0]
    else:
        return

    product_analytics.track(
        user_id,
        PostHogEvent.INBOX_TOOLS_DISCOVERED,
        {
            "mail_provider": mail_provider,
            "trigger": trigger,
            "detected_supported_count": len({t.slug for t in result.detected_tools}),
            "detected_native_count": len(set(result.native_provider_ids())),
            "detected_unsupported_count": len(
                {u.slug for u in result.unsupported_tools}
            ),
            "queries_run": result.stats.queries_run,
            "messages_inspected": result.stats.messages_inspected,
            "duration_ms": result.stats.duration_ms,
            "partial": result.stats.partial,
        },
    )


async def discover_inbox_tools(
    user_id: str,
    *,
    provider: MailProvider | None = None,
    trigger: str = "connect",
    force_refresh: bool = False,
    credentials: OAuth2Credentials | None = None,
    creds_manager: IntegrationCredentialsManager | None = None,
    redis: AsyncKVClient | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> InboxDiscoveryResult | None:
    """Scan eligible connected inbox(es), cache PII-free results, and track analytics.

    Scans one mailbox per provider: the first stored Google or Microsoft
    connection with mail-read scope, or the in-memory *credentials* for
    their provider (for example, a sign-in access token without a refresh
    token that cannot be persisted as a renewable connection). A second
    connection to the same provider is not scanned.

    Scans *provider*, or both providers when it is ``None``, skipping one
    already scanned in full unless *force_refresh*. A scan that was cut
    short keeps the tools it found, and its provider is scanned again on
    the next discovery. Merges smoothly with existing cached results from
    the other provider. Results are kept per person and organization, as the
    connections they come from are (`_results_owner`), and no scan runs
    while it can't be told where to keep them. Never raises.
    """
    if not user_id:
        return None
    # The scan belongs to the onboarding interview and shares its flag, so
    # switching the interview off stops it too; off while the flag can't be
    # read, as the interview is.
    try:
        enabled = await is_feature_enabled(
            Flag.ONBOARDING_INTERVIEW, user_id, default=False
        )
    except Exception:
        enabled = False
    if not enabled:
        return None

    owner = await _results_owner(user_id)
    if owner is None:
        return None
    cached = await _get_cached_inbox_discovery(
        owner, redis=redis, timeout_s=REDIS_READ_TIMEOUT_S
    )
    target_providers: list[MailProvider] = (
        [provider] if provider is not None else list(_ALL_MAIL_PROVIDERS)
    )
    if not force_refresh and cached is not None:
        missing: list[MailProvider] = [
            p for p in target_providers if not cached.scanned_in_full(p)
        ]
        if not missing:
            return cached
        target_providers = missing

    manager = creds_manager or _creds_manager
    scans: list[InboxDiscoveryResult] = []

    for mail_provider in target_providers:
        if not await _try_acquire_scan_lock(owner, mail_provider, redis=redis):
            continue
        try:
            cred: OAuth2Credentials | None
            if (
                credentials is not None
                and provider_key(credentials.provider) == mail_provider
                and credential_has_mail_read_scope(mail_provider, credentials.scopes)
            ):
                cred = credentials
            else:
                cred = await _find_eligible_credential(
                    user_id, mail_provider, creds_manager=manager
                )
            if cred is None:
                continue

            token = cred.access_token.get_secret_value()
            if mail_provider == "google":
                headers, stats = await scan_gmail_inbox(token, client=http_client)
            else:
                headers, stats = await scan_microsoft_inbox(token, client=http_client)

            if stats.partial and stats.messages_inspected == 0:
                logger.info(
                    "Skipping inbox discovery cache update after empty partial scan "
                    "(user=%s provider=%s)",
                    user_id,
                    mail_provider,
                )
                continue

            user_email = (
                cred.username if cred.username and "@" in cred.username else None
            )
            scans.append(
                classify_inbox_headers(
                    headers,
                    source=mail_provider,
                    user_email=user_email,
                    stats=stats,
                )
            )
        except Exception:
            logger.warning(
                "Inbox tool discovery failed for user=%s provider=%s",
                user_id,
                mail_provider,
                exc_info=True,
            )
        finally:
            await _release_scan_lock(owner, mail_provider, redis=redis)

    if not scans:
        return cached

    # Onto the entry as it stands now rather than as it stood before the
    # scans: the other provider's scan may have stored its result meanwhile.
    # When it cannot be read, that entry may be newer than the one read
    # before the scans, so nothing is written over it; this provider is
    # scanned again on its next connect.
    try:
        latest = await _read_cached_inbox_discovery(owner, redis=redis)
        is_cached = True
    except _CacheUnreadable:
        latest = cached
        is_cached = False
    merged = scans[0] if latest is None else latest.merge(scans[0])
    for scan_result in scans[1:]:
        merged = merged.merge(scan_result)
    if is_cached:
        await _write_cached_inbox_discovery(owner, merged, redis=redis)
    _track_discovery(user_id, merged, trigger=trigger)
    logger.info(
        "Inbox tool discovery %s (user=%s providers=%s trigger=%s "
        "supported=%d unsupported=%d messages=%d duration_ms=%d partial=%s)",
        "cached" if is_cached else "not cached, the cache could not be read",
        user_id,
        ",".join(merged.scanned_providers),
        trigger,
        len(merged.detected_tools),
        len(merged.unsupported_tools),
        merged.stats.messages_inspected,
        merged.stats.duration_ms,
        merged.stats.partial,
    )
    return merged


async def get_detected_tools(
    user_id: str,
    *,
    min_confidence: Confidence = "medium",
    redis: AsyncKVClient | None = None,
    timeout_s: float = REDIS_READ_TIMEOUT_S,
) -> tuple[InboxDiscoveryResult | None, list[DetectedTool]]:
    """Fast cached lookup of non-dismissed detected supported tools, in the
    organization this runs in."""
    if not user_id:
        return None, []
    owner = await _results_owner(user_id, timeout_s=timeout_s)
    if owner is None:
        return None, []
    result = await _get_cached_inbox_discovery(owner, redis=redis, timeout_s=timeout_s)
    if result is None:
        return None, []
    dismissed = await _read_dismissed_tool_slugs(
        owner, redis=redis, timeout_s=timeout_s
    )
    min_rank = 2 if min_confidence == "high" else 1
    out: list[DetectedTool] = []
    seen: set[str] = set()
    for tool in result.detected_tools:
        rank = 2 if tool.confidence == "high" else 1
        slug = tool.slug.strip().lower()
        if rank < min_rank or slug in dismissed or slug in seen:
            continue
        seen.add(slug)
        out.append(tool)
    return result, out


async def get_detected_tool_display_names(
    user_id: str,
    *,
    limit: int = 12,
    min_confidence: Confidence = "medium",
    redis: AsyncKVClient | None = None,
    timeout_s: float = REDIS_READ_TIMEOUT_S,
) -> list[str]:
    """Fast cached lookup of detected tool names for Otto's interview context."""
    _, tools = await get_detected_tools(
        user_id, min_confidence=min_confidence, redis=redis, timeout_s=timeout_s
    )
    seen: set[str] = set()
    out: list[str] = []
    for tool in tools:
        if len(out) >= limit:
            break
        if tool.display_name in seen:
            continue
        seen.add(tool.display_name)
        out.append(tool.display_name)
    return out


async def get_detected_native_tools(
    user_id: str,
    *,
    min_confidence: Confidence = "medium",
    redis: AsyncKVClient | None = None,
    timeout_s: float = REDIS_READ_TIMEOUT_S,
) -> list[DetectedTool]:
    """Fast cached lookup of detected natively-connectable tools."""
    _, tools = await get_detected_tools(
        user_id, min_confidence=min_confidence, redis=redis, timeout_s=timeout_s
    )
    out: list[DetectedTool] = []
    seen: set[str] = set()
    for tool in tools:
        if not tool.native_provider:
            continue
        if (
            tool.native_provider in ("google", "microsoft")
            or tool.native_provider in seen
        ):
            continue
        seen.add(tool.native_provider)
        out.append(tool)
    return out


def trigger_inbox_discovery_in_background(
    user_id: str,
    provider: str,
    *,
    scopes: Sequence[str] | None = None,
    trigger: str = "connect",
    credentials: OAuth2Credentials | None = None,
) -> asyncio.Task[None] | None:
    """Fire-and-forget inbox tool discovery after a Google or Microsoft connect.

    No-ops immediately for other providers or when *scopes* are supplied and do
    not include mail-read access. Never raises or blocks the caller.
    """
    key = provider_key(provider)
    if key not in ("google", "microsoft"):
        return None
    effective_scopes = (
        scopes
        if scopes is not None
        else (credentials.scopes if credentials is not None else None)
    )
    if effective_scopes is not None and not credential_has_mail_read_scope(
        key, effective_scopes
    ):
        return None

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None

    async def _run() -> None:
        try:
            await discover_inbox_tools(
                user_id,
                provider=key,  # type: ignore[arg-type]
                trigger=trigger,
                credentials=credentials,
            )
        except Exception:
            logger.warning(
                "Background inbox discovery crashed for user=%s provider=%s",
                user_id,
                key,
                exc_info=True,
            )

    # The task runs in a copy of this context, so the scan reads connections
    # and keeps what it finds in the organization this is called in.
    task = loop.create_task(_run())
    _active_scans.add(task)
    task.add_done_callback(_active_scans.discard)
    return task
