"""Integration credential lookup with per-process TTL cache.

Provides token retrieval for connected integrations so that copilot tools
(e.g. bash_exec) can inject auth tokens into the execution environment without
hitting the database on every command.

Cache semantics (handled automatically by TTLCache):
- Token found → cached for _TOKEN_CACHE_TTL (60 s).  Avoids repeated DB hits
  for users who have credentials and are running many bash commands.
- No credentials found → cached for _NULL_CACHE_TTL (60 s).  Avoids a DB hit
  on every E2B command for users who haven't connected an account yet, while
  still picking up a newly-connected account within one minute.

Both caches are bounded to _CACHE_MAX_SIZE entries; cachetools evicts the
least-recently-used entry when the limit is reached.

Multi-worker note: the cached values are per-process, but invalidation is not.
The API server and the copilot executor each hold their own copy of these
caches, so a write in one cannot evict the other's; a subscription to the Redis
creds-changed bus does.  See ``_ensure_cache_invalidation_listener``.

Cache rework: why GitHub needs more than the token caches
---------------------------------------------------------
A shell setup card (``connect_integration`` with ``for_shell``) can ask for
extra GitHub scopes, and a scope request can rank a different connected
account first than the one the chat would otherwise use.  The commit author
must then be the account whose token the command actually got, not whichever
account an earlier lookup happened to cache, so the GitHub author caches are
laid out around the token:

- Profiles, keyed ``(user_id, sha256(token))``: ``_gh_identity_cache`` for a
  profile reached through an account selection, ``_direct_profiles`` for one
  resolved from the exact token handed to a single command.  Two caches only so
  that a burst of direct commands cannot evict the profiles chats share.
- Links, keyed by the selection ``(user_id, scope, credential_id,
  allowed_ids)`` and pointing at a profile key: ``_gh_identity_accounts`` for
  chat selections, ``_grant_profiles`` for a credential granted to a box behind
  the swap proxy (``link_github_grant_profile``), again apart so grants cannot
  evict selections.  A link never restarts its profile's TTL.
- ``_gh_identity_null_cache``: a selection with no GitHub account, for 60 s.

Every profile cache is listed in ``_github_profile_caches`` and dropped
together by ``_drop_github_profiles``.

Epochs.  A lookup awaits the credential store, a token refresh or GitHub
itself, and an invalidation can arrive meanwhile.  Before that I/O a reader
takes the ``_identity_epochs`` marker of its ``(user_id, provider)`` pair; it
publishes its result only if the same marker is still there afterwards, and
invalidation pops the marker.  The markers live in a ``WeakValueDictionary``,
so a pair with no read in flight keeps nothing.  ``_identity_lock`` guards the
markers and the token caches and is never held across I/O; the profile caches
are each locked on their own and are scanned after it is released.
"""

import asyncio
import hashlib
import logging
import threading
from collections.abc import Collection, Mapping
from contextlib import asynccontextmanager
from typing import AsyncIterator, NamedTuple, cast
from weakref import WeakValueDictionary

import aiohttp
from cachetools import TTLCache

from backend.copilot.providers import SUPPORTED_PROVIDERS
from backend.data.db_accessors import experts_db
from backend.data.model import APIKeyCredentials, OAuth2Credentials, bare_token
from backend.data.redis_client import get_redis_async
from backend.integrations.credential_lease import CredentialLease
from backend.integrations.credential_scope import (
    acting_team_expert,
    credential_organization_id,
)
from backend.integrations.credentials_store import is_system_credential
from backend.integrations.creds_events import listen_creds_changed
from backend.integrations.creds_manager import (
    IntegrationCredentialsManager,
    register_creds_changed_hook,
)
from backend.integrations.expert_connections import (
    granted_now,
    one_look,
    turn_connections,
)
from backend.integrations.oauth.refresh_failure import CredentialsNeedReconnectError
from backend.integrations.providers import canonical_provider
from backend.util.request import Requests
from backend.util.retry import continuous_retry

logger = logging.getLogger(__name__)

# Derived from the single SUPPORTED_PROVIDERS registry for backward compat.
PROVIDER_ENV_VARS: dict[str, list[str]] = {
    slug: entry["env_vars"] for slug, entry in SUPPORTED_PROVIDERS.items()
}

_GRANT_KEY_PREFIX = "e2b:egress:grant:"
# As long as a paused box can keep a placeholder (E2B's paused-sandbox life).
_GRANT_TTL = 48 * 3600
# How long a box's list of everything it was given lasts after the box was last used:
# as long as the record of its egress pin (``e2b_network._PINNED_TTL``).
_GIVEN_TTL = 30 * 24 * 3600
# Add a grant, note it in the list of what the box was given, and arm both expiries
# in one script: a member added without its EXPIRE would leave the key with no TTL.
_GRANT_SCRIPT = (
    'redis.call("sadd", KEYS[1], ARGV[1]) '
    'redis.call("expire", KEYS[1], ARGV[2]) '
    'redis.call("sadd", KEYS[2], ARGV[1]) '
    'redis.call("expire", KEYS[2], ARGV[3]) '
    "return 1"
)
# Restart both clocks. The grants go into the list first: a grant is always in it, also
# one made by a backend that kept no list.
_RENEW_SCRIPT = (
    'redis.call("sunionstore", KEYS[2], KEYS[2], KEYS[1]) '
    'redis.call("expire", KEYS[1], ARGV[1]) '
    'redis.call("expire", KEYS[2], ARGV[2]) '
    "return 1"
)

# 60 s, not the original 300 s: the pub/sub invalidation below is best-effort
# (a Redis blip drops the message), so the TTL is the floor on how long a stale
# token can survive when it fails.  Five minutes was long enough for Otto
# to verify a re-authorization against the provider and report it as failed.
_TOKEN_CACHE_TTL = 60.0  # seconds — for found tokens
_NULL_CACHE_TTL = 60.0  # seconds — for "not connected" results
_CACHE_MAX_SIZE = 10_000


# Sentinel so ``pop`` keeps ``Cache.pop``'s "raise without a default" contract.
_MISSING = object()


class _LockedTTLCache(TTLCache):
    """TTLCache with a lock: the invalidation listener evicts entries from its
    own thread while copilot workers read them from theirs."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lock = threading.RLock()

    def __getitem__(self, key):
        with self._lock:
            return super().__getitem__(key)

    def __setitem__(self, key, value):
        with self._lock:
            super().__setitem__(key, value)

    def __delitem__(self, key):
        with self._lock:
            super().__delitem__(key)

    def __contains__(self, key):
        with self._lock:
            return super().__contains__(key)

    def pop(self, key, default=_MISSING):
        with self._lock:
            if default is _MISSING:
                return super().pop(key)
            return super().pop(key, default)

    def popitem(self):
        with self._lock:
            return super().popitem()

    def clear(self):
        with self._lock:
            super().clear()

    def pop_prefix(self, prefix: tuple) -> None:
        """Drop every entry whose key starts with *prefix*."""
        with self._lock:
            for key in [k for k in self.keys() if k[: len(prefix)] == prefix]:
                super().pop(key, None)


# (user_id, provider, organization_id, required_scopes, credential_id,
# allowed_ids) → token string.  The organization is the credential scope the
# lookup ran in: the same user has different connections in each of their
# organizations.  TTLCache handles expiry + eviction.
#
# A person's own only.  A team's expert's are looked up every time: a change to
# one is announced for the team that owns it, not for whoever chats, so nothing
# here would be evicted for it.
_CacheKey = tuple[
    str, str, str | None, frozenset[str], str | None, frozenset[str] | None
]
_token_cache: _LockedTTLCache = _LockedTTLCache(
    maxsize=_CACHE_MAX_SIZE, ttl=_TOKEN_CACHE_TTL
)
# Separate cache for "no credentials" results with a shorter TTL.
_null_cache: _LockedTTLCache = _LockedTTLCache(
    maxsize=_CACHE_MAX_SIZE, ttl=_NULL_CACHE_TTL
)
# Same keys as _token_cache: which stored credential the cached token is.  What
# a box behind the swap proxy is given instead of the token names it.
_credential_id_cache: _LockedTTLCache = _LockedTTLCache(
    maxsize=_CACHE_MAX_SIZE, ttl=_TOKEN_CACHE_TTL
)

# Store a single profile per (user, token digest), shared by direct and
# proxied commands. An account selection, keyed (user_id, scope,
# credential_id, allowed_ids), only points to that entry: a user with two
# GitHub accounts has two identities, and a chat that picked one must not be
# served the other's. A later selection of the same token must not restart the
# profile's ten-minute TTL.
_GH_IDENTITY_CACHE_TTL = 600.0  # 10 min — profile data rarely changes
_IdentityKey = tuple[str, str | None, str | None, frozenset[str] | None]
_gh_identity_accounts: _LockedTTLCache = _LockedTTLCache(
    maxsize=_CACHE_MAX_SIZE, ttl=_GH_IDENTITY_CACHE_TTL
)
# A burst of scoped grants must not evict ordinary chat selections.
_grant_profiles = _LockedTTLCache(maxsize=_CACHE_MAX_SIZE, ttl=_GH_IDENTITY_CACHE_TTL)
_gh_identity_cache: _LockedTTLCache = _LockedTTLCache(
    maxsize=_CACHE_MAX_SIZE, ttl=_GH_IDENTITY_CACHE_TTL
)
_gh_identity_null_cache: _LockedTTLCache = _LockedTTLCache(
    maxsize=_CACHE_MAX_SIZE, ttl=_NULL_CACHE_TTL
)


# The identity lookup below is a host-side call with the real token, so it goes
# through Requests' address checks and redirect rules like every other outbound
# call.  One attempt: a missing identity only costs commit attribution, and the
# command waits on it.
_GITHUB_API = Requests(raise_for_status=False, retry_max_attempts=1)


# Invalidation can run on the subscription thread while a credential or
# profile request is awaiting I/O. A missing or replaced marker makes that
# in-flight result ineligible for caching. Never hold this lock across I/O.
_identity_lock = threading.RLock()


class _Lookup:
    """Held strongly only while one or more reads for this pair are in flight."""


_identity_epochs: WeakValueDictionary[tuple[str, str], _Lookup] = WeakValueDictionary()
_direct_profiles = _LockedTTLCache(maxsize=_CACHE_MAX_SIZE, ttl=_GH_IDENTITY_CACHE_TTL)


def _identity_epoch(user_id: str, provider: str = "github") -> _Lookup:
    with _identity_lock:
        return _identity_epochs.setdefault((user_id, provider), _Lookup())


def _cached_profile(key: tuple[str, bytes]) -> dict[str, str] | None:
    return _gh_identity_cache.get(key) or _direct_profiles.get(key)


def _github_profile_caches() -> tuple[_LockedTTLCache, ...]:
    """Every cache of GitHub authors and their links, each keyed by user first."""
    return (
        _direct_profiles,
        _gh_identity_accounts,
        _grant_profiles,
        _gh_identity_cache,
        _gh_identity_null_cache,
    )


def _drop_github_profiles(user_id: str | None = None) -> None:
    """Drop *user_id*'s cached GitHub authors and links, or everyone's.

    Not under ``_identity_lock``: run after the epoch is replaced, so no
    in-flight lookup can publish into these caches again for the old state.
    """
    for cache in _github_profile_caches():
        if user_id is None:
            cache.clear()
        else:
            cache.pop_prefix((user_id,))


def invalidate_user_provider_cache(user_id: str, provider: str) -> None:
    """Remove the cached entry for *user_id*/*provider* from both caches.

    Call this after storing new credentials so that the next
    ``get_provider_token()`` call performs a fresh DB lookup instead of
    serving a stale TTL-cached result.

    For GitHub specifically, also clears the git-identity caches so that
    ``get_github_user_git_identity()`` re-fetches the user's profile on
    the next call instead of serving stale identity data.
    """
    # Change events pass the provider as stored; cache keys use the canonical one.
    provider = canonical_provider(provider)
    # Every scope-specific entry for this pair is stale too.  Only the epoch and
    # the token entries are dropped under the lock every token read takes; once
    # the epoch is gone no in-flight lookup can publish a profile, so the longer
    # profile scans run without blocking those reads.
    with _identity_lock:
        _identity_epochs.pop((user_id, provider), None)
        _token_cache.pop_prefix((user_id, provider))
        _null_cache.pop_prefix((user_id, provider))
        _credential_id_cache.pop_prefix((user_id, provider))
    if provider == "github":
        _drop_github_profiles(user_id)


# Same-process writes (a token refresh performed by this process) invalidate
# through the hook, without a Redis round trip.  Writes in other processes
# arrive over the bus instead.
try:
    register_creds_changed_hook(invalidate_user_provider_cache)
except RuntimeError:
    # Hook already registered (e.g. module re-import in tests).
    pass

# Module-level singleton to avoid re-instantiating IntegrationCredentialsManager
# on every cache-miss call to get_provider_token().  The person's own.
_manager = IntegrationCredentialsManager()


def _cache_key(
    user_id: str,
    provider: str,
    required: frozenset[str],
    credential_id: str | None,
    allowed_ids: frozenset[str] | None,
) -> _CacheKey:
    return (
        user_id,
        provider,
        credential_organization_id(),
        required,
        credential_id,
        allowed_ids,
    )


def _scope() -> str | None:
    """Whose GitHub profile a cached one is: the person's own accounts' in this
    organization, or the team's expert's."""
    actor = acting_team_expert()
    return f"team-expert:{actor.expert_id}" if actor else credential_organization_id()


async def expert_allowed_ids(
    user_id: str, expert_id: str | None
) -> frozenset[str] | None:
    """The ``allowed_ids`` for a sandbox or run acting as *expert_id*: the
    credentials granted to it.  ``None`` (no narrowing) outside an expert."""
    if expert_id is None:
        return None
    if (actor := acting_team_expert()) and actor.expert_id == expert_id:
        given = await turn_connections().store.get_all_creds(user_id)
        return frozenset(c.id for c in given if not is_system_credential(c.id))
    return frozenset(
        await experts_db().expert_allowed_credential_ids(user_id, expert_id)
    )


async def _still_allowed(
    allowed_ids: frozenset[str] | None, strict: bool, provider: str
) -> frozenset[str] | None:
    """For a team's expert, what it has now of *allowed_ids*, to check what was
    read or cached before. As given for everyone else."""
    actor = acting_team_expert()
    if actor is None:
        return allowed_ids
    try:
        has = await granted_now(actor)
    except Exception as e:
        logger.warning("Failed to read a team expert's connections", exc_info=True)
        if strict:
            raise ProviderTokenUnavailable(provider) from e
        return frozenset()
    return has if allowed_ids is None else has & allowed_ids


class ProviderTokenUnavailable(Exception):
    """The token could not be looked up or refreshed: unknown, not absent."""


async def get_provider_token(
    user_id: str,
    provider: str,
    required_scopes: frozenset[str] = frozenset(),
    credential_id: str | None = None,
    *,
    allowed_ids: frozenset[str] | None,
    strict: bool = False,
    lock: bool = False,
) -> str | None:
    """Return the user's access token for *provider*, or ``None`` if not connected.

    OAuth2 tokens are preferred (refreshed if needed); API keys are the fallback.
    Among several OAuth2 credentials, one granting every scope in
    *required_scopes* wins: that is the credential the connect card shows as
    connected, so injecting any other would send the model back to a card that
    already says "Connected".
    *credential_id* is the credential the user picked for this provider in the
    chat; when it is still stored, it is the only candidate.
    *allowed_ids* narrows the candidates to the credentials an expert was
    granted (``expert_allowed_ids``); system credentials are never filtered.
    It has no default, so every caller decides: ``None`` outside an expert.
    Both found tokens and "not connected" results are cached for 60 s, and a
    credential write in any process evicts the entry before that lapses. Nothing
    is cached for a team's expert.
    With *strict*, a failed credential read or a failed refresh with no other
    token to fall back to raises ``ProviderTokenUnavailable`` instead of
    returning ``None``: for a caller to whom "not connected" means something
    (the swap proxy scrubs against it), a failure must not look like one.
    *lock* takes the credentials manager's lock around an OAuth refresh, so two
    concurrent callers cannot both spend a single-use refresh token; only for
    a process whose callers share one event loop (see ``refresh_if_needed``).
    """
    _ensure_cache_invalidation_listener()
    cache_key = _cache_key(
        user_id, provider, required_scopes, credential_id, allowed_ids
    )
    # Nothing is cached for a team's expert.
    cached = acting_team_expert() is None

    # A refresh can produce both a local hook and a delayed Redis event.
    # Allow a fresh read after each. Under continuous changes fail closed.
    # Never publish a stale token, credential ID, or negative result.
    for _ in range(3):
        with _identity_lock:
            if cached and cache_key in _null_cache:
                return None
            if cached and (token := _token_cache.get(cache_key)):
                return token
            epoch = _identity_epoch(user_id, provider)
        try:
            found = await _find_token(
                user_id, provider, required_scopes, credential_id, allowed_ids, lock
            )
        except ProviderTokenUnavailable:
            # Not cached as "not connected": the next call should look again
            # instead of being blocked for 60 s.
            if strict:
                raise
            if cached:
                with _identity_lock:
                    if _identity_epochs.get((user_id, provider)) is not epoch:
                        continue
            return None
        if not cached:
            return found.token if found else None
        with _identity_lock:
            if _identity_epochs.get((user_id, provider)) is not epoch:
                continue
            if found:
                _token_cache[cache_key] = found.token
                _credential_id_cache[cache_key] = found.credential_id
                return found.token
            _null_cache[cache_key] = True
            return None
    if strict:
        raise ProviderTokenUnavailable(provider)
    return None


class _FoundToken(NamedTuple):
    token: str
    credential_id: str


async def _find_token(
    user_id: str,
    provider: str,
    required_scopes: frozenset[str],
    credential_id: str | None,
    allowed_ids: frozenset[str] | None,
    lock: bool = False,
) -> _FoundToken | None:
    """``get_provider_token``'s choice, looked up now, and which credential it is.

    Raises:
        ProviderTokenUnavailable: a read or a refresh failed and nothing else
            serves.
    """
    manager = turn_connections(_manager)
    try:
        creds_list = await manager.store.get_creds_by_provider(user_id, provider)
    except Exception as e:
        logger.warning(
            "Failed to fetch %s credentials for user %s",
            provider,
            user_id,
            exc_info=True,
        )
        raise ProviderTokenUnavailable(provider) from e

    if credential_id is not None:
        # The user picked this one. If it is gone, that is "not connected",
        # never a reason to hand the sandbox another account's token.
        creds_list = [c for c in creds_list if c.id == credential_id]
    if allowed_ids is not None:
        # Before ranking, so a granted credential is not hidden behind an
        # ungranted one that ranks higher.
        creds_list = [
            c for c in creds_list if c.id in allowed_ids or is_system_credential(c.id)
        ]

    # Pass 1: prefer OAuth2 (carry scope info, refreshable via token endpoint).
    # Credentials covering the requested scopes come first, then ones with
    # "repo" (full git access, where a public-data-only token lacks push/pull).
    # The sort is stable, so ties keep their stored order, as the card does.
    # Rotating providers still lock and reload when lock=False needs a refresh.
    def rank(creds: OAuth2Credentials) -> tuple[int, int]:
        granted = set(creds.scopes or [])
        return (
            0 if required_scopes <= granted else 1,
            0 if "repo" in granted else 1,
        )

    oauth2_creds = sorted(
        [cast(OAuth2Credentials, c) for c in creds_list if c.type == "oauth2"],
        key=rank,
    )
    refresh_failed = False
    for creds in oauth2_creds:
        if creds.type == "oauth2":
            try:
                fresh = await manager.refresh_if_needed(user_id, creds, lock=lock)
                token = bare_token(fresh)
            except CredentialsNeedReconnectError:
                # Already reported when the provider refused it; the dead
                # refresh token is not replayed, the user has to reconnect.
                logger.info(
                    "%s credential #%s needs reconnect; not injecting it",
                    provider,
                    creds.id,
                )
                refresh_failed = True
                continue
            except Exception:
                logger.warning(
                    "Failed to refresh %s OAuth token for user %s; "
                    "discarding stale token to force re-auth",
                    provider,
                    user_id,
                    exc_info=True,
                )
                # Do NOT fall back to the stale token — it is likely expired
                # or revoked.  Returning None forces the caller to re-auth,
                # preventing the LLM from receiving a non-functional token.
                refresh_failed = True
                continue
            if token:
                return _FoundToken(token, creds.id)

    if refresh_failed:
        # The refresh can have waited long enough for a team's expert to lose the
        # API key read before it.
        still = await _still_allowed(
            frozenset(c.id for c in creds_list), True, provider
        )
        creds_list = [
            c
            for c in creds_list
            if still is None or c.id in still or is_system_credential(c.id)
        ]

    # Pass 2: fall back to an API key that hasn't expired (no refresh needed).
    for creds in creds_list:
        if creds.type == "api_key":
            api_key_creds = cast(APIKeyCredentials, creds)
            if api_key_creds.is_expired():
                continue
            if token := bare_token(api_key_creds):
                return _FoundToken(token, creds.id)

    # A credential whose refresh failed (a transient network error, an event-loop
    # mismatch) is unknown, not "not connected".
    if refresh_failed:
        raise ProviderTokenUnavailable(provider)
    return None


def _ensure_cache_invalidation_listener() -> None:
    """Subscribe this process to credential changes, once.

    Started from the cache read path so that every process holding a cache
    subscribes, and only those do — the in-process hook covers a write served
    by this process, and this covers the ones served elsewhere.
    """
    global _listener_thread
    with _listener_start_lock:
        if _listener_thread is not None:
            return
        _listener_thread = threading.Thread(
            target=lambda: asyncio.run(_consume_creds_changed_events()),
            name="creds-cache-invalidation",
            daemon=True,
        )
        _listener_thread.start()


@continuous_retry(retry_delay=5.0)
async def _consume_creds_changed_events() -> None:
    async for event in listen_creds_changed():
        if event is None:
            # Pub/sub keeps no history: a change published while this process
            # wasn't subscribed is gone, so nothing cached can be trusted.
            _invalidate_all_provider_caches()
        else:
            invalidate_user_provider_cache(event.user_id, event.provider)
    raise RuntimeError("creds-changed subscription ended; resubscribing")


def _invalidate_all_provider_caches() -> None:
    with _identity_lock:
        for cache in (
            _token_cache,
            _null_cache,
            _credential_id_cache,
            _identity_epochs,
        ):
            cache.clear()
    _drop_github_profiles()


_listener_start_lock = threading.Lock()
_listener_thread: threading.Thread | None = None


async def get_provider_credential_id(
    user_id: str,
    provider: str,
    required_scopes: frozenset[str] = frozenset(),
    credential_id: str | None = None,
    *,
    allowed_ids: frozenset[str] | None,
) -> str | None:
    """The id of the stored credential ``get_provider_token`` picks with the
    same arguments, or ``None`` if it finds none: the same choice, named
    instead of handed over."""
    if acting_team_expert() is not None:
        try:
            found = await _find_token(
                user_id, provider, required_scopes, credential_id, allowed_ids
            )
        except ProviderTokenUnavailable:
            return None
        return found.credential_id if found else None
    cache_key = _cache_key(
        user_id, provider, required_scopes, credential_id, allowed_ids
    )
    for _ in range(2):
        token = await get_provider_token(
            user_id, provider, required_scopes, credential_id, allowed_ids=allowed_ids
        )
        if not token:
            return None
        with _identity_lock:
            # A concurrent lookup can change the winning credential between
            # the await and this read, even without an invalidation event.
            if _token_cache.get(cache_key) != token:
                continue
            picked = _credential_id_cache.get(cache_key)
            if not picked:
                # The caches evict separately. Resolve the pair together.
                _token_cache.pop(cache_key, None)
                continue
            return picked
    return None


def link_github_grant_profile(
    user_id: str,
    granted_id: str,
    required_scopes: frozenset[str] = frozenset(),
    credential_id: str | None = None,
    *,
    allowed_ids: frozenset[str] | None,
) -> None:
    """Let ``get_github_user_git_identity(user_id, granted_id, ...)`` reuse the
    author already cached for the token behind *granted_id*.

    *granted_id* is what ``placeholder_grants`` chose for GitHub with the same
    *required_scopes*, *credential_id* and *allowed_ids*, and was granted to a
    box behind the swap proxy.  The link is made only while that choice is
    still cached for the same token and its author is cached too, so it never
    points at another account's author, and it makes no lookup of its own.
    Nothing for a team's expert, whose tokens are never cached.
    """
    if acting_team_expert() is not None:
        return
    cache_key = _cache_key(
        user_id, "github", required_scopes, credential_id, allowed_ids
    )
    with _identity_lock:
        token = _token_cache.get(cache_key)
        if not token or _credential_id_cache.get(cache_key) != granted_id:
            return
        profile = _profile_key(user_id, token)
        if not _cached_profile(profile):
            return
        selection = (user_id, _scope(), granted_id, allowed_ids)
        _gh_identity_null_cache.pop(selection, None)
        _grant_profiles[selection] = profile


def swap_placeholder(provider: str, credential_id: str) -> str:
    """What a box whose egress goes through the credential swap proxy holds
    instead of *provider*'s token: ``hsurr:<provider>:<credential id>``.

    The proxy puts that credential's value in on the way out, in the
    ``Authorization`` header of a request to one of the provider's hosts, and
    only if the credential was granted to that box (``grant_to_box``).
    Anywhere else it is an inert string: printed, sent elsewhere or copied off
    the box, it authenticates nothing.
    """
    return f"hsurr:{provider}:{credential_id}"


# ``git`` does not read GH_TOKEN; ``gh`` does.  This helper, set through git's
# environment-variable config rather than a file in the box, answers git's
# credential request for github.com and gist.github.com with GH_TOKEN, so a
# push over HTTPS sends it as HTTP Basic, which the proxy swaps.  It only ever
# sees the placeholder.
_GITHUB_CREDENTIAL_HELPER = (
    '!f() { test "$1" = get || return 0; '
    'echo username=x-access-token; echo "password=$GH_TOKEN"; }; f'
)


def git_credential_helper_env() -> dict[str, str]:
    """Git config, as environment variables, that answers git's credential
    request for github.com and gist.github.com with ``$GH_TOKEN``."""
    hosts = ("github.com", "gist.github.com")
    env = {"GIT_CONFIG_COUNT": str(len(hosts))}
    for i, host in enumerate(hosts):
        env[f"GIT_CONFIG_KEY_{i}"] = f"credential.https://{host}.helper"
        env[f"GIT_CONFIG_VALUE_{i}"] = _GITHUB_CREDENTIAL_HELPER
    return env


async def placeholder_grants(
    user_id: str,
    required_scopes: Mapping[str, frozenset[str]] | None = None,
    selected: Mapping[str, str] | None = None,
    providers: Collection[str] | None = None,
    *,
    allowed_ids: frozenset[str] | None,
) -> dict[str, str]:
    """Provider to credential id: for each provider, the credential
    ``get_integration_env_vars`` would have injected with the same arguments
    (the chat's pick, else the best match for the requested scopes).  A
    provider with none (not connected, the pick deleted or not granted, a
    failed refresh) is left out, and so is one outside the run's ceiling
    *providers* (``None``: every provider)."""
    grants: dict[str, str] = {}
    with one_look():
        for provider, _ in _permitted(providers):
            scopes = (required_scopes or {}).get(provider, frozenset())
            credential_id = await get_provider_credential_id(
                user_id,
                provider,
                scopes,
                (selected or {}).get(provider),
                allowed_ids=allowed_ids,
            )
            if credential_id:
                grants[provider] = credential_id
    return grants


def placeholder_env(grants: Mapping[str, str]) -> dict[str, str]:
    """The variables for a box behind the swap proxy: each granted provider's
    placeholder, and every other provider's variables set empty.

    Empty rather than absent: a command's variables are laid over the box's
    own, so an absent one would fall back to what the box was created with,
    and a command whose chat has no usable credential would quietly act as
    another account instead of failing as it does without the proxy.  For the
    same reason git's helper is switched off (``GIT_CONFIG_COUNT=0``) when
    GitHub has no placeholder.
    """
    env: dict[str, str] = {}
    for provider, var_names in PROVIDER_ENV_VARS.items():
        credential_id = grants.get(provider)
        value = swap_placeholder(provider, credential_id) if credential_id else ""
        for var in var_names:
            env[var] = value
    if env.get("GH_TOKEN"):
        env.update(git_credential_helper_env())
    else:
        env["GIT_CONFIG_COUNT"] = "0"
    return env


def _grant_key(sandbox_id: str, provider: str) -> str:
    return f"{_GRANT_KEY_PREFIX}{sandbox_id}:{provider}"


def _given_key(sandbox_id: str, provider: str) -> str:
    # The braces put it in its grant key's slot, as one script writes both.
    return f"{{{_grant_key(sandbox_id, provider)}}}:given"


async def grant_to_box(sandbox_id: str, grants: Mapping[str, str]) -> None:
    """Record that *sandbox_id* was handed these credentials' placeholders.

    The swap service resolves a placeholder only for a credential granted to
    the box asking (``swap_credentials.resolve_swap_credential``), so a box
    can use the accounts its chats were given and no other of the user's,
    whatever id it types.  A grant outlives the command that made it (a
    process it started may still hold the placeholder) and lasts as long as a
    paused box can; every reconnect that runs work renews it
    (``renew_box_grants``), so a box paused longer keeps its own.

    The grant says what may go into the box's requests.  Beside it, the id goes on
    the list of everything the box was given (``given_to_box``), which says what is
    removed from the answers it gets.  Neither is cleared when a connection is
    disconnected or taken away: the lookup gives no token for it then, and the list
    is how its last one is still recognised.
    """
    if not grants:
        return
    redis = await get_redis_async()
    for provider, credential_id in grants.items():
        await redis.eval(
            _GRANT_SCRIPT,
            2,
            _grant_key(sandbox_id, provider),
            _given_key(sandbox_id, provider),
            credential_id,
            _GRANT_TTL,
            _GIVEN_TTL,
        )


async def grant_scoped_github_to_box(
    sandbox_id: str, credential_id: str
) -> bool | None:
    """Allow a scope hint to make the first grant or renew an existing one.

    Reused boxes may still have processes using older placeholders. Only an
    explicit account pick may add another account based on requested scopes.
    Check and add atomically so simultaneous first grants cannot both win.
    False means a different account needs consent. None means retry later.
    """
    script = (
        'if redis.call("exists", KEYS[1]) == 1 and '
        'redis.call("sismember", KEYS[1], ARGV[1]) == 0 then return 0 end '
        + _GRANT_SCRIPT
    )
    try:
        redis = await get_redis_async()
        return bool(
            await redis.eval(
                script,
                2,
                _grant_key(sandbox_id, "github"),
                _given_key(sandbox_id, "github"),
                credential_id,
                _GRANT_TTL,
                _GIVEN_TTL,
            )
        )
    except Exception:
        logger.warning("Could not verify the sandbox GitHub grant")
        return None


async def renew_box_grants(sandbox_id: str) -> None:
    """Restart the clock on everything granted to *sandbox_id*, and on the list of
    what it was given (see ``grant_to_box``): for a box reconnected after a long
    pause."""
    redis = await get_redis_async()
    for provider in PROVIDER_ENV_VARS:
        await redis.eval(
            _RENEW_SCRIPT,
            2,
            _grant_key(sandbox_id, provider),
            _given_key(sandbox_id, provider),
            _GRANT_TTL,
            _GIVEN_TTL,
        )


async def granted_to_box(sandbox_id: str, provider: str) -> set[str]:
    """The credential ids of *provider* granted to *sandbox_id*: what may go into
    its requests."""
    return await _members(_grant_key(sandbox_id, provider))


async def given_to_box(sandbox_id: str, provider: str) -> set[str]:
    """Every credential id of *provider* *sandbox_id* was given in the last 30 days it
    was used, still granted or not: what is removed from the answers it gets, never
    a reason to put one into a request."""
    return await _members(_given_key(sandbox_id, provider))


async def _members(key: str) -> set[str]:
    redis = await get_redis_async()
    members = await redis.smembers(key)
    return {m.decode() if isinstance(m, bytes) else m for m in members}


def _permitted(providers: Collection[str] | None) -> list[tuple[str, list[str]]]:
    """``PROVIDER_ENV_VARS`` items within the ceiling *providers* (all: None)."""
    return [
        (provider, var_names)
        for provider, var_names in PROVIDER_ENV_VARS.items()
        if providers is None or provider in providers
    ]


async def get_integration_env_vars(
    user_id: str,
    required_scopes: Mapping[str, frozenset[str]] | None = None,
    selected: Mapping[str, str] | None = None,
    providers: Collection[str] | None = None,
    *,
    allowed_ids: frozenset[str] | None,
) -> dict[str, str]:
    """Return env vars for all providers the user has connected.

    Iterates :data:`PROVIDER_ENV_VARS`, fetches each token, and builds a flat
    ``{env_var: token}`` dict ready to pass to a subprocess or E2B sandbox.
    Only providers with a stored credential contribute entries.
    *required_scopes* maps a provider to the scopes its token should carry, and
    *selected* to the credential the user picked for it in this chat.
    *providers*, when given, is the run's ceiling: a provider outside it gets
    no variable.  *allowed_ids* is an expert's grants (``get_provider_token``).
    """
    env: dict[str, str] = {}
    for provider, var_names in _permitted(providers):
        scopes = (required_scopes or {}).get(provider, frozenset())
        token = await get_provider_token(
            user_id,
            provider,
            scopes,
            (selected or {}).get(provider),
            allowed_ids=allowed_ids,
        )
        if token:
            for var in var_names:
                env[var] = token
    return env


async def connections_kept_from_the_shell(behind_proxy: bool) -> list[str]:
    """The services a team's expert is connected to that its shell gets nothing
    for, because its box isn't behind the swap proxy, which would keep the key out
    of it. Empty for everyone else."""
    actor = acting_team_expert()
    if actor is None or behind_proxy:
        return []
    usable = await turn_connections().store.get_all_creds(actor.user_id)
    providers = {
        canonical_provider(c.provider) for c in usable if not is_system_credential(c.id)
    }
    return [
        entry["name"]
        for slug, entry in SUPPORTED_PROVIDERS.items()
        if slug in providers
    ]


@asynccontextmanager
async def leased_integration_env_vars(
    user_id: str,
    lease_sink: list[CredentialLease] | None = None,
    required_scopes: Mapping[str, frozenset[str]] | None = None,
    selected: Mapping[str, str] | None = None,
    providers: Collection[str] | None = None,
    *,
    allowed_ids: frozenset[str] | None,
) -> AsyncIterator[dict[str, str]]:
    """``get_integration_env_vars``, with each injected credential held under
    a lease for as long as the context is open.

    The same candidates as ``get_integration_env_vars``: the chat's pick when
    there is one, only an expert's grants (*allowed_ids*, system credentials
    never filtered), and no provider outside the run's ceiling *providers*.

    Nothing for a team's expert: these are the real tokens, and whoever chats
    with it could have it print one. Behind the swap proxy its shell gets
    placeholders instead (`placeholder_grants`); without it, no connection.
    """
    if acting_team_expert() is not None:
        yield {}
        return
    leases = []
    env: dict[str, str] = {}
    try:
        for provider, var_names in _permitted(providers):
            credentials = await _manager.store.get_creds_by_provider(user_id, provider)
            selected_id = (selected or {}).get(provider)
            if selected_id is not None:
                credentials = [c for c in credentials if c.id == selected_id]
            if allowed_ids is not None:
                credentials = [
                    c
                    for c in credentials
                    if c.id in allowed_ids or is_system_credential(c.id)
                ]
            scopes = (required_scopes or {}).get(provider, frozenset())
            candidates = sorted(
                credentials,
                key=lambda item: (
                    item.type != "oauth2",
                    (
                        0
                        if item.type == "oauth2"
                        and scopes <= set(cast(OAuth2Credentials, item).scopes or [])
                        else 1
                    ),
                    (
                        0
                        if item.type == "oauth2"
                        and "repo" in (cast(OAuth2Credentials, item).scopes or [])
                        else 1
                    ),
                ),
            )
            lease = None
            for candidate in candidates:
                try:
                    lease = await _manager.acquire_lease(user_id, candidate.id)
                    break
                except ValueError:
                    continue
            if lease is None:
                continue
            leases.append(lease)
            if lease_sink is not None:
                lease_sink.append(lease)
            leased = lease.credentials
            if leased.type == "oauth2":
                token = cast(OAuth2Credentials, leased).access_token.get_secret_value()
            elif leased.type == "api_key":
                token = cast(APIKeyCredentials, leased).api_key.get_secret_value()
            else:
                continue
            for var_name in var_names:
                env[var_name] = token
        yield env
    finally:
        for lease in reversed(leases):
            await lease.release()


# ---------------------------------------------------------------------------
# GitHub user identity (for git committer env vars)
# ---------------------------------------------------------------------------


async def get_github_user_git_identity(
    user_id: str,
    credential_id: str | None = None,
    *,
    allowed_ids: frozenset[str] | None,
    access_token: str | None = None,
) -> dict[str, str] | None:
    """Fetch the GitHub user's name and email for git committer env vars.

    Uses the ``/user`` GitHub API endpoint with the user's stored token.
    Returns a dict with ``GIT_AUTHOR_NAME``, ``GIT_AUTHOR_EMAIL``,
    ``GIT_COMMITTER_NAME``, and ``GIT_COMMITTER_EMAIL`` if the user has a
    connected GitHub account.  Returns ``None`` otherwise.

    *credential_id* is the GitHub account the user picked in this chat, and
    *allowed_ids* an expert's grants, so the identity matches the token the
    sandbox was given.  With *access_token*, the exact token a command was
    handed, the author is that token's and *credential_id* is not looked up.

    Results are cached for 10 minutes; "not connected" results are cached for
    60 s (same as null-token cache).
    """
    with _identity_lock:
        epoch = _identity_epoch(user_id)
    if access_token:
        # The exact token this command was given: its own profile, never
        # another selection's.
        return await _profile_for_command(user_id, access_token, epoch, None)
    allowed_ids = await _still_allowed(allowed_ids, False, "github")
    key: _IdentityKey = (
        user_id,
        _scope(),
        credential_id,
        allowed_ids,
    )
    with _identity_lock:
        if key in _gh_identity_null_cache:
            return None
        profile_key = _grant_profiles.get(key) or _gh_identity_accounts.get(key)
        if profile_key is not None and (cached := _cached_profile(profile_key)):
            return cached

    try:
        token = await get_provider_token(
            user_id,
            "github",
            frozenset(),
            credential_id,
            allowed_ids=allowed_ids,
            strict=True,
        )
    except ProviderTokenUnavailable:
        # A failed read says nothing about whether an account is connected.
        return None
    with _identity_lock:
        if _identity_epochs.get((user_id, "github")) is not epoch:
            # Only accept a result revalidated and published after the change.
            cache_key = _cache_key(
                user_id, "github", frozenset(), credential_id, allowed_ids
            )
            if not token or _token_cache.get(cache_key) != token:
                return None
            epoch = _identity_epoch(user_id)
        if not token:
            _gh_identity_null_cache[key] = True
            return None

    return await _profile_for_command(user_id, token, epoch, key)


def _profile_key(user_id: str, token: str) -> tuple[str, bytes]:
    return user_id, hashlib.sha256(token.encode()).digest()


async def _profile_for_command(
    user_id: str, token: str, epoch: object, selection: _IdentityKey | None
) -> dict[str, str] | None:
    key = _profile_key(user_id, token)
    with _identity_lock:
        if _identity_epochs.get((user_id, "github")) is not epoch:
            return None
        if cached := _cached_profile(key):
            if selection is not None:
                _gh_identity_accounts[selection] = key
            return cached

    identity = await _fetch_github_identity(user_id, token)
    with _identity_lock:
        if _identity_epochs.get((user_id, "github")) is not epoch:
            return None
        # Another request can have published a profile while we waited.
        # A late response must not overwrite it or restart its TTL.
        if cached := _cached_profile(key):
            if selection is not None:
                _gh_identity_accounts[selection] = key
            return cached
        if identity:
            # Direct scoped commands have their own capacity. A shared hit
            # above never extends an existing profile's expiration time.
            if selection is None:
                _direct_profiles[key] = identity
            else:
                _gh_identity_cache[key] = identity
                _gh_identity_accounts[selection] = key
    return identity


async def _fetch_github_identity(user_id: str, token: str) -> dict[str, str] | None:
    try:
        response = await _GITHUB_API.get(
            "https://api.github.com/user",
            headers={
                "Authorization": f"token {token}",
                "Accept": "application/vnd.github+json",
            },
            timeout=aiohttp.ClientTimeout(total=5),
        )
        if response.status != 200:
            logger.warning(
                "[git-identity] GitHub /user returned %s for user %s",
                response.status,
                user_id,
            )
            return None
        data = response.json()
    except Exception as exc:
        logger.warning(
            "[git-identity] Failed to fetch GitHub profile for user %s: %s",
            user_id,
            exc,
        )
        return None

    name = data.get("name") or data.get("login") or "AutoGPT User"
    # GitHub may return email=null if the user has set their email to private.
    # Fall back to the noreply address GitHub generates for every account.
    email = data.get("email")
    if not email:
        gh_id = data.get("id", "")
        login = data.get("login", "user")
        email = f"{gh_id}+{login}@users.noreply.github.com"

    identity = {
        "GIT_AUTHOR_NAME": name,
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": name,
        "GIT_COMMITTER_EMAIL": email,
    }
    return identity
