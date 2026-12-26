"""Tests for integration_creds — TTL cache and token lookup paths."""

import asyncio
import contextlib
import shutil
import subprocess
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.copilot.integration_creds import (
    _NULL_CACHE_TTL,
    _TOKEN_CACHE_TTL,
    PROVIDER_ENV_VARS,
    ProviderTokenUnavailable,
    _consume_creds_changed_events,
    _credential_id_cache,
    _direct_profiles,
    _gh_identity_accounts,
    _gh_identity_cache,
    _gh_identity_null_cache,
    _grant_profiles,
    _identity_epochs,
    _LockedTTLCache,
    _null_cache,
    _profile_key,
    _token_cache,
    expert_allowed_ids,
    get_github_user_git_identity,
    get_integration_env_vars,
    get_provider_credential_id,
    get_provider_token,
    git_credential_helper_env,
    invalidate_user_provider_cache,
    link_github_grant_profile,
    placeholder_env,
    placeholder_grants,
    swap_placeholder,
)
from backend.data.model import APIKeyCredentials, OAuth2Credentials
from backend.integrations.credential_scope import credential_scope
from backend.integrations.credentials_store import IntegrationCredentialsStore
from backend.integrations.creds_events import CredentialsChangedEvent
from backend.integrations.creds_manager import (
    IntegrationCredentialsManager,
    register_creds_changed_hook,
    unregister_creds_changed_hook,
)
from backend.util.cache import clear_thread_cache

_USER = "user-integration-creds-test"
_PROVIDER = "github"


def _make_api_key_creds(key: str = "test-api-key") -> APIKeyCredentials:
    return APIKeyCredentials(
        id="creds-api-key",
        provider=_PROVIDER,
        api_key=SecretStr(key),
        title="Test API Key",
        expires_at=None,
    )


def _make_oauth2_creds(token: str = "test-oauth-token") -> OAuth2Credentials:
    return OAuth2Credentials(
        id="creds-oauth2",
        provider=_PROVIDER,
        title="Test OAuth",
        access_token=SecretStr(token),
        refresh_token=SecretStr("test-refresh"),
        access_token_expires_at=None,
        refresh_token_expires_at=None,
        scopes=[],
    )


@pytest.fixture(autouse=True)
def no_listener_thread():
    """Keep the lazy subscription from spawning a Redis-connecting thread."""
    with patch("backend.copilot.integration_creds._ensure_cache_invalidation_listener"):
        yield


@pytest.fixture(autouse=True)
def clear_caches():
    """Ensure clean caches before and after every test."""
    _token_cache.clear()
    _null_cache.clear()
    _credential_id_cache.clear()
    _identity_epochs.clear()
    _direct_profiles.clear()
    _gh_identity_accounts.clear()
    _grant_profiles.clear()
    _gh_identity_cache.clear()
    _gh_identity_null_cache.clear()
    yield
    _token_cache.clear()
    _null_cache.clear()
    _credential_id_cache.clear()
    _identity_epochs.clear()
    _direct_profiles.clear()
    _gh_identity_accounts.clear()
    _grant_profiles.clear()
    _gh_identity_cache.clear()
    _gh_identity_null_cache.clear()


class TestInvalidateUserProviderCache:
    def test_removes_token_entry(self):
        key = (_USER, _PROVIDER, None, frozenset(), None, None)
        _token_cache[key] = "tok"
        invalidate_user_provider_cache(_USER, _PROVIDER)
        assert key not in _token_cache

    def test_removes_null_entry(self):
        key = (_USER, _PROVIDER, None, frozenset(), None, None)
        _null_cache[key] = True
        invalidate_user_provider_cache(_USER, _PROVIDER)
        assert key not in _null_cache

    def test_noop_when_key_not_cached(self):
        # Should not raise even when there is no cache entry.
        invalidate_user_provider_cache("no-such-user", _PROVIDER)

    def test_only_removes_targeted_key(self):
        other_key = ("other-user", _PROVIDER, None, frozenset(), None, None)
        _token_cache[other_key] = "other-tok"
        invalidate_user_provider_cache(_USER, _PROVIDER)
        assert other_key in _token_cache

    def test_clears_gh_identity_cache_for_github_provider(self):
        """When provider is 'github', identity caches must also be cleared:
        the profile under its token and the selection that points at it."""
        profile = _profile_key(_USER, "old-token")
        selection = (_USER, None, None, None)
        _gh_identity_cache[profile] = {
            "GIT_AUTHOR_NAME": "Old Name",
            "GIT_AUTHOR_EMAIL": "old@example.com",
            "GIT_COMMITTER_NAME": "Old Name",
            "GIT_COMMITTER_EMAIL": "old@example.com",
        }
        _gh_identity_accounts[selection] = profile
        _direct_profiles[profile] = {"GIT_AUTHOR_NAME": "Old Name"}
        _grant_profiles[(_USER, None, "cred-a", None)] = profile
        invalidate_user_provider_cache(_USER, "github")
        assert profile not in _gh_identity_cache
        assert profile not in _direct_profiles
        assert selection not in _gh_identity_accounts
        assert (_USER, None, "cred-a", None) not in _grant_profiles

    def test_clears_gh_identity_null_cache_for_github_provider(self):
        """When provider is 'github', the identity null-cache must also be cleared."""
        _gh_identity_null_cache[(_USER, None, None, None)] = True
        invalidate_user_provider_cache(_USER, "github")
        assert (_USER, None, None, None) not in _gh_identity_null_cache

    def test_clears_the_identity_of_every_github_account_the_user_has(self):
        """Each account's author is cached under its own token; a change to
        the user's GitHub credentials must drop all of them and every
        selection pointing at them, and leave other users' alone."""
        a, b = _profile_key(_USER, "token-a"), _profile_key(_USER, "token-b")
        other = _profile_key("other-user", "token-b")
        _gh_identity_cache[a] = {"GIT_AUTHOR_NAME": "a"}
        _gh_identity_cache[b] = {"GIT_AUTHOR_NAME": "b"}
        _gh_identity_cache[other] = {"GIT_AUTHOR_NAME": "o"}
        _gh_identity_accounts[(_USER, None, None, None)] = a
        _gh_identity_accounts[(_USER, None, "cred-b", None)] = b
        _gh_identity_accounts[("other-user", None, "cred-b", None)] = other
        invalidate_user_provider_cache(_USER, "github")
        assert a not in _gh_identity_cache and b not in _gh_identity_cache
        assert (_USER, None, None, None) not in _gh_identity_accounts
        assert (_USER, None, "cred-b", None) not in _gh_identity_accounts
        assert _gh_identity_cache[other] == {"GIT_AUTHOR_NAME": "o"}
        assert _gh_identity_accounts[("other-user", None, "cred-b", None)] == other

    def test_does_not_clear_gh_identity_cache_for_other_providers(self):
        """When provider is NOT 'github', identity caches must be left alone."""
        profile = _profile_key(_USER, "token")
        _gh_identity_cache[profile] = {
            "GIT_AUTHOR_NAME": "Some Name",
            "GIT_AUTHOR_EMAIL": "some@example.com",
            "GIT_COMMITTER_NAME": "Some Name",
            "GIT_COMMITTER_EMAIL": "some@example.com",
        }
        _gh_identity_accounts[(_USER, None, None, None)] = profile
        invalidate_user_provider_cache(_USER, "some-other-provider")
        assert profile in _gh_identity_cache
        assert _gh_identity_accounts[(_USER, None, None, None)] == profile


class TestGitHubIdentityFollowsThePick:
    @pytest.mark.asyncio(loop_scope="session")
    async def test_the_picked_account_is_the_one_looked_up(self):
        lookup = AsyncMock(return_value=None)
        with patch("backend.copilot.integration_creds.get_provider_token", lookup):
            assert (
                await get_github_user_git_identity(_USER, "cred-b", allowed_ids=None)
                is None
            )
        lookup.assert_awaited_once_with(
            _USER, "github", frozenset(), "cred-b", allowed_ids=None, strict=True
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_one_accounts_cached_result_is_not_served_for_another(self):
        """Keyed by user alone, the first account looked up would answer for
        every other account the user picks for the next ten minutes."""
        lookup = AsyncMock(return_value=None)
        with patch("backend.copilot.integration_creds.get_provider_token", lookup):
            await get_github_user_git_identity(_USER, "cred-a", allowed_ids=None)
            await get_github_user_git_identity(_USER, "cred-b", allowed_ids=None)
        assert [c.args[3] for c in lookup.await_args_list] == ["cred-a", "cred-b"]
        assert (_USER, None, "cred-a", None) in _gh_identity_null_cache
        assert (_USER, None, "cred-b", None) in _gh_identity_null_cache


class TestGetProviderToken:
    @pytest.mark.asyncio(loop_scope="session")
    async def test_returns_cached_token_without_db_hit(self):
        _token_cache[(_USER, _PROVIDER, None, frozenset(), None, None)] = "cached-tok"

        mock_manager = MagicMock()
        with patch("backend.copilot.integration_creds._manager", mock_manager):
            result = await get_provider_token(_USER, _PROVIDER, allowed_ids=None)

        assert result == "cached-tok"
        mock_manager.store.get_creds_by_provider.assert_not_called()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_returns_none_for_null_cached_provider(self):
        _null_cache[(_USER, _PROVIDER, None, frozenset(), None, None)] = True

        mock_manager = MagicMock()
        with patch("backend.copilot.integration_creds._manager", mock_manager):
            result = await get_provider_token(_USER, _PROVIDER, allowed_ids=None)

        assert result is None
        mock_manager.store.get_creds_by_provider.assert_not_called()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_api_key_creds_returned_and_cached(self):
        api_creds = _make_api_key_creds("my-api-key")
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(return_value=[api_creds])

        with patch("backend.copilot.integration_creds._manager", mock_manager):
            result = await get_provider_token(_USER, _PROVIDER, allowed_ids=None)

        assert result == "my-api-key"
        assert (
            _token_cache.get((_USER, _PROVIDER, None, frozenset(), None, None))
            == "my-api-key"
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_expired_api_key_is_skipped(self):
        """#16234: an API key past its expiry is never handed out."""
        expired = _make_api_key_creds("expired-key")
        expired.expires_at = int(time.time()) - 60
        live = _make_api_key_creds("live-key")
        live.expires_at = int(time.time()) + 3600
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(
            return_value=[expired, live]
        )

        with patch("backend.copilot.integration_creds._manager", mock_manager):
            assert (
                await get_provider_token(_USER, _PROVIDER, allowed_ids=None)
                == "live-key"
            )

        _token_cache.clear()
        mock_manager.store.get_creds_by_provider = AsyncMock(return_value=[expired])
        with patch("backend.copilot.integration_creds._manager", mock_manager):
            assert await get_provider_token(_USER, _PROVIDER, allowed_ids=None) is None

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth2_preferred_over_api_key(self):
        oauth_creds = _make_oauth2_creds("oauth-tok")
        api_creds = _make_api_key_creds("api-tok")
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(
            return_value=[api_creds, oauth_creds]
        )
        mock_manager.refresh_if_needed = AsyncMock(return_value=oauth_creds)

        with patch("backend.copilot.integration_creds._manager", mock_manager):
            result = await get_provider_token(_USER, _PROVIDER, allowed_ids=None)

        assert result == "oauth-tok"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_oauth2_refresh_failure_returns_none_without_null_cache(self):
        """On refresh failure, return None but do NOT cache in null_cache.

        The user has credentials — they just couldn't be refreshed right now
        (e.g. transient network error or event-loop mismatch in the copilot
        executor).  Caching a negative result would block all credential
        lookups for 60 s even though the creds exist and may refresh fine
        on the next attempt.
        """
        oauth_creds = _make_oauth2_creds("stale-oauth-tok")
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(return_value=[oauth_creds])
        mock_manager.refresh_if_needed = AsyncMock(side_effect=RuntimeError("network"))

        with patch("backend.copilot.integration_creds._manager", mock_manager):
            result = await get_provider_token(_USER, _PROVIDER, allowed_ids=None)

        # Stale tokens must NOT be returned — forces re-auth.
        assert result is None
        # Must NOT cache negative result when refresh failed — next call retries.
        assert (_USER, _PROVIDER, None, frozenset(), None, None) not in _null_cache

    @pytest.mark.asyncio(loop_scope="session")
    async def test_no_credentials_caches_null_entry(self):
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(return_value=[])

        with patch("backend.copilot.integration_creds._manager", mock_manager):
            result = await get_provider_token(_USER, _PROVIDER, allowed_ids=None)

        assert result is None
        assert (
            _null_cache.get((_USER, _PROVIDER, None, frozenset(), None, None)) is True
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_one_organizations_cached_token_is_not_served_in_another(self):
        """The same user has different connections in each organization: the
        organization a lookup runs in is part of every cache key, so a token
        or a "not connected" cached in one never answers in another."""
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(
            side_effect=[[_make_api_key_creds("org-a-key")], []]
        )
        with patch("backend.copilot.integration_creds._manager", mock_manager):
            with credential_scope("org-a"):
                assert (
                    await get_provider_token(_USER, _PROVIDER, allowed_ids=None)
                    == "org-a-key"
                )
            with credential_scope("org-b"):
                assert (
                    await get_provider_token(_USER, _PROVIDER, allowed_ids=None) is None
                )
            with credential_scope("org-a"):
                assert (
                    await get_provider_token(_USER, _PROVIDER, allowed_ids=None)
                    == "org-a-key"
                )
        assert mock_manager.store.get_creds_by_provider.await_count == 2
        assert (_USER, _PROVIDER, "org-b", frozenset(), None, None) in _null_cache

    @pytest.mark.asyncio(loop_scope="session")
    async def test_db_exception_returns_none_without_caching(self):
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(
            side_effect=RuntimeError("db down")
        )

        with patch("backend.copilot.integration_creds._manager", mock_manager):
            result = await get_provider_token(_USER, _PROVIDER, allowed_ids=None)

        assert result is None
        # DB errors are not cached — next call will retry
        assert (_USER, _PROVIDER, None, frozenset(), None, None) not in _token_cache
        assert (_USER, _PROVIDER, None, frozenset(), None, None) not in _null_cache

    @pytest.mark.asyncio(loop_scope="session")
    async def test_strict_raises_on_a_db_failure_instead_of_not_connected(self):
        """The swap proxy scrubs against this answer: a failure must not read
        as "not connected", which would mean nothing to scrub."""
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(
            side_effect=RuntimeError("db down")
        )
        with patch("backend.copilot.integration_creds._manager", mock_manager):
            with pytest.raises(ProviderTokenUnavailable):
                await get_provider_token(
                    _USER, _PROVIDER, strict=True, allowed_ids=None
                )
        assert (_USER, _PROVIDER, None, frozenset(), None, None) not in _null_cache

    @pytest.mark.asyncio(loop_scope="session")
    async def test_strict_raises_when_the_only_refresh_fails(self):
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(
            return_value=[_make_oauth2_creds("stale-oauth-tok")]
        )
        mock_manager.refresh_if_needed = AsyncMock(side_effect=RuntimeError("network"))
        with patch("backend.copilot.integration_creds._manager", mock_manager):
            with pytest.raises(ProviderTokenUnavailable):
                await get_provider_token(
                    _USER, _PROVIDER, strict=True, allowed_ids=None
                )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_strict_still_falls_back_when_a_refresh_fails(self):
        """A failed refresh with an API key to fall back to is an answer."""
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(
            return_value=[_make_oauth2_creds("stale"), _make_api_key_creds("api-tok")]
        )
        mock_manager.refresh_if_needed = AsyncMock(side_effect=RuntimeError("network"))
        with patch("backend.copilot.integration_creds._manager", mock_manager):
            assert (
                await get_provider_token(
                    _USER, _PROVIDER, strict=True, allowed_ids=None
                )
                == "api-tok"
            )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_strict_not_connected_is_still_none(self):
        mock_manager = MagicMock()
        mock_manager.store.get_creds_by_provider = AsyncMock(return_value=[])
        with patch("backend.copilot.integration_creds._manager", mock_manager):
            assert (
                await get_provider_token(
                    _USER, _PROVIDER, strict=True, allowed_ids=None
                )
                is None
            )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_token_cache_ttl_is_the_stale_token_ceiling(self):
        """The TTL is the fallback when a pub/sub invalidation is lost."""
        assert _null_cache.ttl == _NULL_CACHE_TTL
        assert _token_cache.ttl == _TOKEN_CACHE_TTL
        assert _TOKEN_CACHE_TTL <= 60.0


def _github_oauth(creds_id: str, token: str, scopes: list[str]) -> OAuth2Credentials:
    return OAuth2Credentials(
        id=creds_id,
        provider=_PROVIDER,
        title="GitHub",
        username="Otto-AGPT",
        access_token=SecretStr(token),
        refresh_token=None,
        access_token_expires_at=None,
        refresh_token_expires_at=None,
        scopes=scopes,
    )


class TestRequiredScopes:
    """Reproduces the reconnect loop: an older credential for the same account
    lacks a scope, a newer one has it. The connect card shows the newer one as
    connected, so the sandbox must be handed the newer one too."""

    older = _github_oauth("older", "tok-older", ["repo", "workflow"])
    newer = _github_oauth("newer", "tok-newer", ["repo", "read:org"])

    def _manager(self, creds: list) -> MagicMock:
        manager = MagicMock()
        manager.store.get_creds_by_provider = AsyncMock(return_value=creds)
        manager.refresh_if_needed = AsyncMock(side_effect=lambda _u, c, **_k: c)
        return manager

    @pytest.mark.asyncio(loop_scope="session")
    async def test_credential_covering_the_requested_scopes_wins(self):
        manager = self._manager([self.older, self.newer])
        with patch("backend.copilot.integration_creds._manager", manager):
            token = await get_provider_token(
                _USER, _PROVIDER, frozenset({"repo", "read:org"}), allowed_ids=None
            )
        assert token == "tok-newer"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_without_requested_scopes_stored_order_still_decides(self):
        manager = self._manager([self.older, self.newer])
        with patch("backend.copilot.integration_creds._manager", manager):
            token = await get_provider_token(_USER, _PROVIDER, allowed_ids=None)
        assert token == "tok-older"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_no_credential_covers_them_falls_back_to_repo_first(self):
        public = _github_oauth("public", "tok-public", ["read:user"])
        manager = self._manager([public, self.older])
        with patch("backend.copilot.integration_creds._manager", manager):
            token = await get_provider_token(
                _USER, _PROVIDER, frozenset({"repo", "admin:org"}), allowed_ids=None
            )
        assert token == "tok-older"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_cached_unscoped_token_is_not_served_for_a_scoped_ask(self):
        _token_cache[(_USER, _PROVIDER, None, frozenset(), None, None)] = "tok-older"
        manager = self._manager([self.older, self.newer])
        with patch("backend.copilot.integration_creds._manager", manager):
            token = await get_provider_token(
                _USER, _PROVIDER, frozenset({"repo", "read:org"}), allowed_ids=None
            )
        assert token == "tok-newer"

    def test_invalidation_accepts_the_enum_repr_a_stored_credential_may_carry(self):
        # Rows written under Python 3.13's str(StrEnum) have this provider, and
        # change events pass it on as stored; cache keys use the canonical one.
        scoped = (_USER, _PROVIDER, None, frozenset({"repo"}), None, None)
        _token_cache[(_USER, _PROVIDER, None, frozenset(), None, None)] = "tok"
        _token_cache[scoped] = "tok"
        profile = _profile_key(_USER, "tok")
        _gh_identity_cache[profile] = {"GIT_AUTHOR_NAME": "x"}
        _gh_identity_accounts[(_USER, None, None, None)] = profile
        invalidate_user_provider_cache(_USER, "ProviderName.GITHUB")
        assert (_USER, _PROVIDER, None, frozenset(), None, None) not in _token_cache
        assert scoped not in _token_cache
        assert profile not in _gh_identity_cache
        assert (_USER, None, None, None) not in _gh_identity_accounts

    @pytest.mark.asyncio(loop_scope="session")
    async def test_the_credential_picked_in_the_chat_is_the_only_candidate(self):
        # Without scopes asked for, stored order would hand over the older one.
        manager = self._manager([self.older, self.newer])
        with patch("backend.copilot.integration_creds._manager", manager):
            token = await get_provider_token(
                _USER, _PROVIDER, credential_id=self.newer.id, allowed_ids=None
            )
            env = await get_integration_env_vars(
                _USER, selected={"github": self.newer.id}, allowed_ids=None
            )
        assert token == "tok-newer"
        assert env["GH_TOKEN"] == "tok-newer"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_deleted_pick_yields_no_token_rather_than_another_account(self):
        manager = self._manager([self.older, self.newer])
        with patch("backend.copilot.integration_creds._manager", manager):
            token = await get_provider_token(
                _USER, _PROVIDER, credential_id="deleted-id", allowed_ids=None
            )
        assert token is None

    def test_invalidation_drops_scoped_entries_too(self):
        scoped = (_USER, _PROVIDER, None, frozenset({"repo", "read:org"}), None, None)
        _token_cache[scoped] = "tok"
        _null_cache[scoped] = True
        _token_cache[
            ("other-user", _PROVIDER, None, frozenset({"repo"}), None, None)
        ] = "keep"
        invalidate_user_provider_cache(_USER, _PROVIDER)
        assert scoped not in _token_cache
        assert scoped not in _null_cache
        assert (
            "other-user",
            _PROVIDER,
            None,
            frozenset({"repo"}),
            None,
            None,
        ) in _token_cache

    @pytest.mark.asyncio(loop_scope="session")
    async def test_env_vars_use_the_scopes_asked_for_per_provider(self):
        manager = self._manager([self.older, self.newer])
        with patch("backend.copilot.integration_creds._manager", manager):
            env = await get_integration_env_vars(
                _USER, {"github": frozenset({"repo", "read:org"})}, allowed_ids=None
            )
        assert env["GH_TOKEN"] == "tok-newer"
        assert env["GITHUB_TOKEN"] == "tok-newer"


class TestThreadSafetyLocks:
    """Bug reproduction: shared AsyncRedisKeyedMutex across threads caused
    'Future attached to a different loop' when copilot workers accessed
    credentials from different event loops."""

    @pytest.fixture(autouse=True)
    def drop_mock_backed_locks(self):
        # Every store in a thread shares one cached mutex, so one built on the
        # mock Redis below would serve every later test in this session.
        yield
        clear_thread_cache(IntegrationCredentialsStore.locks)

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_locks_returns_per_thread_instance(self):
        """IntegrationCredentialsStore.locks() must return different instances
        for different threads (via @thread_cached)."""
        import asyncio
        import concurrent.futures

        from backend.integrations.credentials_store import IntegrationCredentialsStore

        store = IntegrationCredentialsStore()

        async def get_locks_id():
            mock_redis = AsyncMock()
            with patch(
                "backend.integrations.credentials_store.get_redis_async",
                return_value=mock_redis,
            ):
                locks = await store.locks()
                return id(locks)

        # Get locks from main thread
        main_id = await get_locks_id()

        # Get locks from a worker thread
        def run_in_thread():
            loop = asyncio.new_event_loop()
            try:
                return loop.run_until_complete(get_locks_id())
            finally:
                loop.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            worker_id = await asyncio.get_event_loop().run_in_executor(
                pool, run_in_thread
            )

        assert main_id != worker_id, (
            "Store.locks() returned the same instance across threads. "
            "This would cause 'Future attached to a different loop' errors."
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_manager_delegates_to_store_locks(self):
        """IntegrationCredentialsManager.locks() should delegate to store."""
        from backend.integrations.creds_manager import IntegrationCredentialsManager

        manager = IntegrationCredentialsManager()
        mock_redis = AsyncMock()

        with patch(
            "backend.integrations.credentials_store.get_redis_async",
            return_value=mock_redis,
        ):
            locks = await manager.locks()

        # Should have gotten it from the store
        assert locks is not None


class TestRefreshUnlockedPath:
    """Bug reproduction: copilot worker threads need lock-free refresh because
    Redis-backed asyncio.Lock created on one event loop can't be used on another."""

    @pytest.mark.asyncio(loop_scope="session")
    async def test_refresh_if_needed_lock_false_skips_redis(self):
        """refresh_if_needed(lock=False) must not touch Redis locks at all."""
        from backend.integrations.creds_manager import IntegrationCredentialsManager

        manager = IntegrationCredentialsManager()
        creds = _make_oauth2_creds()
        manager.store.get_creds_by_id = AsyncMock(return_value=creds)

        mock_handler = MagicMock()
        mock_handler.needs_refresh = MagicMock(return_value=False)
        mock_handler.ROTATES_REFRESH_TOKEN = False

        with patch(
            "backend.integrations.creds_manager._get_provider_oauth_handler",
            new_callable=AsyncMock,
            return_value=mock_handler,
        ):
            result = await manager.refresh_if_needed(_USER, creds, lock=False)

        # Should return credentials without touching locks
        assert result.id == creds.id


class TestGetIntegrationEnvVars:
    @pytest.mark.asyncio(loop_scope="session")
    async def test_injects_all_env_vars_for_provider(self):
        _token_cache[(_USER, "github", None, frozenset(), None, None)] = "gh-tok"

        result = await get_integration_env_vars(_USER, allowed_ids=None)

        for var in PROVIDER_ENV_VARS["github"]:
            assert result[var] == "gh-tok"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_empty_dict_when_no_credentials(self):
        _null_cache[(_USER, "github", None, frozenset(), None, None)] = True

        result = await get_integration_env_vars(_USER, allowed_ids=None)

        assert result == {}


class TestCacheInvalidationListener:
    """The cross-process half: a write elsewhere reaches this process's cache."""

    @pytest.mark.asyncio(loop_scope="session")
    async def test_drops_exactly_the_affected_entry(self):
        _token_cache[(_USER, "github", None, frozenset(), None, None)] = "stale"
        _token_cache[(_USER, "notion", None, frozenset(), None, None)] = "untouched"
        _token_cache[("other-user", "github", None, frozenset(), None, None)] = (
            "untouched"
        )

        await _consume(CredentialsChangedEvent(user_id=_USER, provider="github"))

        assert (_USER, "github", None, frozenset(), None, None) not in _token_cache
        assert (
            _token_cache[(_USER, "notion", None, frozenset(), None, None)]
            == "untouched"
        )
        assert (
            _token_cache[("other-user", "github", None, frozenset(), None, None)]
            == "untouched"
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_resync_drops_every_cached_entry(self):
        """``None`` means changes may have been missed while unsubscribed, so
        no entry, for any user or provider, can be trusted."""
        _token_cache[(_USER, "github")] = "maybe-revoked"
        _token_cache[("other-user", "notion")] = "maybe-revoked"
        _null_cache[(_USER, "linear")] = True
        _credential_id_cache[(_USER, "github")] = "cred-1"
        profile = _profile_key(_USER, "maybe-revoked")
        _gh_identity_cache[profile] = MagicMock()
        _direct_profiles[profile] = MagicMock()
        _gh_identity_accounts[(_USER, None, "cred-1", None)] = profile
        _grant_profiles[(_USER, None, "cred-1", None)] = profile
        _gh_identity_null_cache[("other-user", None, None, None)] = True

        await _consume(None)

        assert not _token_cache
        assert not _null_cache
        assert not _credential_id_cache
        assert not _gh_identity_cache
        assert not _direct_profiles
        assert not _gh_identity_accounts
        assert not _grant_profiles
        assert not _gh_identity_null_cache

    @pytest.mark.asyncio(loop_scope="session")
    async def test_resubscribes_when_the_stream_ends(self):
        """A closed subscription must not leave the cache unwatched."""
        streams = 0

        async def stream():
            nonlocal streams
            streams += 1
            if streams > 1:
                raise asyncio.CancelledError
            return
            yield  # pragma: no cover - makes this an async generator

        with patch("backend.copilot.integration_creds.listen_creds_changed", stream):
            with pytest.raises(asyncio.CancelledError):
                await _consume_creds_changed_events()

        assert streams == 2

    @pytest.mark.asyncio(loop_scope="session")
    async def test_upgrade_after_fetch_is_visible_without_waiting_for_the_ttl(self):
        """OPEN-3472: a token fetched at T, upgraded at T+60s, was still served
        from cache until the 300 s TTL lapsed at T+300s."""
        manager = MagicMock()
        manager.store.get_creds_by_provider = AsyncMock(
            return_value=[_make_api_key_creds("old-scopes-token")]
        )
        with patch("backend.copilot.integration_creds._manager", manager):
            assert (
                await get_provider_token(_USER, _PROVIDER, allowed_ids=None)
                == "old-scopes-token"
            )

        published = await _write_credential_as_another_process()
        assert (
            _token_cache[(_USER, _PROVIDER, None, frozenset(), None, None)]
            == "old-scopes-token"
        )

        for event in published:
            await _consume(event)

        manager.store.get_creds_by_provider = AsyncMock(
            return_value=[_make_api_key_creds("new-scopes-token")]
        )
        with patch("backend.copilot.integration_creds._manager", manager):
            assert (
                await get_provider_token(_USER, _PROVIDER, allowed_ids=None)
                == "new-scopes-token"
            )


async def _consume(*events: CredentialsChangedEvent | None) -> None:
    """Run the listener over *events*, then stop it."""

    async def stream():
        for event in events:
            yield event
        raise asyncio.CancelledError

    with patch("backend.copilot.integration_creds.listen_creds_changed", stream):
        with pytest.raises(asyncio.CancelledError):
            await _consume_creds_changed_events()


async def _write_credential_as_another_process() -> list[CredentialsChangedEvent]:
    """Perform a credential write with no in-process hook — the API process's
    shape — and return what it broadcast."""
    published: list[CredentialsChangedEvent] = []

    async def capture(user_id: str, provider: str) -> None:
        published.append(CredentialsChangedEvent(user_id=user_id, provider=provider))

    manager = IntegrationCredentialsManager()
    manager.store = MagicMock()
    manager.store.update_creds = AsyncMock()
    manager._locked = lambda *args, **kwargs: contextlib.nullcontext()

    unregister_creds_changed_hook()
    try:
        with patch("backend.integrations.creds_manager.publish_creds_changed", capture):
            await manager.update(_USER, _make_oauth2_creds("new-scopes-token"))
    finally:
        register_creds_changed_hook(invalidate_user_provider_cache)

    return published


class TestPlaceholders:
    """What a box behind the swap proxy gets instead of a token: a name the
    proxy resolves, for the same credential the token would have been."""

    older = _github_oauth("older", "tok-older", ["repo", "workflow"])
    newer = _github_oauth("newer", "tok-newer", ["repo", "read:org"])

    def _manager(self, creds: list) -> MagicMock:
        manager = MagicMock()
        manager.store.get_creds_by_provider = AsyncMock(return_value=creds)
        manager.refresh_if_needed = AsyncMock(side_effect=lambda _u, c, **_k: c)
        return manager

    def test_the_placeholder_is_the_proxys_format(self):
        assert swap_placeholder("github", "cred-1") == "hsurr:github:cred-1"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_it_grants_the_credential_the_token_would_have_been(self):
        manager = self._manager([self.older, self.newer])
        with patch("backend.copilot.integration_creds._manager", manager):
            scoped = await placeholder_grants(
                _USER, {"github": frozenset({"repo", "read:org"})}, allowed_ids=None
            )
            picked = await placeholder_grants(
                _USER, selected={"github": "older"}, allowed_ids=None
            )
            default = await placeholder_grants(_USER, allowed_ids=None)
        assert scoped == {"github": "newer"}
        assert picked == {"github": "older"}
        assert default == {"github": "older"}
        env = placeholder_env(scoped)
        assert env["GH_TOKEN"] == env["GITHUB_TOKEN"] == "hsurr:github:newer"
        assert env["GIT_CONFIG_KEY_0"] == "credential.https://github.com.helper"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_no_stored_value_is_in_it(self):
        manager = self._manager([self.older, self.newer])
        with patch("backend.copilot.integration_creds._manager", manager):
            env = placeholder_env(await placeholder_grants(_USER, allowed_ids=None))
        for value in env.values():
            assert "tok-older" not in value and "tok-newer" not in value
            assert "test-refresh" not in value
        assert not any("E2B" in name for name in env)

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize("pick", ["deleted-id", None])
    async def test_without_a_usable_credential_the_variables_are_set_empty(self, pick):
        """Set, not left out: a command's variables are laid over the box's
        own, which may hold another account's placeholder.  git's helper goes
        with them."""
        stored = [self.older] if pick else []
        manager = self._manager(stored)
        with patch("backend.copilot.integration_creds._manager", manager):
            grants = await placeholder_grants(
                "user-without-a-usable-github",
                selected={"github": pick} if pick else None,
                allowed_ids=None,
            )
        assert grants == {}
        env = placeholder_env(grants)
        assert env["GH_TOKEN"] == env["GITHUB_TOKEN"] == ""
        assert env["GIT_CONFIG_COUNT"] == "0"
        assert "GIT_CONFIG_KEY_0" not in env

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_provider_outside_the_runs_ceiling_gets_no_grant(self):
        manager = self._manager([self.older])
        with patch("backend.copilot.integration_creds._manager", manager):
            assert await placeholder_grants(_USER, providers=(), allowed_ids=None) == {}
            assert (
                await get_integration_env_vars(_USER, providers=(), allowed_ids=None)
                == {}
            )
            kept = await get_integration_env_vars(
                _USER, providers=("github",), allowed_ids=None
            )
        assert kept["GH_TOKEN"] == "tok-older"
        # And its variables are blanked, not inherited from the box's own.
        assert placeholder_env({})["GH_TOKEN"] == ""

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_token_cached_without_its_id_is_looked_up_again(self):
        _token_cache[(_USER, _PROVIDER, None, frozenset(), None, None)] = "tok-older"
        manager = self._manager([self.older])
        with patch("backend.copilot.integration_creds._manager", manager):
            assert (
                await get_provider_credential_id(_USER, _PROVIDER, allowed_ids=None)
                == "older"
            )
        manager.store.get_creds_by_provider.assert_awaited_once()

    def test_invalidation_drops_the_id_with_the_token(self):
        _credential_id_cache[(_USER, _PROVIDER, None, frozenset(), None, None)] = (
            "older"
        )
        invalidate_user_provider_cache(_USER, _PROVIDER)
        assert (
            _USER,
            _PROVIDER,
            None,
            frozenset(),
            None,
            None,
        ) not in _credential_id_cache

    @pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
    def test_git_answers_its_credential_request_with_the_placeholder(self, tmp_path):
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(tmp_path),
            # Never read a developer's configured credential helper.
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": str(tmp_path / "empty.gitconfig"),
            "GIT_TERMINAL_PROMPT": "0",
            "GH_TOKEN": "hsurr:github:cred-1",
            **git_credential_helper_env(),
        }
        result = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=github.com\npath=o/r.git\n\n",
            capture_output=True,
            text=True,
            env=env,
            cwd=tmp_path,
            check=True,
        )
        assert "username=x-access-token\n" in result.stdout
        assert "password=hsurr:github:cred-1\n" in result.stdout

    @pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
    def test_git_answers_for_a_gist_too(self, tmp_path):
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(tmp_path),
            # Never read a developer's configured credential helper.
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": str(tmp_path / "empty.gitconfig"),
            "GIT_TERMINAL_PROMPT": "0",
            "GH_TOKEN": "hsurr:github:cred-1",
            **git_credential_helper_env(),
        }
        result = subprocess.run(
            ["git", "credential", "fill"],
            input="protocol=https\nhost=gist.github.com\npath=abc.git\n\n",
            capture_output=True,
            text=True,
            env=env,
            cwd=tmp_path,
            check=True,
        )
        assert "password=hsurr:github:cred-1\n" in result.stdout


class TestGitIdentityGoesThroughRequests:
    """A host-side call with the real token: through Requests' address checks
    and redirect rules, not a bare HTTP client."""

    def _response(self, status: int, body: dict) -> MagicMock:
        response = MagicMock()
        response.status = status
        response.json = MagicMock(return_value=body)
        return response

    @pytest.mark.asyncio(loop_scope="session")
    async def test_store_outage_does_not_cache_a_missing_author(self):
        manager = MagicMock()
        fresh = _github_oauth("a", "token", ["repo"])
        manager.store.get_creds_by_provider = AsyncMock(
            side_effect=[RuntimeError("unavailable"), [fresh]]
        )
        manager.refresh_if_needed = AsyncMock(return_value=fresh)
        with (
            patch("backend.copilot.integration_creds._manager", manager),
            patch(
                "backend.copilot.integration_creds._GITHUB_API.get",
                AsyncMock(return_value=self._response(200, {"login": "ada"})),
            ),
        ):
            assert await get_github_user_git_identity(_USER, allowed_ids=None) is None
            assert not _gh_identity_null_cache
            author = await get_github_user_git_identity(_USER, allowed_ids=None)
        assert author and author["GIT_AUTHOR_NAME"] == "ada"
        assert manager.store.get_creds_by_provider.await_count == 2

    @pytest.mark.asyncio(loop_scope="session")
    async def test_concurrent_pick_never_links_another_tokens_author(self):
        scopes = frozenset({"repo"})
        key = (_USER, "github", scopes, None, None)
        with patch(
            "backend.copilot.integration_creds._GITHUB_API.get",
            AsyncMock(return_value=self._response(200, {"login": "first"})),
        ):
            assert await get_github_user_git_identity(
                _USER, allowed_ids=None, access_token="first-token"
            )

        async def racing_lookup(*args, **kwargs):
            # A second resolver publishes its pair just before the ID read.
            _token_cache[key] = "second-token"
            _credential_id_cache[key] = "second"
            return "first-token"

        with patch(
            "backend.copilot.integration_creds.get_provider_token", racing_lookup
        ):
            picked = await get_provider_credential_id(
                _USER, "github", scopes, allowed_ids=None
            )
        assert picked is None
        # Linking the pick that won the race finds no author for its token.
        link_github_grant_profile(_USER, "second", scopes, allowed_ids=None)
        assert (_USER, None, "second", None) not in _gh_identity_accounts
        assert (_USER, None, "second", None) not in _grant_profiles
        assert _token_cache[key] == "second-token"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_refresh_hook_followed_by_redis_notification(self):
        manager = MagicMock()
        fresh = _github_oauth("a", "fresh", ["repo"])

        async def read(user, provider):
            if manager.store.get_creds_by_provider.await_count <= 2:
                invalidate_user_provider_cache(user, provider)
            return [fresh]

        manager.store.get_creds_by_provider = AsyncMock(side_effect=read)
        manager.refresh_if_needed = AsyncMock(return_value=fresh)
        with patch("backend.copilot.integration_creds._manager", manager):
            token = await get_provider_token(
                _USER, "github", allowed_ids=None, strict=True
            )
        assert token == "fresh"
        assert manager.store.get_creds_by_provider.await_count == 3
        assert (
            _credential_id_cache[(_USER, "github", None, frozenset(), None, None)]
            == "a"
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_late_direct_response_keeps_the_published_profile(self):
        waiting = asyncio.Event()
        release = asyncio.Event()

        async def profile(*args, **kwargs):
            if not waiting.is_set():
                waiting.set()
                await release.wait()
                return self._response(200, {"login": "old"})
            return self._response(200, {"login": "current"})

        with (
            patch("backend.copilot.integration_creds._GITHUB_API.get", profile),
            patch(
                "backend.copilot.integration_creds.get_provider_token",
                AsyncMock(return_value="token"),
            ),
        ):
            late = asyncio.create_task(
                get_github_user_git_identity(
                    _USER, allowed_ids=None, access_token="token"
                )
            )
            try:
                await asyncio.wait_for(waiting.wait(), timeout=5)
                current = await get_github_user_git_identity(_USER, allowed_ids=None)
            finally:
                release.set()
                result = await late
            assert result == current
            assert current and current["GIT_AUTHOR_NAME"] == "current"
            assert (
                await get_github_user_git_identity(
                    _USER, allowed_ids=None, access_token="token"
                )
                == current
            )
            assert not _direct_profiles

    @pytest.mark.asyncio(loop_scope="session")
    async def test_slow_profile_outlives_the_cache_ttl(self):
        now = 0
        profiles = _LockedTTLCache(maxsize=1, ttl=600, timer=lambda: now)

        async def profile(*args, **kwargs):
            nonlocal now
            now += 601
            return self._response(200, {"login": "ada"})

        with (
            patch("backend.copilot.integration_creds._direct_profiles", profiles),
            patch("backend.copilot.integration_creds._GITHUB_API.get", profile),
        ):
            result = await get_github_user_git_identity(
                _USER, allowed_ids=None, access_token="active"
            )
        assert result and result["GIT_AUTHOR_NAME"] == "ada"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_local_refresh_revalidates_the_token_before_resolving_author(self):
        manager = MagicMock()
        fresh = _github_oauth("a", "fresh", ["repo"])
        manager.store.get_creds_by_provider = AsyncMock(
            side_effect=[[_github_oauth("a", "old", ["repo"])], [fresh]]
        )

        async def refresh(user, creds, **kwargs):
            if creds is not fresh:
                invalidate_user_provider_cache(user, "github")
            return fresh

        manager.refresh_if_needed = refresh
        with (
            patch("backend.copilot.integration_creds._manager", manager),
            patch(
                "backend.copilot.integration_creds._GITHUB_API.get",
                AsyncMock(return_value=self._response(200, {"login": "ada"})),
            ),
        ):
            result = await get_github_user_git_identity(_USER, allowed_ids=None)
        assert result and result["GIT_AUTHOR_NAME"] == "ada"
        assert _token_cache[(_USER, "github", None, frozenset(), None, None)] == "fresh"

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize("empty", [False, True])
    async def test_invalidated_reads_cannot_restore_tokens_or_negative_entries(
        self, empty
    ):
        manager = MagicMock()

        async def read(user, provider):
            if manager.store.get_creds_by_provider.await_count == 1:
                invalidate_user_provider_cache(user, provider)
                return [] if empty else [_make_api_key_creds("old")]
            return [fresh]

        fresh = _make_api_key_creds("current")
        manager.store.get_creds_by_provider = AsyncMock(side_effect=read)
        with patch("backend.copilot.integration_creds._manager", manager):
            token = await get_provider_token(_USER, "other", allowed_ids=None)
        assert token == "current"
        assert (
            _credential_id_cache[(_USER, "other", None, frozenset(), None, None)]
            == fresh.id
        )
        assert (_USER, "other", None, frozenset(), None, None) not in _null_cache

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize("when", ["token", "profile", "direct"])
    async def test_invalidation_during_lookup_cannot_repopulate_author(self, when):
        async def lookup(*args, **kwargs):
            if when == "token":
                invalidate_user_provider_cache(_USER, "github")
            return "old"

        async def profile(*args, **kwargs):
            invalidate_user_provider_cache(_USER, "github")
            return self._response(200, {"login": "previous"})

        with (
            patch("backend.copilot.integration_creds.get_provider_token", lookup),
            patch("backend.copilot.integration_creds._GITHUB_API.get", profile),
        ):
            if when == "direct":
                assert (
                    await get_github_user_git_identity(
                        _USER, allowed_ids=None, access_token="old"
                    )
                    is None
                )
            else:
                assert (
                    await get_github_user_git_identity(_USER, allowed_ids=None) is None
                )
        assert (
            not _gh_identity_accounts
            and not _gh_identity_cache
            and not _direct_profiles
        )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_scoped_grant_reuses_implicit_profile_without_another_token_read(
        self,
    ):
        from backend.copilot.integration_creds import _cache_key

        scopes = frozenset({"repo", "workflow"})
        key = _cache_key(_USER, "github", scopes, None, None)
        _token_cache[key] = "token"
        _credential_id_cache[key] = "granted"
        lookup = AsyncMock(side_effect=["token", "token"])
        get = AsyncMock(return_value=self._response(200, {"login": "ada"}))
        with (
            patch("backend.copilot.integration_creds.get_provider_token", lookup),
            patch("backend.copilot.integration_creds._GITHUB_API.get", get),
        ):
            implicit = await get_github_user_git_identity(_USER, allowed_ids=None)
            granted = await get_provider_credential_id(
                _USER, "github", scopes, allowed_ids=None
            )
            assert granted == "granted"
            # Naming the credential caches nothing about its author.
            assert (_USER, None, "granted", None) not in _grant_profiles
            link_github_grant_profile(_USER, granted, scopes, allowed_ids=None)
            assert (_USER, None, "granted", None) in _grant_profiles
            assert (_USER, None, "granted", None) not in _gh_identity_accounts
            assert (_USER, None, None, None) in _gh_identity_accounts
            author = await get_github_user_git_identity(
                _USER, granted, allowed_ids=None
            )
            assert author and author == implicit
            assert lookup.await_count == 2 and get.await_count == 1

    @pytest.mark.asyncio(loop_scope="session")
    async def test_switching_to_a_grant_does_not_extend_the_cached_profile(self):
        now = 0
        cache = _LockedTTLCache(maxsize=2, ttl=600, timer=lambda: now)
        get = AsyncMock(
            side_effect=[
                self._response(200, {"login": "ada"}),
                self._response(200, {"login": "renamed"}),
            ]
        )
        with (
            patch(
                "backend.copilot.integration_creds.get_provider_token",
                AsyncMock(return_value="same"),
            ),
            patch("backend.copilot.integration_creds._GITHUB_API.get", get),
            patch("backend.copilot.integration_creds._gh_identity_cache", cache),
        ):
            first = await get_github_user_git_identity(_USER, allowed_ids=None)
            now = 599
            assert (
                await get_github_user_git_identity(_USER, "grant", allowed_ids=None)
                == first
            )
            assert len(cache) == 1
            now = 601
            refreshed = await get_github_user_git_identity(
                _USER, "grant", allowed_ids=None
            )
            assert refreshed and refreshed["GIT_AUTHOR_NAME"] == "renamed"
            invalidate_user_provider_cache(_USER, "github")
            assert not _gh_identity_accounts and not cache

    @pytest.mark.asyncio(loop_scope="session")
    async def test_implicit_account_and_proxy_grant_share_only_the_same_token(self):
        lookup = AsyncMock(side_effect=["token-a", "token-a", "token-b"])
        get = AsyncMock(
            side_effect=[
                self._response(200, {"login": "ada"}),
                self._response(200, {"login": "bob"}),
            ]
        )
        with (
            patch("backend.copilot.integration_creds.get_provider_token", lookup),
            patch("backend.copilot.integration_creds._GITHUB_API.get", get),
        ):
            implicit = await get_github_user_git_identity(_USER, allowed_ids=None)
            grant = await get_github_user_git_identity(_USER, "a", allowed_ids=None)
            assert implicit and grant == implicit
            assert get.await_count == 1
            other = await get_github_user_git_identity(_USER, "b", allowed_ids=None)
            assert other and other["GIT_AUTHOR_NAME"] == "bob"
            assert get.await_count == 2

    @pytest.mark.asyncio(loop_scope="session")
    async def test_token_identity_is_cached_per_user_until_invalidation(self):
        get = AsyncMock(
            side_effect=[
                self._response(200, {"login": "ada"}),
                self._response(503, {}),
                self._response(200, {"login": "bob"}),
                self._response(200, {"login": "cara"}),
                self._response(200, {"login": "renamed"}),
            ]
        )
        with patch("backend.copilot.integration_creds._GITHUB_API.get", get):
            first = await get_github_user_git_identity(
                _USER, allowed_ids=None, access_token="a"
            )
            assert first and first["GIT_AUTHOR_NAME"] == "ada"
            assert (
                await get_github_user_git_identity(
                    _USER, allowed_ids=None, access_token="a"
                )
                == first
            )
            assert get.await_count == 1
            assert (
                await get_github_user_git_identity(
                    _USER, allowed_ids=None, access_token="b"
                )
                is None
            )
            second = await get_github_user_git_identity(
                _USER, allowed_ids=None, access_token="b"
            )
            assert second and second["GIT_AUTHOR_NAME"] == "bob"
            other = await get_github_user_git_identity(
                "other", allowed_ids=None, access_token="a"
            )
            assert other and other["GIT_AUTHOR_NAME"] == "cara"
            invalidate_user_provider_cache(_USER, "github")
            refreshed = await get_github_user_git_identity(
                _USER, allowed_ids=None, access_token="a"
            )
            assert refreshed and refreshed["GIT_AUTHOR_NAME"] == "renamed"
            assert (
                await get_github_user_git_identity(
                    "other", allowed_ids=None, access_token="a"
                )
                == other
            )
            assert get.await_count == 5

    @pytest.mark.asyncio(loop_scope="session")
    async def test_the_profile_becomes_the_commit_identity(self):
        get = AsyncMock(
            return_value=self._response(
                200, {"name": "Ada", "email": None, "id": 7, "login": "ada"}
            )
        )
        with (
            patch(
                "backend.copilot.integration_creds.get_provider_token",
                AsyncMock(return_value="tok"),
            ),
            patch("backend.copilot.integration_creds._GITHUB_API.get", get),
        ):
            identity = await get_github_user_git_identity(_USER, allowed_ids=None)
        assert identity == {
            "GIT_AUTHOR_NAME": "Ada",
            "GIT_AUTHOR_EMAIL": "7+ada@users.noreply.github.com",
            "GIT_COMMITTER_NAME": "Ada",
            "GIT_COMMITTER_EMAIL": "7+ada@users.noreply.github.com",
        }
        url = get.await_args.args[0]
        assert url == "https://api.github.com/user"
        assert get.await_args.kwargs["headers"]["Authorization"] == "token tok"

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize("failure", ["status", "raise"])
    async def test_a_failed_lookup_yields_no_identity(self, failure):
        get = (
            AsyncMock(return_value=self._response(401, {}))
            if failure == "status"
            else AsyncMock(side_effect=ValueError("blocked address"))
        )
        with (
            patch(
                "backend.copilot.integration_creds.get_provider_token",
                AsyncMock(return_value="tok"),
            ),
            patch("backend.copilot.integration_creds._GITHUB_API.get", get),
        ):
            assert await get_github_user_git_identity(_USER, allowed_ids=None) is None


class TestExpertGrantsNarrowTheLookup:
    """An expert's box is handed only the credentials granted to that expert;
    a personal chat (``allowed_ids=None``) keeps choosing among all of them."""

    granted = _github_oauth("granted", "tok-granted", ["repo"])
    # Ranks first for these scopes, so it would win if the filter ran late.
    ungranted = _github_oauth("ungranted", "tok-ungranted", ["repo", "read:org"])
    scopes = frozenset({"repo", "read:org"})

    def _manager(self, creds: list) -> MagicMock:
        manager = MagicMock()
        manager.store.get_creds_by_provider = AsyncMock(return_value=creds)
        manager.refresh_if_needed = AsyncMock(side_effect=lambda _u, c, **_k: c)
        return manager

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize(
        "allowed_ids, pick, expected",
        [
            (frozenset({"granted"}), None, "tok-granted"),
            (frozenset(), None, None),
            (frozenset({"something-else"}), None, None),
            (frozenset({"granted"}), "ungranted", None),
            (None, None, "tok-ungranted"),
        ],
        ids=["granted", "no grants", "other grant", "ungranted pick", "personal"],
    )
    async def test_only_a_granted_credential_is_handed_over(
        self, allowed_ids, pick, expected
    ):
        manager = self._manager([self.ungranted, self.granted])
        with patch("backend.copilot.integration_creds._manager", manager):
            credential_id = await get_provider_credential_id(
                _USER, _PROVIDER, self.scopes, pick, allowed_ids=allowed_ids
            )
            token = await get_provider_token(
                _USER, _PROVIDER, self.scopes, pick, allowed_ids=allowed_ids
            )
        assert token == expected
        assert credential_id == (expected and expected.removeprefix("tok-"))

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_system_credential_is_never_filtered(self):
        manager = self._manager([self.ungranted])
        with (
            patch("backend.copilot.integration_creds._manager", manager),
            patch(
                "backend.copilot.integration_creds.is_system_credential",
                lambda credential_id: credential_id == "ungranted",
            ),
        ):
            token = await get_provider_token(_USER, _PROVIDER, allowed_ids=frozenset())
        assert token == "tok-ungranted"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_the_owners_cached_token_is_not_served_to_an_expert(self):
        """And a revoke applies on the next command: each grant set has its
        own cache entry."""
        manager = self._manager([self.ungranted])
        with patch("backend.copilot.integration_creds._manager", manager):
            assert (
                await get_provider_token(_USER, _PROVIDER, allowed_ids=None)
                == "tok-ungranted"
            )
            assert (
                await get_provider_token(
                    _USER, _PROVIDER, allowed_ids=frozenset({"ungranted"})
                )
                == "tok-ungranted"
            )
            assert (
                await get_provider_token(_USER, _PROVIDER, allowed_ids=frozenset())
                is None
            )

    @pytest.mark.asyncio(loop_scope="session")
    async def test_the_env_and_the_placeholders_carry_only_the_grant(self):
        manager = self._manager([self.ungranted, self.granted])
        granted = frozenset({"granted"})
        scoped = {_PROVIDER: self.scopes}
        with patch("backend.copilot.integration_creds._manager", manager):
            env = await get_integration_env_vars(_USER, scoped, allowed_ids=granted)
            grants = await placeholder_grants(_USER, scoped, allowed_ids=granted)
            nothing = await get_integration_env_vars(_USER, allowed_ids=frozenset())
            no_grants = await placeholder_grants(_USER, allowed_ids=frozenset())
        assert env["GH_TOKEN"] == env["GITHUB_TOKEN"] == "tok-granted"
        assert "tok-ungranted" not in env.values()
        assert grants[_PROVIDER] == "granted"
        assert nothing == {} and no_grants == {}

    @pytest.mark.asyncio(loop_scope="session")
    async def test_the_git_identity_is_looked_up_under_the_experts_grants(self):
        lookup = AsyncMock(return_value=None)
        with patch("backend.copilot.integration_creds.get_provider_token", lookup):
            await get_github_user_git_identity(_USER, allowed_ids=None)
            await get_github_user_git_identity(
                _USER, allowed_ids=frozenset({"granted"})
            )
        # Two lookups: the owner's cached "not connected" does not answer for
        # the expert, nor would the owner's identity.
        assert [c.kwargs["allowed_ids"] for c in lookup.await_args_list] == [
            None,
            frozenset({"granted"}),
        ]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_expert_allowed_ids_reads_the_grants_for_an_expert_only(self):
        db = MagicMock()
        db.expert_allowed_credential_ids = AsyncMock(return_value=["granted"])
        with patch("backend.copilot.integration_creds.experts_db", return_value=db):
            assert await expert_allowed_ids(_USER, None) is None
            assert await expert_allowed_ids(_USER, "expert-1") == frozenset({"granted"})
        db.expert_allowed_credential_ids.assert_awaited_once_with(_USER, "expert-1")
