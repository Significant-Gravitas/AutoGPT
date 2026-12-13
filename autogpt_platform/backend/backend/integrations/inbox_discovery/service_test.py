"""Tests for inbox discovery orchestration, Redis caching, and PostHog analytics."""

import asyncio
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.data.model import OAuth2Credentials
from backend.integrations.credential_scope import (
    credential_organization_id,
    credential_scope,
)
from backend.integrations.inbox_discovery import service
from backend.integrations.inbox_discovery.models import (
    InboxMessageHeader,
    InboxScanStats,
)
from backend.integrations.providers import ProviderName
from backend.util.posthog_events import PostHogEvent


class _FakeRedis:
    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.sets: dict[str, set[str]] = {}
        self.expiries: dict[str, int] = {}

    async def get(self, key: str) -> str | None:
        # A real read is a round trip, so concurrent callers interleave here.
        await asyncio.sleep(0)
        return self.store.get(key)

    async def set(
        self, key: str, value: str, *, ex: int | None = None, nx: bool = False
    ) -> bool:
        if nx and key in self.store:
            return False
        self.store[key] = value
        return True

    async def delete(self, key: str) -> int:
        removed = self.store.pop(key, None) is not None
        removed = self.sets.pop(key, None) is not None or removed
        return 1 if removed else 0

    async def sadd(self, key: str, *values: str) -> int:
        members = self.sets.setdefault(key, set())
        before = len(members)
        members.update(values)
        return len(members) - before

    async def smembers(self, key: str) -> frozenset[str]:
        return frozenset(self.sets.get(key, ()))

    async def expire(self, key: str, time: int) -> bool:
        self.expiries[key] = time
        return key in self.sets or key in self.store


def _make_oauth_cred(
    provider: ProviderName, scopes: list[str], username: str = "nick@agpt.co"
) -> OAuth2Credentials:
    return OAuth2Credentials(
        id=f"cred-{provider.value}",
        provider=provider.value,
        title=provider.value,
        username=username,
        access_token=SecretStr("tok-secret"),
        refresh_token=None,
        access_token_expires_at=None,
        refresh_token_expires_at=None,
        scopes=scopes,
    )


def _make_creds_manager(
    by_provider: dict[ProviderName, list[OAuth2Credentials]],
) -> MagicMock:
    mgr = MagicMock()
    mgr.store = MagicMock()

    async def get_by_provider(user_id: str, provider: ProviderName):
        return by_provider.get(provider, [])

    async def get_cred(user_id: str, cred_id: str):
        for creds in by_provider.values():
            for c in creds:
                if c.id == cred_id:
                    return c
        return None

    mgr.store.get_creds_by_provider = AsyncMock(side_effect=get_by_provider)
    mgr.get = AsyncMock(side_effect=get_cred)
    return mgr


@pytest.mark.asyncio
async def test_discover_merges_google_then_microsoft_and_tracks_pii_free_posthog():
    redis = _FakeRedis()
    google_cred = _make_oauth_cred(
        ProviderName.GOOGLE, ["https://www.googleapis.com/auth/gmail.readonly"]
    )
    msft_cred = _make_oauth_cred(
        ProviderName.MICROSOFT, ["https://graph.microsoft.com/Mail.Read"]
    )
    mgr = _make_creds_manager(
        {ProviderName.GOOGLE: [google_cred], ProviderName.MICROSOFT: [msft_cred]}
    )

    gmail_headers = [
        InboxMessageHeader(
            from_email="GitHub <notifications@github.com>",
            subject="Pull request #16759",
        ),
        InboxMessageHeader(
            from_email="Vercel <no-reply@vercel.com>",
            subject="Deployment failed",
        ),
    ]
    msft_headers = [
        InboxMessageHeader(
            from_name="Slack",
            from_email="billing@slack.com",
            subject="Your Slack invoice is ready",
        ),
    ]

    with (
        patch.object(service, "is_feature_enabled", AsyncMock(return_value=True)),
        patch.object(
            service,
            "scan_gmail_inbox",
            AsyncMock(
                return_value=(
                    gmail_headers,
                    InboxScanStats(
                        queries_run=35, messages_inspected=2, duration_ms=420
                    ),
                )
            ),
        ) as mock_gmail,
        patch.object(
            service,
            "scan_microsoft_inbox",
            AsyncMock(
                return_value=(
                    msft_headers,
                    InboxScanStats(
                        queries_run=30, messages_inspected=1, duration_ms=510
                    ),
                )
            ),
        ) as mock_msft,
        patch.object(service.product_analytics, "track") as mock_track,
    ):
        res1 = await service.discover_inbox_tools(
            "user-1", provider="google", creds_manager=mgr, redis=redis
        )
        assert res1 is not None
        assert res1.scanned_providers == ["google"]
        assert {t.slug for t in res1.detected_tools} == {"github"}
        assert {u.slug for u in res1.unsupported_tools} == {"vercel"}

        # Repeat call for Google hits cache without re-scanning.
        res1_cached = await service.discover_inbox_tools(
            "user-1", provider="google", creds_manager=mgr, redis=redis
        )
        assert res1_cached is not None
        assert mock_gmail.await_count == 1

        # Later connecting Microsoft scans Microsoft and merges into the same cache entry.
        res2 = await service.discover_inbox_tools(
            "user-1", provider="microsoft", creds_manager=mgr, redis=redis
        )
        assert res2 is not None
        assert res2.scanned_providers == ["google", "microsoft"]
        assert {t.slug for t in res2.detected_tools} == {"github", "slack"}
        assert {u.slug for u in res2.unsupported_tools} == {"vercel"}
        assert mock_msft.await_count == 1

        # Helpers read straight from Redis cache.
        names = await service.get_detected_tool_display_names("user-1", redis=redis)
        assert set(names) == {"GitHub", "Slack"}
        native = await service.get_detected_native_tools("user-1", redis=redis)
        assert {t.native_provider for t in native} == {"github", "slack"}

        # PostHog gets counts only: no tool name, address or subject.
        assert mock_track.call_count == 2
        event_user, event_name, props = mock_track.call_args_list[-1].args
        assert event_user == "user-1"
        assert event_name == PostHogEvent.INBOX_TOOLS_DISCOVERED
        assert props["mail_provider"] == "both"
        assert props["detected_supported_count"] == 2
        assert props["detected_native_count"] == 2
        assert props["detected_unsupported_count"] == 1
        serialized_props = str(props)
        for read_from_the_mailbox in (
            "github",
            "slack",
            "vercel",
            "nick@agpt.co",
            "Pull request #16759",
        ):
            assert read_from_the_mailbox not in serialized_props


@pytest.mark.asyncio
async def test_a_scan_that_finishes_during_another_providers_scan_keeps_both():
    redis = _FakeRedis()
    google_cred = _make_oauth_cred(
        ProviderName.GOOGLE, ["https://www.googleapis.com/auth/gmail.readonly"]
    )
    mgr = _make_creds_manager({ProviderName.GOOGLE: [google_cred]})
    microsoft_result = service.classify_inbox_headers(
        [
            InboxMessageHeader(
                from_name="Slack",
                from_email="billing@slack.com",
                subject="Your Slack invoice is ready",
            )
        ],
        source="microsoft",
        user_email="nick@agpt.co",
        stats=InboxScanStats(queries_run=30, messages_inspected=1, duration_ms=510),
    )

    async def gmail_scan_while_microsoft_lands(token, client=None):
        await service._write_cached_inbox_discovery(
            "user-1", microsoft_result, redis=redis
        )
        return (
            [
                InboxMessageHeader(
                    from_email="GitHub <notifications@github.com>",
                    subject="Pull request #16759",
                )
            ],
            InboxScanStats(queries_run=35, messages_inspected=1, duration_ms=420),
        )

    with (
        patch.object(service, "is_feature_enabled", AsyncMock(return_value=True)),
        patch.object(
            service,
            "scan_gmail_inbox",
            AsyncMock(side_effect=gmail_scan_while_microsoft_lands),
        ),
        patch.object(service.product_analytics, "track"),
    ):
        result = await service.discover_inbox_tools(
            "user-1", provider="google", creds_manager=mgr, redis=redis
        )

    stored = await service.get_cached_inbox_discovery("user-1", redis=redis)
    for found in (result, stored):
        assert found is not None
        assert set(found.scanned_providers) == {"google", "microsoft"}
        assert {t.slug for t in found.detected_tools} == {"github", "slack"}


class _ReadsFailAfter(_FakeRedis):
    def __init__(self, good_reads: int) -> None:
        super().__init__()
        self.good_reads = good_reads

    async def get(self, key: str) -> str | None:
        if self.good_reads <= 0:
            raise ConnectionError("read timed out")
        self.good_reads -= 1
        return await super().get(key)


def _google_result(*headers: InboxMessageHeader):
    return service.classify_inbox_headers(
        list(headers),
        source="google",
        user_email="nick@agpt.co",
        stats=InboxScanStats(queries_run=35, messages_inspected=1, duration_ms=420),
    )


@pytest.mark.asyncio
async def test_a_failed_re_read_writes_nothing_over_a_newer_entry():
    redis = _ReadsFailAfter(good_reads=1)
    msft_cred = _make_oauth_cred(
        ProviderName.MICROSOFT, ["https://graph.microsoft.com/Mail.Read"]
    )
    mgr = _make_creds_manager({ProviderName.MICROSOFT: [msft_cred]})
    github = InboxMessageHeader(
        from_email="GitHub <notifications@github.com>",
        subject="Pull request #16759",
    )
    before = _google_result(github)
    newer = _google_result(
        github,
        InboxMessageHeader(
            from_email="Linear <notifications@linear.app>",
            subject="Issue assigned to you",
        ),
    )
    await service._write_cached_inbox_discovery("user-1", before, redis=redis)

    async def microsoft_scan_while_google_rescans(token, client=None):
        await service._write_cached_inbox_discovery("user-1", newer, redis=redis)
        return (
            [
                InboxMessageHeader(
                    from_name="Slack",
                    from_email="billing@slack.com",
                    subject="Your Slack invoice is ready",
                )
            ],
            InboxScanStats(queries_run=30, messages_inspected=1, duration_ms=510),
        )

    with (
        patch.object(service, "is_feature_enabled", AsyncMock(return_value=True)),
        patch.object(
            service,
            "scan_microsoft_inbox",
            AsyncMock(side_effect=microsoft_scan_while_google_rescans),
        ),
        patch.object(service.product_analytics, "track"),
    ):
        result = await service.discover_inbox_tools(
            "user-1", provider="microsoft", creds_manager=mgr, redis=redis
        )

    assert result is not None
    assert set(result.scanned_providers) == {"google", "microsoft"}
    assert {t.slug for t in result.detected_tools} == {"github", "slack"}
    stored = service.InboxDiscoveryResult.model_validate_json(
        redis.store[service._cache_key("user-1")]
    )
    assert {t.slug for t in stored.detected_tools} == {"github", "linear"}


@pytest.mark.asyncio
async def test_no_scan_while_the_interview_flag_is_off():
    redis = _FakeRedis()
    mgr = _make_creds_manager({})
    flag = AsyncMock(return_value=False)
    with patch.object(service, "is_feature_enabled", flag):
        res = await service.discover_inbox_tools(
            "user-off", provider="google", creds_manager=mgr, redis=redis
        )
    assert res is None
    assert redis.store == {}
    flag.assert_awaited_once_with(
        service.Flag.ONBOARDING_INTERVIEW, "user-off", default=False
    )


@pytest.mark.asyncio
async def test_no_scan_while_the_interview_flag_cannot_be_read():
    redis = _FakeRedis()
    google_cred = _make_oauth_cred(
        ProviderName.GOOGLE, ["https://www.googleapis.com/auth/gmail.readonly"]
    )
    mgr = _make_creds_manager({ProviderName.GOOGLE: [google_cred]})
    scan = AsyncMock()
    with (
        patch.object(
            service,
            "is_feature_enabled",
            AsyncMock(side_effect=RuntimeError("flags unavailable")),
        ),
        patch.object(service, "scan_gmail_inbox", scan),
    ):
        res = await service.discover_inbox_tools(
            "user-1", provider="google", creds_manager=mgr, redis=redis
        )
    assert res is None
    scan.assert_not_awaited()
    assert redis.store == {}


@pytest.mark.asyncio
async def test_discover_does_not_cache_empty_partial_failure():
    redis = _FakeRedis()
    msft_cred = _make_oauth_cred(ProviderName.MICROSOFT, ["Mail.Read"])
    mgr = _make_creds_manager({ProviderName.MICROSOFT: [msft_cred]})

    with (
        patch.object(service, "is_feature_enabled", AsyncMock(return_value=True)),
        patch.object(
            service,
            "scan_microsoft_inbox",
            AsyncMock(
                return_value=(
                    [],
                    InboxScanStats(queries_run=4, messages_inspected=0, partial=True),
                )
            ),
        ),
        patch.object(service.product_analytics, "track") as mock_track,
    ):
        res = await service.discover_inbox_tools(
            "user-err", provider="microsoft", creds_manager=mgr, redis=redis
        )

    assert res is None
    assert service._cache_key("user-err") not in redis.store
    mock_track.assert_not_called()


@pytest.mark.asyncio
async def test_a_partial_scan_keeps_its_tools_and_is_scanned_again_on_the_next_discovery():
    redis = _FakeRedis()
    msft_cred = _make_oauth_cred(ProviderName.MICROSOFT, ["Mail.Read"])
    mgr = _make_creds_manager({ProviderName.MICROSOFT: [msft_cred]})
    scan = AsyncMock(
        side_effect=[
            (
                [
                    InboxMessageHeader(
                        from_name="Slack",
                        from_email="billing@slack.com",
                        subject="Your Slack invoice is ready",
                    )
                ],
                InboxScanStats(queries_run=4, messages_inspected=1, partial=True),
            ),
            (
                [
                    InboxMessageHeader(
                        from_email="Linear <notifications@linear.app>",
                        subject="Issue assigned to you",
                    )
                ],
                InboxScanStats(queries_run=30, messages_inspected=1),
            ),
        ]
    )

    with (
        patch.object(service, "is_feature_enabled", AsyncMock(return_value=True)),
        patch.object(service, "scan_microsoft_inbox", scan),
        patch.object(service.product_analytics, "track"),
    ):
        cut_short = await service.discover_inbox_tools(
            "user-1", provider="microsoft", creds_manager=mgr, redis=redis
        )
        _, kept = await service.get_detected_tools("user-1", redis=redis)
        rescanned = await service.discover_inbox_tools(
            "user-1", provider="microsoft", creds_manager=mgr, redis=redis
        )
        settled = await service.discover_inbox_tools(
            "user-1", provider="microsoft", creds_manager=mgr, redis=redis
        )

    assert cut_short is not None
    assert [t.slug for t in kept] == ["slack"]
    assert scan.await_count == 2
    for found in (rescanned, settled):
        assert found is not None
        assert {t.slug for t in found.detected_tools} == {"slack", "linear"}
        assert found.stats.partial is False


@pytest.mark.asyncio
async def test_discover_uses_in_memory_credentials_without_stored_connection():
    redis = _FakeRedis()
    google_cred = _make_oauth_cred(
        ProviderName.GOOGLE, ["https://www.googleapis.com/auth/gmail.readonly"]
    )
    mgr = _make_creds_manager({})
    gmail_headers = [
        InboxMessageHeader(
            from_email="Linear <notifications@linear.app>",
            subject="Issue assigned to you",
        ),
    ]

    with (
        patch.object(service, "is_feature_enabled", AsyncMock(return_value=True)),
        patch.object(
            service,
            "scan_gmail_inbox",
            AsyncMock(
                return_value=(
                    gmail_headers,
                    InboxScanStats(
                        queries_run=10, messages_inspected=1, duration_ms=180
                    ),
                )
            ),
        ) as mock_gmail,
        patch.object(service.product_analytics, "track"),
    ):
        res = await service.discover_inbox_tools(
            "user-no-refresh",
            provider="google",
            trigger="sign_in",
            credentials=google_cred,
            creds_manager=mgr,
            redis=redis,
        )

    assert res is not None
    assert res.scanned_providers == ["google"]
    assert {t.slug for t in res.detected_tools} == {"linear"}
    mock_gmail.assert_awaited_once()
    assert mock_gmail.await_args.args[0] == "tok-secret"
    mgr.store.get_creds_by_provider.assert_not_awaited()
    assert service._cache_key("user-no-refresh") in redis.store


@pytest.mark.asyncio
async def test_trigger_inbox_discovery_in_background_filters_provider_and_scopes():
    with patch.object(service, "discover_inbox_tools", AsyncMock()) as mock_discover:
        assert service.trigger_inbox_discovery_in_background("u1", "github") is None
        assert (
            service.trigger_inbox_discovery_in_background(
                "u1", "google", scopes=["openid", "email"]
            )
            is None
        )
        assert (
            service.trigger_inbox_discovery_in_background(
                "u1", "microsoft", scopes=["User.Read"]
            )
            is None
        )

        task = service.trigger_inbox_discovery_in_background(
            "u1", "microsoft", scopes=["https://graph.microsoft.com/Mail.Read"]
        )
        assert task is not None
        await task
        mock_discover.assert_awaited_once_with(
            "u1", provider="microsoft", trigger="connect", credentials=None
        )

        google_cred = _make_oauth_cred(
            ProviderName.GOOGLE, ["https://www.googleapis.com/auth/gmail.readonly"]
        )
        task2 = service.trigger_inbox_discovery_in_background(
            "u2", "google", trigger="sign_in", credentials=google_cred
        )
        assert task2 is not None
        await task2
        assert mock_discover.await_args_list[-1].kwargs["credentials"] is google_cred


@pytest.mark.asyncio
async def test_dismiss_detected_tool_excludes_it_from_all_lookups():
    redis = _FakeRedis()
    google_cred = _make_oauth_cred(
        ProviderName.GOOGLE, ["https://www.googleapis.com/auth/gmail.readonly"]
    )
    mgr = _make_creds_manager({ProviderName.GOOGLE: [google_cred]})
    gmail_headers = [
        InboxMessageHeader(
            from_email="GitHub <notifications@github.com>",
            subject="Pull request #1",
        ),
        InboxMessageHeader(
            from_email="Linear <notifications@linear.app>",
            subject="Issue assigned",
        ),
    ]

    with (
        patch.object(service, "is_feature_enabled", AsyncMock(return_value=True)),
        patch.object(
            service,
            "scan_gmail_inbox",
            AsyncMock(
                return_value=(
                    gmail_headers,
                    InboxScanStats(queries_run=5, messages_inspected=2, duration_ms=50),
                )
            ),
        ),
        patch.object(service.product_analytics, "track"),
    ):
        await service.discover_inbox_tools(
            "user-dismiss", provider="google", creds_manager=mgr, redis=redis
        )

    assert await service.dismiss_detected_tool("user-dismiss", "Linear", redis=redis)
    assert await service.get_dismissed_tool_slugs("user-dismiss", redis=redis) == {
        "linear"
    }
    assert await service.get_detected_tool_display_names(
        "user-dismiss", redis=redis
    ) == ["GitHub"]
    native = await service.get_detected_native_tools("user-dismiss", redis=redis)
    assert [t.slug for t in native] == ["github"]
    _, remaining = await service.get_detected_tools("user-dismiss", redis=redis)
    assert [t.slug for t in remaining] == ["github"]


class _BothCallersMeetRedis(_FakeRedis):
    """Holds each of the first two callers at its first call until the other
    has made one too. A read takes its value before the wait and a write
    lands after it, so two read-modify-writes would both read the empty set
    and one of their writes would be lost. Later callers pass straight
    through."""

    def __init__(self) -> None:
        super().__init__()
        self._both_arrived = asyncio.Barrier(2)
        self._arrived: set[asyncio.Task[object]] = set()

    async def _meet(self) -> None:
        task = asyncio.current_task()
        if task is None or task in self._arrived or len(self._arrived) == 2:
            return
        self._arrived.add(task)
        async with asyncio.timeout(5):
            await self._both_arrived.wait()

    async def get(self, key: str) -> str | None:
        value = await super().get(key)
        await self._meet()
        return value

    async def smembers(self, key: str) -> frozenset[str]:
        members = await super().smembers(key)
        await self._meet()
        return members

    async def set(
        self, key: str, value: str, *, ex: int | None = None, nx: bool = False
    ) -> bool:
        await self._meet()
        return await super().set(key, value, ex=ex, nx=nx)

    async def sadd(self, key: str, *values: str) -> int:
        await self._meet()
        return await super().sadd(key, *values)


@pytest.mark.asyncio
async def test_two_dismissals_at_once_both_land():
    redis = _BothCallersMeetRedis()

    results = await asyncio.gather(
        service.dismiss_detected_tool("user-1", "linear", redis=redis),
        service.dismiss_detected_tool("user-1", "github", redis=redis),
    )

    assert results == [True, True]
    assert await service.get_dismissed_tool_slugs("user-1", redis=redis) == {
        "linear",
        "github",
    }
    assert redis.expiries[service._dismissed_key("user-1")] == (
        service.CACHE_TTL_SECONDS
    )


@pytest.mark.asyncio
async def test_a_slug_the_catalog_cannot_detect_is_not_stored():
    redis = _FakeRedis()

    assert not await service.dismiss_detected_tool(
        "user-1", "not-a-catalog-tool", redis=redis
    )

    assert await service.get_dismissed_tool_slugs("user-1", redis=redis) == set()
    assert redis.sets == {}


# --------------- per organization --------------- #

PERSONAL_ORG = "org-personal"
GITHUB = InboxMessageHeader(
    from_email="GitHub <notifications@github.com>", subject="Pull request #1"
)
LINEAR = InboxMessageHeader(
    from_email="Linear <notifications@linear.app>", subject="Issue assigned"
)


@pytest.fixture
def personal_organization(monkeypatch: pytest.MonkeyPatch) -> None:
    """The test user's personal organization is PERSONAL_ORG; any other one
    is a team organization."""

    async def is_personal_scope(user_id: str) -> bool:
        return credential_organization_id() in (None, PERSONAL_ORG)

    monkeypatch.setattr(
        service._creds_manager.store, "is_personal_scope", is_personal_scope
    )


@contextmanager
def _scanning(
    scan: Callable[..., Awaitable[tuple[list[InboxMessageHeader], InboxScanStats]]],
) -> Iterator[AsyncMock]:
    """Gmail scans answered by *scan*; yields the stand-in scanner."""
    with (
        patch.object(service, "is_feature_enabled", AsyncMock(return_value=True)),
        patch.object(
            service, "scan_gmail_inbox", AsyncMock(side_effect=scan)
        ) as scanner,
        patch.object(service.product_analytics, "track"),
    ):
        yield scanner


async def _finds_github(token: str, client=None):
    return [GITHUB], InboxScanStats(queries_run=1, messages_inspected=1)


async def _discover(redis: _FakeRedis, user_id: str = "user-1") -> None:
    """A scan of the Gmail inbox connected in the organization this runs in."""
    mailbox = _make_oauth_cred(
        ProviderName.GOOGLE, ["https://www.googleapis.com/auth/gmail.readonly"]
    )
    await service.discover_inbox_tools(
        user_id,
        provider="google",
        creds_manager=_make_creds_manager({ProviderName.GOOGLE: [mailbox]}),
        redis=redis,
    )


async def _detected(redis: _FakeRedis, user_id: str = "user-1") -> list[str]:
    _, tools = await service.get_detected_tools(user_id, redis=redis)
    return [tool.slug for tool in tools]


@pytest.mark.asyncio
async def test_what_a_team_organization_s_mailbox_shows_stays_in_that_organization(
    personal_organization: None,
):
    redis = _FakeRedis()
    with _scanning(_finds_github), credential_scope("org-team-a"):
        await _discover(redis)
        assert await _detected(redis) == ["github"]

    for elsewhere in (PERSONAL_ORG, None, "org-team-b"):
        with credential_scope(elsewhere):
            assert await _detected(redis) == [], elsewhere


@pytest.mark.asyncio
async def test_a_dismissal_applies_only_in_its_organization(
    personal_organization: None,
):
    redis = _FakeRedis()
    with _scanning(_finds_github):
        for organization_id in (PERSONAL_ORG, "org-team-a"):
            with credential_scope(organization_id):
                await _discover(redis)

    with credential_scope("org-team-a"):
        assert await service.dismiss_detected_tool("user-1", "github", redis=redis)
        assert await _detected(redis) == []
    with credential_scope(PERSONAL_ORG):
        assert await service.get_dismissed_tool_slugs("user-1", redis=redis) == set()
        assert await _detected(redis) == ["github"]


@pytest.mark.asyncio
async def test_the_personal_organization_keeps_the_keys_from_before_organizations(
    personal_organization: None,
):
    """What an account stored under the person alone still applies in their
    personal organization, and what is found or dismissed there is stored
    the same way: nothing changes for an account with organizations off."""
    redis = _FakeRedis()
    redis.store["inbox-tool-discovery:user-1"] = _google_result(
        GITHUB, LINEAR
    ).model_dump_json()
    redis.sets["inbox-tool-discovery:dismissed-set:user-1"] = {"linear"}

    for organization_id in (None, PERSONAL_ORG):
        with credential_scope(organization_id):
            assert await _detected(redis) == ["github"]

    with _scanning(_finds_github), credential_scope(PERSONAL_ORG):
        await _discover(redis, user_id="user-2")
        assert await service.dismiss_detected_tool("user-2", "github", redis=redis)
    assert "inbox-tool-discovery:user-2" in redis.store
    assert redis.sets["inbox-tool-discovery:dismissed-set:user-2"] == {"github"}


@pytest.mark.asyncio
async def test_nothing_is_read_or_written_while_the_personal_organization_cant_be_told(
    monkeypatch: pytest.MonkeyPatch,
):
    """A guessed key could file a result or a dismissal where the next read
    doesn't look, so while the lookup fails nothing is scanned, stored or
    shown, in the personal organization or a team one."""

    async def lookup_fails(user_id: str) -> bool:
        raise ConnectionError("database unavailable")

    monkeypatch.setattr(service._creds_manager.store, "is_personal_scope", lookup_fails)
    redis = _FakeRedis()
    before = {"inbox-tool-discovery:user-1": _google_result(GITHUB).model_dump_json()}
    redis.store.update(before)

    with _scanning(_finds_github) as scanner:
        for organization_id in (PERSONAL_ORG, "org-team-a"):
            with credential_scope(organization_id):
                await _discover(redis)
                assert not await service.dismiss_detected_tool(
                    "user-1", "github", redis=redis
                )
                assert await _detected(redis) == [], organization_id

    scanner.assert_not_awaited()
    assert redis.store == before
    assert redis.sets == {}


@pytest.mark.asyncio
async def test_a_scan_runs_while_another_organization_s_scan_is_under_way(
    personal_organization: None,
):
    """Each organization's mailbox is its own, so a scan under way in one
    doesn't stop the scan of another's."""
    redis = _FakeRedis()
    team_a_scanning = asyncio.Event()
    team_a_may_finish = asyncio.Event()

    async def scan(token: str, client=None):
        if credential_organization_id() == "org-team-a":
            team_a_scanning.set()
            await team_a_may_finish.wait()
        return await _finds_github(token)

    with _scanning(scan):
        with credential_scope("org-team-a"):
            team_a = asyncio.create_task(_discover(redis))
        try:
            async with asyncio.timeout(5):
                await team_a_scanning.wait()
            with credential_scope("org-team-b"):
                await _discover(redis)
                assert await _detected(redis) == ["github"]
        finally:
            team_a_may_finish.set()
            async with asyncio.timeout(5):
                await team_a
