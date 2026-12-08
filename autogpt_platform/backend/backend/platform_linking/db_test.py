"""Unit tests for platform_linking DB operations."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.data import lease_holder
from backend.data.lease_holder import (
    LeaseHolder,
    LeaseRoutingUnavailable,
    WrongLeaseHolder,
    named_lease,
)
from backend.data.workspace_scope import WorkspaceAccessDeniedError, WorkspaceScope
from backend.platform_linking import db as platform_link_db
from backend.util.exceptions import (
    LinkAlreadyExistsError,
    LinkFlowMismatchError,
    LinkTokenExpiredError,
    NotAuthorizedError,
    NotFoundError,
)

from .db import (
    LINK_TOKEN_RETENTION_HOURS,
    acquire_platform_link_lease,
    cleanup_expired_platform_link_tokens,
    confirm_server_link,
    confirm_user_link,
    create_server_link_token,
    create_user_link_token,
    delete_server_link,
    delete_user_link,
    fetch_workspace_artifact,
    find_server_link_owner,
    find_server_link_owner_for_sender,
    find_user_link_owner,
    get_link_token_info,
    get_link_token_status,
    is_platform_link_lease_active,
    mask_email,
    refresh_server_link_name,
    release_platform_link_lease,
    resolve_server_link,
    resolve_user_link,
)
from .models import (
    CreateLinkTokenRequest,
    CreateUserLinkTokenRequest,
    LinkType,
    Platform,
)


@asynccontextmanager
async def _fake_transaction():
    # Avoids Prisma's tx binding asyncio primitives to the wrong loop in tests.
    yield MagicMock()


# ── Link owners ──────────────────────────────────────────────────────


class TestLinkOwnerOfAClosedAccount:
    """With open_only, a closed account's link counts as unlinked, checked in
    the same DB-manager call so the bot path pays no extra round trip."""

    @pytest.fixture
    def links(self):
        with (
            patch("backend.platform_linking.db.PlatformLink") as server,
            patch("backend.platform_linking.db.PlatformUserLink") as user,
        ):
            server.prisma.return_value.find_first = AsyncMock(
                return_value=MagicMock(userId="u-closed")
            )
            user.prisma.return_value.find_unique = AsyncMock(
                return_value=MagicMock(userId="u-closed")
            )
            yield

    @pytest.mark.asyncio
    async def test_open_only_hides_a_closed_owner(self, links):
        with patch(
            "backend.platform_linking.db.is_account_closed",
            new=AsyncMock(return_value=True),
        ) as closed:
            server = await find_server_link_owner("DISCORD", "g1", open_only=True)
            user = await find_user_link_owner("DISCORD", "pu1", open_only=True)

        assert server is None and user is None
        assert closed.await_args_list == [(("u-closed",),), (("u-closed",),)]

    @pytest.mark.asyncio
    async def test_open_only_keeps_an_open_owner(self, links):
        with patch(
            "backend.platform_linking.db.is_account_closed",
            new=AsyncMock(return_value=False),
        ):
            server = await find_server_link_owner("DISCORD", "g1", open_only=True)
            user = await find_user_link_owner("DISCORD", "pu1", open_only=True)

        assert server == "u-closed" and user == "u-closed"

    @pytest.mark.asyncio
    async def test_without_open_only_the_closed_check_is_skipped(self, links):
        with patch(
            "backend.platform_linking.db.is_account_closed", new=AsyncMock()
        ) as closed:
            server = await find_server_link_owner("DISCORD", "g1")
            user = await find_user_link_owner("DISCORD", "pu1")

        assert server == "u-closed" and user == "u-closed"
        closed.assert_not_awaited()


# ── Resolve ──────────────────────────────────────────────────────────


class TestResolve:
    @pytest.mark.asyncio
    async def test_server_owner_requires_exact_sender(self):
        with patch("backend.platform_linking.db.PlatformLink") as mock_link:
            mock_link.prisma.return_value.find_first = AsyncMock(return_value=None)
            owner = await find_server_link_owner_for_sender(
                "DISCORD", "g1", "different-user"
            )
        assert owner is None
        mock_link.prisma.return_value.find_first.assert_awaited_once_with(
            where={
                "platform": "DISCORD",
                "platformServerId": "g1",
                "ownerPlatformUserId": "different-user",
            }
        )

    @pytest.mark.asyncio
    async def test_server_linked(self):
        with patch("backend.platform_linking.db.PlatformLink") as mock_link:
            mock_link.prisma.return_value.find_first = AsyncMock(
                return_value=MagicMock(userId="u-123")
            )
            result = await resolve_server_link("DISCORD", "g1")
        assert result.linked is True

    @pytest.mark.asyncio
    async def test_server_unlinked(self):
        with patch("backend.platform_linking.db.PlatformLink") as mock_link:
            mock_link.prisma.return_value.find_first = AsyncMock(return_value=None)
            result = await resolve_server_link("DISCORD", "g1")
        assert result.linked is False

    @pytest.mark.asyncio
    async def test_user_linked(self):
        with patch("backend.platform_linking.db.PlatformUserLink") as mock_user_link:
            mock_user_link.prisma.return_value.find_unique = AsyncMock(
                return_value=MagicMock(userId="u-xyz")
            )
            result = await resolve_user_link("DISCORD", "pu1")
        assert result.linked is True

    @pytest.mark.asyncio
    async def test_user_linked_with_account_hint_masks_the_email(self):
        with patch("backend.platform_linking.db.PlatformUserLink") as mock_user_link:
            find = AsyncMock(
                return_value=MagicMock(
                    userId="u-xyz", User=MagicMock(email="bently@agpt.co")
                )
            )
            mock_user_link.prisma.return_value.find_unique = find
            result = await resolve_user_link("TELEGRAM", "pu1", include_account=True)
        assert result.linked is True
        assert result.account_hint == "b***@agpt.co"
        assert find.await_args.kwargs["include"] == {"User": True}

    @pytest.mark.asyncio
    async def test_user_linked_without_include_skips_the_account(self):
        with patch("backend.platform_linking.db.PlatformUserLink") as mock_user_link:
            mock_user_link.prisma.return_value.find_unique = AsyncMock(
                return_value=MagicMock(userId="u-xyz")
            )
            result = await resolve_user_link("TELEGRAM", "pu1")
        assert result.account_hint is None

    @pytest.mark.asyncio
    async def test_user_unlinked_with_account_hint(self):
        with patch("backend.platform_linking.db.PlatformUserLink") as mock_user_link:
            mock_user_link.prisma.return_value.find_unique = AsyncMock(
                return_value=None
            )
            result = await resolve_user_link("TELEGRAM", "pu1", include_account=True)
        assert result.linked is False
        assert result.account_hint is None

    @pytest.mark.asyncio
    async def test_user_unlinked(self):
        with patch("backend.platform_linking.db.PlatformUserLink") as mock_user_link:
            mock_user_link.prisma.return_value.find_unique = AsyncMock(
                return_value=None
            )
            result = await resolve_user_link("DISCORD", "pu1")
        assert result.linked is False


@pytest.mark.parametrize(
    "email, expected",
    [
        ("bently@agpt.co", "b***@agpt.co"),
        ("a@x.io", "a***@x.io"),
        ("first.last@sub.example.com", "f***@sub.example.com"),
        (None, None),
        ("", None),
        ("no-at-sign", None),
        ("@agpt.co", None),
        ("user@", None),
    ],
)
def test_mask_email(email, expected):
    assert mask_email(email) == expected


# ── Token creation ───────────────────────────────────────────────────


class TestCreateServerLinkToken:
    @pytest.mark.asyncio
    async def test_creates_token_for_unlinked_server(self):
        with (
            patch("backend.platform_linking.db.PlatformLink") as mock_link,
            patch(
                "backend.platform_linking.db.transaction",
                new=_fake_transaction,
            ),
            patch("backend.platform_linking.db.PlatformLinkToken") as mock_token_model,
        ):
            mock_link.prisma.return_value.find_first = AsyncMock(return_value=None)
            mock_token_model.prisma.return_value.update_many = AsyncMock(return_value=0)
            mock_token_model.prisma.return_value.create = AsyncMock(
                return_value=MagicMock()
            )

            result = await create_server_link_token(
                CreateLinkTokenRequest(
                    platform=Platform.DISCORD,
                    platform_server_id="g1",
                    platform_user_id="u1",
                    server_name="Test",
                ),
            )

        assert result.token
        assert result.token in result.link_url
        assert "?platform=DISCORD" in result.link_url

    @pytest.mark.asyncio
    async def test_rejects_when_already_linked(self):
        with patch("backend.platform_linking.db.PlatformLink") as mock_link:
            mock_link.prisma.return_value.find_first = AsyncMock(
                return_value=MagicMock(userId="u-owner")
            )
            with pytest.raises(LinkAlreadyExistsError):
                await create_server_link_token(
                    CreateLinkTokenRequest(
                        platform=Platform.DISCORD,
                        platform_server_id="g1",
                        platform_user_id="u1",
                    ),
                )


class TestCreateUserLinkToken:
    @pytest.mark.asyncio
    async def test_creates_token_for_unlinked_user(self):
        with (
            patch("backend.platform_linking.db.PlatformUserLink") as mock_user_link,
            patch(
                "backend.platform_linking.db.transaction",
                new=_fake_transaction,
            ),
            patch("backend.platform_linking.db.PlatformLinkToken") as mock_token_model,
        ):
            mock_user_link.prisma.return_value.find_unique = AsyncMock(
                return_value=None
            )
            mock_token_model.prisma.return_value.update_many = AsyncMock(return_value=0)
            mock_token_model.prisma.return_value.create = AsyncMock(
                return_value=MagicMock()
            )

            result = await create_user_link_token(
                CreateUserLinkTokenRequest(
                    platform=Platform.DISCORD,
                    platform_user_id="pu1",
                    platform_username="Bently",
                ),
            )

        assert result.token
        assert result.token in result.link_url

    @pytest.mark.asyncio
    async def test_rejects_when_already_linked(self):
        with patch("backend.platform_linking.db.PlatformUserLink") as mock_user_link:
            mock_user_link.prisma.return_value.find_unique = AsyncMock(
                return_value=MagicMock(userId="u-owner")
            )
            with pytest.raises(LinkAlreadyExistsError):
                await create_user_link_token(
                    CreateUserLinkTokenRequest(
                        platform=Platform.DISCORD,
                        platform_user_id="pu1",
                    ),
                )


# ── Token status / info ───────────────────────────────────────────────


class TestGetLinkTokenStatus:
    @pytest.mark.asyncio
    async def test_not_found(self):
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(return_value=None)
            with pytest.raises(NotFoundError):
                await get_link_token_status("abc")

    @pytest.mark.asyncio
    async def test_pending(self):
        future = datetime.now(timezone.utc) + timedelta(minutes=10)
        fake_token = MagicMock(usedAt=None, expiresAt=future)
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            result = await get_link_token_status("abc")
        assert result.status == "pending"

    @pytest.mark.asyncio
    async def test_expired_by_time(self):
        past = datetime.now(timezone.utc) - timedelta(minutes=10)
        fake_token = MagicMock(usedAt=None, expiresAt=past)
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            result = await get_link_token_status("abc")
        assert result.status == "expired"

    @pytest.mark.asyncio
    async def test_used_with_user_link_reports_linked(self):
        fake_token = MagicMock(
            usedAt=datetime.now(timezone.utc),
            linkType=LinkType.USER.value,
            platform="DISCORD",
            platformUserId="pu1",
        )
        with (
            patch("backend.platform_linking.db.PlatformLinkToken") as mock_token,
            patch("backend.platform_linking.db.PlatformUserLink") as mock_user_link,
        ):
            mock_token.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            mock_user_link.prisma.return_value.find_unique = AsyncMock(
                return_value=MagicMock(userId="u-owner")
            )
            result = await get_link_token_status("abc")
        assert result.status == "linked"

    @pytest.mark.asyncio
    async def test_used_without_link_reports_expired(self):
        # Superseded token: usedAt set, but no backing link row.
        fake_token = MagicMock(
            usedAt=datetime.now(timezone.utc),
            linkType=LinkType.SERVER.value,
            platform="DISCORD",
            platformServerId="g1",
        )
        with (
            patch("backend.platform_linking.db.PlatformLinkToken") as mock_token,
            patch("backend.platform_linking.db.PlatformLink") as mock_link,
        ):
            mock_token.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            mock_link.prisma.return_value.find_first = AsyncMock(return_value=None)
            result = await get_link_token_status("abc")
        assert result.status == "expired"


class TestGetLinkTokenInfo:
    @pytest.mark.asyncio
    async def test_not_found(self):
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(return_value=None)
            with pytest.raises(NotFoundError):
                await get_link_token_info("abc")

    @pytest.mark.asyncio
    async def test_used_returns_not_found(self):
        fake_token = MagicMock(usedAt=datetime.now(timezone.utc))
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            with pytest.raises(NotFoundError):
                await get_link_token_info("abc")

    @pytest.mark.asyncio
    async def test_expired_raises_expired(self):
        past = datetime.now(timezone.utc) - timedelta(minutes=5)
        fake_token = MagicMock(usedAt=None, expiresAt=past)
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            with pytest.raises(LinkTokenExpiredError):
                await get_link_token_info("abc")

    @pytest.mark.asyncio
    async def test_success_returns_display_info(self):
        future = datetime.now(timezone.utc) + timedelta(minutes=10)
        fake_token = MagicMock(
            usedAt=None,
            expiresAt=future,
            platform="DISCORD",
            linkType=LinkType.SERVER.value,
            serverName="My Server",
        )
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            result = await get_link_token_info("abc")
        assert result.platform == "DISCORD"
        assert result.link_type == LinkType.SERVER
        assert result.server_name == "My Server"


# ── Confirmation ─────────────────────────────────────────────────────


class TestConfirmServerLink:
    @pytest.mark.asyncio
    async def test_not_found(self):
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(return_value=None)
            with pytest.raises(NotFoundError):
                await confirm_server_link("abc", "u1")

    @pytest.mark.asyncio
    async def test_wrong_link_type_rejected(self):
        fake_token = MagicMock(linkType=LinkType.USER.value)
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            with pytest.raises(LinkFlowMismatchError):
                await confirm_server_link("abc", "u1")

    @pytest.mark.asyncio
    async def test_already_used(self):
        fake_token = MagicMock(
            linkType=LinkType.SERVER.value, usedAt=datetime.now(timezone.utc)
        )
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            with pytest.raises(LinkTokenExpiredError):
                await confirm_server_link("abc", "u1")

    @pytest.mark.asyncio
    async def test_expired_by_time(self):
        fake_token = MagicMock(
            linkType=LinkType.SERVER.value,
            usedAt=None,
            expiresAt=datetime.now(timezone.utc) - timedelta(minutes=5),
        )
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            with pytest.raises(LinkTokenExpiredError):
                await confirm_server_link("abc", "u1")

    @pytest.mark.asyncio
    async def test_already_linked_to_same_user(self):
        fake_token = MagicMock(
            linkType=LinkType.SERVER.value,
            usedAt=None,
            expiresAt=datetime.now(timezone.utc) + timedelta(minutes=10),
            platform="DISCORD",
            platformServerId="g1",
        )
        with (
            patch("backend.platform_linking.db.PlatformLinkToken") as mock_token,
            patch("backend.platform_linking.db.PlatformLink") as mock_link,
        ):
            mock_token.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            mock_link.prisma.return_value.find_first = AsyncMock(
                return_value=MagicMock(userId="u1")
            )
            with pytest.raises(LinkAlreadyExistsError) as exc_info:
                await confirm_server_link("abc", "u1")
        assert "your account" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_already_linked_to_other_user(self):
        fake_token = MagicMock(
            linkType=LinkType.SERVER.value,
            usedAt=None,
            expiresAt=datetime.now(timezone.utc) + timedelta(minutes=10),
            platform="DISCORD",
            platformServerId="g1",
        )
        with (
            patch("backend.platform_linking.db.PlatformLinkToken") as mock_token,
            patch("backend.platform_linking.db.PlatformLink") as mock_link,
        ):
            mock_token.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            mock_link.prisma.return_value.find_first = AsyncMock(
                return_value=MagicMock(userId="other-user")
            )
            with pytest.raises(LinkAlreadyExistsError) as exc_info:
                await confirm_server_link("abc", "u1")
        assert "another" in str(exc_info.value)

    # A Telegram group's link is posted in the group, so it confirms only for
    # the Telegram identity of the admin who ran /setup ("42" here).

    @pytest.mark.asyncio
    async def test_telegram_group_link_needs_a_telegram_identity(self):
        with (
            _pending_server_token("TELEGRAM") as (tokens, links),
            pytest.raises(NotAuthorizedError) as exc_info,
        ):
            await confirm_server_link("abc", "u1")
        assert "Telegram can confirm it's you" in str(exc_info.value)
        tokens.update_many.assert_not_awaited()
        links.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_telegram_group_link_refuses_another_members_identity(self):
        with (
            _pending_server_token("TELEGRAM") as (tokens, links),
            pytest.raises(NotAuthorizedError),
        ):
            await confirm_server_link("abc", "u1", verified_platform_user_id="77")
        tokens.update_many.assert_not_awaited()
        links.create.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_telegram_group_link_confirms_for_the_admin_who_ran_setup(self):
        with _pending_server_token("TELEGRAM") as (_tokens, links):
            result = await confirm_server_link(
                "abc", "u1", verified_platform_user_id="42"
            )
        assert result.success
        data = links.create.await_args.kwargs["data"]
        assert (data["userId"], data["ownerPlatformUserId"]) == ("u1", "42")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("platform", ["DISCORD", "SLACK", "TEAMS"])
    async def test_other_platforms_confirm_without_a_platform_identity(self, platform):
        # Their links reach only the admin who ran /setup (an ephemeral reply,
        # or a private chat), and they have no signed identity to offer.
        with _pending_server_token(platform) as (_tokens, links):
            result = await confirm_server_link("abc", "u1")
        assert result.success
        assert links.create.await_args.kwargs["data"]["userId"] == "u1"


@contextmanager
def _pending_server_token(platform: str):
    """A live SERVER token minted for platform user "42", whose server isn't
    linked yet. Yields the token and link tables' prisma mocks."""
    token = MagicMock(
        linkType=LinkType.SERVER.value,
        usedAt=None,
        expiresAt=datetime.now(timezone.utc) + timedelta(minutes=10),
        platform=platform,
        platformServerId="g1",
        platformUserId="42",
        serverName="Builders",
    )
    with (
        patch("backend.platform_linking.db.PlatformLinkToken") as mock_token,
        patch("backend.platform_linking.db.PlatformLink") as mock_link,
        patch("backend.platform_linking.db.transaction", _fake_transaction),
    ):
        tokens = mock_token.prisma.return_value
        tokens.find_unique = AsyncMock(return_value=token)
        tokens.update_many = AsyncMock(return_value=1)
        links = mock_link.prisma.return_value
        links.find_first = AsyncMock(return_value=None)
        links.create = AsyncMock()
        yield tokens, links


class TestConfirmUserLink:
    @pytest.mark.asyncio
    async def test_not_found(self):
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(return_value=None)
            with pytest.raises(NotFoundError):
                await confirm_user_link("abc", "u1")

    @pytest.mark.asyncio
    async def test_wrong_link_type_rejected(self):
        fake_token = MagicMock(linkType=LinkType.SERVER.value)
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            with pytest.raises(LinkFlowMismatchError):
                await confirm_user_link("abc", "u1")

    @pytest.mark.asyncio
    async def test_expired_by_time(self):
        fake_token = MagicMock(
            linkType=LinkType.USER.value,
            usedAt=None,
            expiresAt=datetime.now(timezone.utc) - timedelta(minutes=5),
        )
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            with pytest.raises(LinkTokenExpiredError):
                await confirm_user_link("abc", "u1")

    @pytest.mark.asyncio
    async def test_telegram_refuses_a_link_opened_by_another_telegram_user(self):
        # Without a signed identity a DM link still confirms (upstream's rule):
        # `test_telegram_dm_link_still_confirms_without_a_telegram_identity`.
        fake_token = MagicMock(
            linkType=LinkType.USER.value,
            usedAt=None,
            expiresAt=datetime.now(timezone.utc) + timedelta(minutes=5),
            platform="TELEGRAM",
            platformUserId="telegram-user",
        )
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            with pytest.raises(NotAuthorizedError):
                await confirm_user_link(
                    "abc",
                    "u1",
                    verified_platform_user_id="different-user",
                )

    @pytest.mark.asyncio
    async def test_already_linked_to_other_user(self):
        fake_token = MagicMock(
            linkType=LinkType.USER.value,
            usedAt=None,
            expiresAt=datetime.now(timezone.utc) + timedelta(minutes=10),
            platform="DISCORD",
            platformUserId="pu1",
        )
        with (
            patch("backend.platform_linking.db.PlatformLinkToken") as mock_token,
            patch("backend.platform_linking.db.PlatformUserLink") as mock_user_link,
        ):
            mock_token.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            mock_user_link.prisma.return_value.find_unique = AsyncMock(
                return_value=MagicMock(userId="other-user")
            )
            with pytest.raises(LinkAlreadyExistsError):
                await confirm_user_link("abc", "u1")

    @pytest.mark.asyncio
    async def test_telegram_dm_link_still_confirms_without_a_telegram_identity(self):
        # DM links are unchanged: only group links need the signed identity.
        fake_token = MagicMock(
            linkType=LinkType.USER.value,
            usedAt=None,
            expiresAt=datetime.now(timezone.utc) + timedelta(minutes=10),
            platform="TELEGRAM",
            platformUserId="42",
            platformUsername="bently",
        )
        with (
            patch("backend.platform_linking.db.PlatformLinkToken") as mock_token,
            patch("backend.platform_linking.db.PlatformUserLink") as mock_user_link,
            patch("backend.platform_linking.db.transaction", _fake_transaction),
        ):
            mock_token.prisma.return_value.find_unique = AsyncMock(
                return_value=fake_token
            )
            mock_token.prisma.return_value.update_many = AsyncMock(return_value=1)
            mock_user_link.prisma.return_value.find_unique = AsyncMock(
                return_value=None
            )
            mock_user_link.prisma.return_value.create = AsyncMock()
            result = await confirm_user_link("abc", "u1")
        assert result.success
        data = mock_user_link.prisma.return_value.create.await_args.kwargs["data"]
        assert (data["userId"], data["platformUserId"]) == ("u1", "42")


# ── Delete (authz checks) ────────────────────────────────────────────


class TestDeleteLinks:
    @pytest.mark.asyncio
    async def test_delete_server_link_not_found(self):
        with patch("backend.platform_linking.db.PlatformLink") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(return_value=None)
            with pytest.raises(NotFoundError):
                await delete_server_link("x", "u1")

    @pytest.mark.asyncio
    async def test_delete_server_link_not_owned(self):
        link = MagicMock(userId="owner-A", platform="DISCORD", platformServerId="g1")
        with patch("backend.platform_linking.db.PlatformLink") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(return_value=link)
            with pytest.raises(NotAuthorizedError):
                await delete_server_link("x", "u-other")

    @pytest.mark.asyncio
    async def test_delete_user_link_not_found(self):
        with patch("backend.platform_linking.db.PlatformUserLink") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(return_value=None)
            with pytest.raises(NotFoundError):
                await delete_user_link("x", "u1")

    @pytest.mark.asyncio
    async def test_delete_user_link_not_owned(self):
        link = MagicMock(userId="owner-A", platform="DISCORD")
        with patch("backend.platform_linking.db.PlatformUserLink") as mock_model:
            mock_model.prisma.return_value.find_unique = AsyncMock(return_value=link)
            with pytest.raises(NotAuthorizedError):
                await delete_user_link("x", "u-other")


# ── Cleanup ──────────────────────────────────────────────────────────


class TestCleanupExpired:
    @pytest.mark.asyncio
    async def test_deletes_with_retention_window_cutoff(self):
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.delete_many = AsyncMock(return_value=7)
            count = await cleanup_expired_platform_link_tokens()

        assert count == 7
        mock_model.prisma.return_value.delete_many.assert_awaited_once()
        where = mock_model.prisma.return_value.delete_many.await_args.kwargs["where"]
        assert "expiresAt" in where and "lt" in where["expiresAt"]
        cutoff = where["expiresAt"]["lt"]
        delta = datetime.now(timezone.utc) - cutoff
        assert (
            timedelta(hours=LINK_TOKEN_RETENTION_HOURS - 1)
            < delta
            < timedelta(hours=LINK_TOKEN_RETENTION_HOURS + 1)
        )

    @pytest.mark.asyncio
    async def test_returns_zero_when_nothing_to_delete(self):
        with patch("backend.platform_linking.db.PlatformLinkToken") as mock_model:
            mock_model.prisma.return_value.delete_many = AsyncMock(return_value=0)
            count = await cleanup_expired_platform_link_tokens()
        assert count == 0


# ── Refresh server-link display name ───────────────────────────────────


class TestRefreshServerLinkName:
    @pytest.mark.asyncio
    async def test_no_op_when_name_blank(self):
        with patch("backend.platform_linking.db.PlatformLink") as mock_model:
            mock_model.prisma.return_value.update_many = AsyncMock()
            await refresh_server_link_name("DISCORD", "g1", "")
        mock_model.prisma.return_value.update_many.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_filter_matches_null_rows_and_differing_rows(self):
        """The filter MUST include both NULL serverName rows and rows whose
        serverName differs. `{not: 'x'}` alone excludes NULLs (SQL: NULL != 'x'
        is NULL, not true), which was leaving legacy backfills stuck. The
        bug surfaced as servers showing as their ID forever on the Bots page."""
        with patch("backend.platform_linking.db.PlatformLink") as mock_model:
            mock_model.prisma.return_value.update_many = AsyncMock()
            await refresh_server_link_name("DISCORD", "g1", "AutoGPT HQ")

        update_many = mock_model.prisma.return_value.update_many
        update_many.assert_awaited_once()
        await_args = update_many.await_args
        assert await_args is not None
        where = await_args.kwargs["where"]
        assert where["platform"] == "DISCORD"
        assert where["platformServerId"] == "g1"
        # OR clause must cover the NULL case explicitly.
        assert {"serverName": None} in where["OR"]
        assert {"serverName": {"not": "AutoGPT HQ"}} in where["OR"]

    @pytest.mark.asyncio
    async def test_swallows_db_errors(self):
        with patch("backend.platform_linking.db.PlatformLink") as mock_model:
            mock_model.prisma.return_value.update_many = AsyncMock(
                side_effect=RuntimeError("db down")
            )
            # Must not raise.
            await refresh_server_link_name("DISCORD", "g1", "x")


# ── Fetch workspace artifact: expert file scope ─────────────────────


def _artifact_patches(*, expert_id: str | None, manager: MagicMock):
    session = SimpleNamespace(
        user_id="user-1", expert_id=expert_id, organization_id="org-1", team_id="team-1"
    )
    file = SimpleNamespace(
        name="report.txt", mime_type="text/plain", size_bytes=10, session_id="sess-1"
    )
    return (
        patch(
            "backend.platform_linking.db.get_chat_session_metadata",
            new=AsyncMock(return_value=session),
        ),
        patch(
            "backend.platform_linking.db.get_workspace",
            new=AsyncMock(return_value=SimpleNamespace(id="ws-1")),
        ),
        patch(
            "backend.platform_linking.db.get_workspace_file",
            new=AsyncMock(return_value=file),
        ),
        patch("backend.platform_linking.db.WorkspaceManager", return_value=manager),
    )


class TestFetchWorkspaceArtifactExpertScope:
    @pytest.mark.asyncio
    async def test_expert_session_cannot_fetch_a_file_outside_its_scope(self):
        scope = WorkspaceScope(expert_id="expert-a", session_ids=["older"])
        manager = MagicMock()
        manager.read_file_by_id = AsyncMock(
            side_effect=WorkspaceAccessDeniedError("denied")
        )
        session_p, workspace_p, file_p, manager_p = _artifact_patches(
            expert_id="expert-a", manager=manager
        )
        with (
            session_p,
            workspace_p,
            file_p,
            manager_p as manager_cls,
            patch(
                "backend.platform_linking.db.resolve_expert_workspace_scope",
                new=AsyncMock(return_value=scope),
            ) as resolve_mock,
        ):
            result = await fetch_workspace_artifact("sess-1", "file-1", max_bytes=100)

        assert result is None
        resolve_mock.assert_awaited_once_with("user-1", "expert-a")
        manager_cls.assert_called_once_with(
            user_id="user-1",
            workspace_id="ws-1",
            session_id="sess-1",
            scope=scope.with_session("sess-1"),
            organization_id="org-1",
            team_id="team-1",
            access="execute",
        )

    @pytest.mark.asyncio
    async def test_personal_session_keeps_owner_access(self):
        manager = MagicMock()
        manager.read_file_by_id = AsyncMock(return_value=b"data")
        session_p, workspace_p, file_p, manager_p = _artifact_patches(
            expert_id=None, manager=manager
        )
        with (
            session_p,
            workspace_p,
            file_p,
            manager_p as manager_cls,
            patch(
                "backend.platform_linking.db.resolve_expert_workspace_scope",
                new=AsyncMock(),
            ) as resolve_mock,
        ):
            result = await fetch_workspace_artifact("sess-1", "file-1", max_bytes=100)

        assert result is not None
        assert result.content == b"data"
        resolve_mock.assert_not_awaited()
        manager_cls.assert_called_once_with(
            user_id="user-1",
            workspace_id="ws-1",
            session_id="sess-1",
            scope=None,
            organization_id="org-1",
            team_id="team-1",
            access="execute",
        )


@pytest.mark.asyncio
async def test_a_platform_link_lease_another_replica_holds_is_refused():
    elsewhere = named_lease(LeaseHolder(instance="another", address="10.0.0.6:8005"))

    with pytest.raises(WrongLeaseHolder):
        await acquire_platform_link_lease(
            "discord", None, "platform-user-1", lease_id=elsewhere
        )
    with pytest.raises(WrongLeaseHolder):
        await release_platform_link_lease(elsewhere)
    with pytest.raises(WrongLeaseHolder):
        await is_platform_link_lease_active(elsewhere)


@pytest.mark.asyncio
async def test_an_unroutable_replica_grants_no_platform_link_lease(monkeypatch):
    monkeypatch.setattr(lease_holder, "_refusing_leases", True)

    with pytest.raises(LeaseRoutingUnavailable):
        await acquire_platform_link_lease("discord", None, "platform-user-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("while_waiting", [False, True])
async def test_a_platform_link_acquire_repeated_under_its_name_joins_the_first(
    while_waiting,
):
    """A retry of an acquire whose answer was lost carries the same name, and
    may arrive while the first still waits for its lock: it joins that lease,
    so a single release ends the only lock."""
    opened = 0
    granted = asyncio.Event()

    @asynccontextmanager
    async def counting_transaction(**_kwargs):
        nonlocal opened
        opened += 1
        yield MagicMock()

    async def lock(*_args, **_kwargs):
        await granted.wait()

    with (
        patch("backend.platform_linking.db.transaction", counting_transaction),
        patch("backend.platform_linking.db._lock_platform_link_scope", lock),
    ):
        acquire = partial(
            acquire_platform_link_lease, "discord", None, "platform-user-1"
        )
        first = asyncio.ensure_future(acquire(lease_id="lease-1"))
        if not while_waiting:
            granted.set()
            assert await first == "lease-1"
        async with asyncio.timeout(10):
            while "lease-1" not in platform_link_db._platform_link_leases:
                await asyncio.sleep(0)
        again = asyncio.ensure_future(acquire(lease_id="lease-1"))
        granted.set()

        assert await asyncio.wait_for(again, 10) == "lease-1"
        assert await first == "lease-1"
        assert opened == 1
        assert await release_platform_link_lease("lease-1") is True
        assert not await is_platform_link_lease_active("lease-1")
        assert "lease-1" not in platform_link_db._platform_link_leases


@pytest.mark.asyncio
async def test_a_release_ends_a_platform_link_acquire_still_waiting_for_its_lock():
    """A caller that gave up on an acquire releases its name; the acquire,
    still waiting for its lock, ends as soon as it gets it."""
    granted = asyncio.Event()

    @asynccontextmanager
    async def any_transaction(**_kwargs):
        yield MagicMock()

    async def lock(*_args, **_kwargs):
        await granted.wait()

    with (
        patch("backend.platform_linking.db.transaction", any_transaction),
        patch("backend.platform_linking.db._lock_platform_link_scope", lock),
    ):
        acquiring = asyncio.ensure_future(
            acquire_platform_link_lease(
                "discord", None, "platform-user-1", lease_id="lease-2"
            )
        )
        async with asyncio.timeout(10):
            while "lease-2" not in platform_link_db._platform_link_leases:
                await asyncio.sleep(0)
        releasing = asyncio.ensure_future(release_platform_link_lease("lease-2"))
        granted.set()

        assert await asyncio.wait_for(releasing, 10) is True
        await acquiring
        assert not await is_platform_link_lease_active("lease-2")
        assert "lease-2" not in platform_link_db._platform_link_leases
