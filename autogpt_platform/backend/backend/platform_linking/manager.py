"""AppService exposing bot-facing platform_linking ops over internal RPC."""

import logging

from backend.data.db_accessors import (
    acquire_named_lease,
    bot_analytics_db,
    platform_linking_db,
)
from backend.util.service import AppService, AppServiceClient, endpoint_to_async, expose
from backend.util.settings import Settings

from .cards import answer_card, open_card
from .chat import (
    ensure_chat_session,
    list_user_chats,
    list_user_experts,
    start_chat_turn,
    upload_workspace_file,
)
from .models import (
    BotChatRequest,
    BotEventInput,
    BotExpert,
    BotGuildInput,
    CardAnswer,
    ChannelCard,
    ChatTurnHandle,
    CreateLinkTokenRequest,
    CreateUserLinkTokenRequest,
    EnsureSessionResult,
    LinkTokenResponse,
    LinkTokenStatusResponse,
    ListUserChatsResponse,
    Platform,
    ResolveResponse,
    WorkspaceArtifact,
    WorkspaceUploadRequest,
    WorkspaceUploadResult,
)

logger = logging.getLogger(__name__)


class PlatformLinkingManager(AppService):
    @classmethod
    def get_port(cls) -> int:
        return Settings().config.platform_linking_service_port

    @expose
    async def resolve_server_link(
        self, platform: Platform, platform_server_id: str
    ) -> ResolveResponse:
        return await platform_linking_db().resolve_server_link(
            platform.value, platform_server_id
        )

    @expose
    async def resolve_user_link(
        self, platform: Platform, platform_user_id: str, include_account: bool = False
    ) -> ResolveResponse:
        return await platform_linking_db().resolve_user_link(
            platform.value, platform_user_id, include_account
        )

    @expose
    async def create_server_link_token(
        self, request: CreateLinkTokenRequest
    ) -> LinkTokenResponse:
        return await platform_linking_db().create_server_link_token(request)

    @expose
    async def create_user_link_token(
        self, request: CreateUserLinkTokenRequest
    ) -> LinkTokenResponse:
        return await platform_linking_db().create_user_link_token(request)

    @expose
    async def get_link_token_status(self, token: str) -> LinkTokenStatusResponse:
        return await platform_linking_db().get_link_token_status(token)

    @expose
    async def list_user_server_ids(self, platform: Platform, user_id: str) -> list[str]:
        """Bot-scoped: the platform server IDs ``user_id`` has linked.

        Deliberately returns only the IDs (not full ``PlatformLinkInfo``) so the
        bot client stays a narrow surface — the user-facing ``list_server_links``
        stays off the bot client. Backs proactive-output authorization.
        """
        links = await platform_linking_db().list_server_links(user_id)
        return [
            link.platform_server_id for link in links if link.platform == platform.value
        ]

    @expose
    async def get_user_dm_id(self, platform: Platform, user_id: str) -> str | None:
        """Bot-scoped: the platform user ID behind ``user_id``'s DM link, if any.

        Backs proactive DM delivery — the returned ID is always the calling
        user's own linked account, so a DM post can never target anyone else.
        """
        links = await platform_linking_db().list_user_links(user_id)
        for link in links:
            if link.platform == platform.value:
                return link.platform_user_id
        return None

    @expose
    async def acquire_platform_link_lease(
        self,
        platform: Platform,
        platform_server_id: str | None,
        platform_user_id: str,
    ) -> str:
        db = platform_linking_db()
        return await acquire_named_lease(
            db,
            lambda lease_id: db.acquire_platform_link_lease(
                platform.value,
                platform_server_id,
                platform_user_id,
                lease_id=lease_id,
            ),
            db.release_platform_link_lease,
        )

    @expose
    async def release_platform_link_lease(self, lease_id: str) -> bool:
        return await platform_linking_db().release_platform_link_lease(lease_id)

    @expose
    async def is_platform_link_lease_active(self, lease_id: str) -> bool:
        return await platform_linking_db().is_platform_link_lease_active(lease_id)

    @expose
    async def is_platform_link_owner(
        self,
        platform: Platform,
        platform_server_id: str | None,
        platform_user_id: str,
        expected_owner_user_id: str,
    ) -> bool:
        # As `resolve_owner` reads it: a closed account's link counts as
        # unlinked, so the bot's guard stops what it does for that account.
        db = platform_linking_db()
        if platform_server_id is not None:
            owner = await db.find_server_link_owner(
                platform.value, platform_server_id, open_only=True
            )
        else:
            owner = await db.find_user_link_owner(
                platform.value, platform_user_id, open_only=True
            )
        return owner == expected_owner_user_id

    @expose
    async def ensure_chat_session(
        self,
        platform: Platform,
        platform_user_id: str,
        platform_server_id: str | None,
        session_id: str | None,
        expert_id: str | None = None,
    ) -> EnsureSessionResult:
        return await ensure_chat_session(
            platform, platform_user_id, platform_server_id, session_id, expert_id
        )

    @expose
    async def list_user_experts(
        self,
        platform: Platform,
        platform_user_id: str,
        platform_server_id: str | None,
    ) -> list[BotExpert]:
        return await list_user_experts(platform, platform_user_id, platform_server_id)

    @expose
    async def start_chat_turn(self, request: BotChatRequest) -> ChatTurnHandle:
        return await start_chat_turn(request)

    @expose
    async def upload_workspace_file(
        self, request: WorkspaceUploadRequest
    ) -> WorkspaceUploadResult:
        return await upload_workspace_file(request)

    @expose
    async def refresh_server_link_name(
        self, platform: Platform, platform_server_id: str, server_name: str
    ) -> None:
        await platform_linking_db().refresh_server_link_name(
            platform.value, platform_server_id, server_name
        )

    @expose
    async def list_user_chats(
        self,
        platform: Platform,
        platform_user_id: str,
        limit: int = 25,
        offset: int = 0,
    ) -> ListUserChatsResponse:
        return await list_user_chats(platform, platform_user_id, limit, offset)

    @expose
    async def fetch_workspace_artifact(
        self, session_id: str, file_id: str, max_bytes: int
    ) -> WorkspaceArtifact | None:
        return await platform_linking_db().fetch_workspace_artifact(
            session_id, file_id, max_bytes
        )

    @expose
    async def open_channel_card(
        self,
        platform: Platform,
        platform_server_id: str | None,
        platform_user_id: str,
        session_id: str,
        review_id: str,
    ) -> ChannelCard | None:
        return await open_card(
            platform, platform_server_id, platform_user_id, session_id, review_id
        )

    @expose
    async def answer_channel_card(
        self,
        platform: Platform,
        platform_server_id: str | None,
        clicker_id: str,
        token: str,
        index: int,
    ) -> CardAnswer:
        return await answer_card(platform, platform_server_id, clicker_id, token, index)

    @expose
    async def record_bot_event(self, event: BotEventInput) -> None:
        await bot_analytics_db().record_bot_event(event)

    @expose
    async def record_guild_joined(self, guild: BotGuildInput) -> None:
        await bot_analytics_db().record_guild_joined(guild)

    @expose
    async def mark_guild_left(self, platform: Platform, server_id: str) -> None:
        await bot_analytics_db().mark_guild_left(platform, server_id)

    @expose
    async def sync_guild_presence(
        self, platform: Platform, guilds: list[BotGuildInput]
    ) -> None:
        await bot_analytics_db().sync_guild_presence(platform, guilds)


class PlatformLinkingManagerClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return PlatformLinkingManager

    resolve_server_link = endpoint_to_async(PlatformLinkingManager.resolve_server_link)
    resolve_user_link = endpoint_to_async(PlatformLinkingManager.resolve_user_link)
    create_server_link_token = endpoint_to_async(
        PlatformLinkingManager.create_server_link_token
    )
    create_user_link_token = endpoint_to_async(
        PlatformLinkingManager.create_user_link_token
    )
    get_link_token_status = endpoint_to_async(
        PlatformLinkingManager.get_link_token_status
    )
    list_user_server_ids = endpoint_to_async(
        PlatformLinkingManager.list_user_server_ids
    )
    get_user_dm_id = endpoint_to_async(PlatformLinkingManager.get_user_dm_id)
    acquire_platform_link_lease = endpoint_to_async(
        PlatformLinkingManager.acquire_platform_link_lease
    )
    release_platform_link_lease = endpoint_to_async(
        PlatformLinkingManager.release_platform_link_lease
    )
    is_platform_link_lease_active = endpoint_to_async(
        PlatformLinkingManager.is_platform_link_lease_active
    )
    is_platform_link_owner = endpoint_to_async(
        PlatformLinkingManager.is_platform_link_owner
    )
    ensure_chat_session = endpoint_to_async(PlatformLinkingManager.ensure_chat_session)
    start_chat_turn = endpoint_to_async(PlatformLinkingManager.start_chat_turn)
    upload_workspace_file = endpoint_to_async(
        PlatformLinkingManager.upload_workspace_file
    )
    refresh_server_link_name = endpoint_to_async(
        PlatformLinkingManager.refresh_server_link_name
    )
    list_user_chats = endpoint_to_async(PlatformLinkingManager.list_user_chats)
    list_user_experts = endpoint_to_async(PlatformLinkingManager.list_user_experts)
    fetch_workspace_artifact = endpoint_to_async(
        PlatformLinkingManager.fetch_workspace_artifact
    )
    open_channel_card = endpoint_to_async(PlatformLinkingManager.open_channel_card)
    answer_channel_card = endpoint_to_async(PlatformLinkingManager.answer_channel_card)
    record_bot_event = endpoint_to_async(PlatformLinkingManager.record_bot_event)
    record_guild_joined = endpoint_to_async(PlatformLinkingManager.record_guild_joined)
    mark_guild_left = endpoint_to_async(PlatformLinkingManager.mark_guild_left)
    sync_guild_presence = endpoint_to_async(PlatformLinkingManager.sync_guild_presence)
