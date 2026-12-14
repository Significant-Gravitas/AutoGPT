"""A morning briefing and a bot chat, on a database manager replica in
Kubernetes that has no pod address to route leases by.

Both take leases every account takes: a briefing takes one on its user's
scopes, its source workflows and its alert conditions; a bot chat takes one on
its platform link for the message and for every chunk of the reply. With every
lease held, that replica refuses them all. With leases off, or held for team
orgs only, a personal account's go through, each lease only the check it always
made. The leases are taken and checked for real, against the membership and
link tables; the briefing's content, the turn's queue and the reply's stream
are stood in for.
"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from prisma.enums import BriefingFrequency

from backend.api.features.orgs.db import get_user_default_team
from backend.copilot import stream_registry
from backend.copilot.bot import bot_backend
from backend.copilot.bot.bot_backend import BotBackend
from backend.copilot.model import ChatSession
from backend.copilot.response_model import StreamFinish, StreamTextDelta
from backend.data import db_manager, tenancy
from backend.data.db import prisma
from backend.data.lease_holder import LeaseRoutingUnavailable
from backend.data.notifications import NotificationScope
from backend.notifications import briefing, briefing_runner
from backend.notifications import tenancy as notification_tenancy
from backend.platform_linking import db as platform_linking_db
from backend.platform_linking.chat import start_chat_turn
from backend.platform_linking.manager import PlatformLinkingManager
from backend.platform_linking.models import BotChatRequest, ChatTurnHandle, Platform
from backend.util.settings import LiveLeaseMode

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("server", "kubernetes_replica_without_address"),
]

NOW = datetime(2026, 12, 11, 7, 0, tzinfo=timezone.utc)
ANSWER = "Hello from Otto."
# The positions that hold no lease of a personal account's.
PERSONAL_UNHELD = [LiveLeaseMode.OFF, LiveLeaseMode.TEAM_ORGS]


@pytest.mark.parametrize("mode", PERSONAL_UNHELD)
async def test_a_morning_briefing_is_sent(set_live_leases, mode) -> None:
    set_live_leases(mode)
    morning = await _Briefing.for_new_account()

    await morning.send()

    morning.deliver.assert_awaited_once()
    morning.db.finalize_briefing_delivery.assert_awaited_once()
    assert not tenancy._live_transaction_lease_holders


async def test_with_every_lease_held_the_same_briefing_is_sent(
    set_live_leases,
) -> None:
    """A briefing takes no lease: it reads the user's access once and is
    sent holding nothing, whatever the lease mode."""
    set_live_leases(LiveLeaseMode.ALL)
    morning = await _Briefing.for_new_account()

    await morning.send()

    morning.deliver.assert_awaited_once()


@pytest.mark.parametrize("mode", PERSONAL_UNHELD)
async def test_a_bot_chat_starts_its_turn_and_replies(set_live_leases, mode) -> None:
    set_live_leases(mode)
    chat = await _BotChat.linked()

    handle = await chat.send("Hello?")

    assert handle.denial is None and handle.turn_id
    chat.dispatch.assert_awaited_once()
    assert await chat.reply(handle) == ANSWER
    assert not platform_linking_db._platform_link_leases


async def test_with_every_lease_held_the_same_bot_chat_is_refused(
    set_live_leases,
) -> None:
    set_live_leases(LiveLeaseMode.ALL)
    chat = await _BotChat.linked()

    with pytest.raises(LeaseRoutingUnavailable):
        await chat.send("Hello?")
    chat.dispatch.assert_not_called()
    with pytest.raises(LeaseRoutingUnavailable):
        await chat.reply(
            ChatTurnHandle(session_id="s", turn_id="t", user_id=chat.owner_id)
        )


async def _personal_account(prefix: str) -> tuple[str, str, str]:
    user_id = f"{prefix}-{uuid4()}"
    await prisma.user.create(data={"id": user_id, "email": f"{user_id}@example.com"})
    org_id, team_id = await get_user_default_team(user_id)
    assert org_id is not None and team_id is not None
    return user_id, org_id, team_id


class _Briefing:
    """A morning briefing for one account, reporting a run in its own
    workspace and an alert condition raised there."""

    def __init__(self, user_id: str, scope: NotificationScope) -> None:
        self.user_id = user_id
        self.scope = scope
        self.deliver = AsyncMock(return_value=True)
        self.db = SimpleNamespace(
            get_briefing_candidate=AsyncMock(
                return_value=SimpleNamespace(
                    briefing_frequency=BriefingFrequency.DAILY, timezone="UTC"
                )
            ),
            get_briefing_resource_scopes=AsyncMock(return_value=[scope]),
            get_briefing_alert_condition_scopes=AsyncMock(return_value=[]),
            resolve_alert_conditions_for_scopes=AsyncMock(),
            get_alert_condition_source_graph_ids=AsyncMock(return_value=[str(uuid4())]),
            get_stale_alert_condition_ids=AsyncMock(return_value=[]),
            finalize_briefing_delivery=AsyncMock(),
        )

    @classmethod
    async def for_new_account(cls) -> "_Briefing":
        user_id, org_id, team_id = await _personal_account("lease-switch-briefing")
        return cls(user_id, NotificationScope(organization_id=org_id, team_id=team_id))

    async def send(self) -> None:
        async def build(user_id, frequency, timezone_name, now, authorized):
            return SimpleNamespace(
                data=MagicMock(),
                attention_condition_ids=[str(uuid4())],
                authorization_scopes=authorized,
                revisions=None,
            )

        with (
            patch.object(briefing_runner, "_db", lambda: self.db),
            patch.object(briefing, "build_briefing", side_effect=build),
            patch.object(briefing, "briefing_event", return_value=MagicMock()),
            # The briefing service has no Prisma connection: its leases go to
            # the database manager, here this process.
            patch.object(
                notification_tenancy,
                "get_database_manager_async_client",
                lambda **_: db_manager,
            ),
        ):
            await briefing_runner._build_and_send_briefing(
                self.user_id, NOW, f"briefing-{uuid4()}", self.deliver
            )


class _BotChat:
    """A Discord account linked by DM to an AutoGPT account."""

    def __init__(self, owner_id: str, platform_user_id: str) -> None:
        self.owner_id = owner_id
        self.platform_user_id = platform_user_id
        self.dispatch = AsyncMock()

    @classmethod
    async def linked(cls) -> "_BotChat":
        owner_id, _, _ = await _personal_account("lease-switch-bot")
        platform_user_id = f"discord-user-{uuid4()}"
        await prisma.platformuserlink.create(
            data={
                "userId": owner_id,
                "platform": "DISCORD",
                "platformUserId": platform_user_id,
            }
        )
        return cls(owner_id, platform_user_id)

    async def send(self, message: str) -> ChatTurnHandle:
        """The message, as the linking manager starts its turn: under a lease
        on the link, in a session in the owner's workspace."""

        @asynccontextmanager
        async def turn_slot(*_args, **_kwargs):
            yield MagicMock()

        def new_session(user_id: str, **kwargs) -> ChatSession:
            return ChatSession.new(
                user_id,
                dry_run=False,
                organization_id=kwargs["organization_id"],
                team_id=kwargs["team_id"],
            )

        chat = "backend.platform_linking.chat"
        with (
            patch(f"{chat}.evaluate_turn_gate", AsyncMock(return_value=None)),
            patch(f"{chat}.get_inflight_turn_limit", return_value=3),
            patch(f"{chat}.count_inflight_turns", AsyncMock(return_value=0)),
            patch(f"{chat}.acquire_turn_slot", turn_slot),
            patch(
                f"{chat}.resolve_default_chat_route",
                AsyncMock(return_value=("platform", None)),
            ),
            patch(f"{chat}.create_chat_session", AsyncMock(side_effect=new_session)),
            patch(f"{chat}.resolve_turn_model", AsyncMock(return_value=(None, None))),
            patch(
                f"{chat}.append_and_save_message", AsyncMock(return_value=MagicMock())
            ),
            patch(f"{chat}.dispatch_turn", self.dispatch),
        ):
            return await start_chat_turn(
                BotChatRequest(
                    platform=Platform.DISCORD,
                    platform_user_id=self.platform_user_id,
                    message=message,
                )
            )

    async def reply(self, handle: ChatTurnHandle) -> str:
        """The bot's side: the turn's answer streamed into the chat, each
        chunk under a lease on the link, taken through the linking manager."""
        stream: asyncio.Queue = asyncio.Queue()
        stream.put_nowait(("1-0", StreamTextDelta(id="text-1", delta=ANSWER)))
        stream.put_nowait(("2-0", StreamFinish()))
        with (
            patch.object(
                stream_registry, "subscribe_to_turn", AsyncMock(return_value=stream)
            ),
            patch.object(stream_registry, "unsubscribe_from_session", AsyncMock()),
            patch.object(
                bot_backend,
                "get_platform_linking_manager_client",
                lambda: PlatformLinkingManager(),
            ),
        ):
            return "".join(
                [
                    delta
                    async for delta in BotBackend().stream_turn(
                        handle,
                        platform="discord",
                        platform_user_id=self.platform_user_id,
                    )
                ]
            )
