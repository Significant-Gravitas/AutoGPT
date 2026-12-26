"""The chat on a person's computer that the tests of how computer use asks play
in (``computer_use_asking_test``, ``computer_use_approval_test``). What a turn
and the computer are is ``api/request_path/computer_use_card_test``'s too,
which plays through the real app and its database.

A test plays it as it goes: a turn begins with the tools it is given and runs
what was approved, Otto calls a tool, the person answers a card or the pop-up,
and the next turn begins. Real are the turn's own choice of tools, the gate
with its cards, held calls and rules, the review service that every surface
answers a card through, and the pop-up's stored answer. Stood in for are the
flag vendor, Redis, the review table, the supervisor's model, the organizations
and the computer itself.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

from cryptography.fernet import Fernet
from fakeredis import FakeServer
from fakeredis.aioredis import FakeRedis
from prisma.enums import ReviewStatus
from pydantic import BaseModel, ConfigDict

from backend.api.features.graph_executions.review import service as reviews
from backend.api.features.graph_executions.review.model import (
    PendingHumanReviewModel,
    ReviewItem,
)
from backend.api.features.local_executor import routes
from backend.api.features.local_executor.consent import set_computer_use_consent
from backend.api.features.local_executor.models import ExecutorStatus
from backend.copilot.gate import action_shadow, held
from backend.copilot.gate.chat_rules import ChatRule, Scope
from backend.copilot.gate.classifier import Judgement
from backend.copilot.gate.review import approve_covers_chat
from backend.copilot.model import (
    AutopilotMode,
    ChatMessage,
    ChatSession,
    ChatSessionInfo,
    ChatSessionMetadata,
    LocalExecutionTargetMetadata,
    LocalFolderGrant,
)
from backend.copilot.pending_messages import PendingMessage
from backend.copilot.sdk import computer_use_asking, service, tool_adapter
from backend.copilot.tools.local_pc_shim import (
    ComputerUseDriver,
    LocalPCShim,
    ShimHello,
)
from backend.copilot.trial_cost_context import TrialCostContext
from backend.data.human_review import ProcessedReviews
from backend.util.feature_flag import Flag
from backend.util.json import sanitize_json

_GATE = "backend.copilot.gate"
_ASKING = computer_use_asking.__name__
_REVIEWS = reviews.__name__
USER = "user-1"
ACME = "org-acme"
OWN = "org-own"

CATALOG: dict[str, Any] = {
    "driver": {"name": "cua-driver", "version": "0.38.0", "runtime": "direct"},
    "instructions": "cua-driver: background GUI automation.",
    "tools": [
        {
            "name": "clipboard_write",
            "description": "Replace the clipboard.",
            "input_schema": {"type": "object", "properties": {"file_path": {}}},
            "approval_arguments": {
                "file_path": "puts this file on the clipboard, to paste into an app"
            },
        },
        {
            "name": "get_window_state",
            "description": "Read a window.",
            "input_schema": {
                "type": "object",
                "properties": {"screenshot_out_file": {}},
            },
            "approval_arguments": {
                "screenshot_out_file": "writes the screenshot to this file"
            },
        },
        {
            "name": "click",
            "description": "Click an element.",
            "input_schema": {"type": "object", "properties": {"element_token": {}}},
        },
        {
            "name": "type_text",
            "description": "Type text into a window.",
            "input_schema": {"type": "object", "properties": {"text": {}}},
        },
        {
            "name": "clipboard_read",
            "description": "Read the clipboard.",
            "input_schema": {"type": "object", "properties": {}},
        },
        {
            "name": "run_script",
            "description": "Run a JavaScript program that drives apps.",
            "input_schema": {"type": "object", "properties": {"script": {}}},
            "approval_arguments": {
                "script": "runs this script, which drives apps and can save a "
                "screenshot to any file"
            },
        },
        {
            "name": "launch_app",
            "description": "Launch an app.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "name": {},
                    "launch_path": {},
                    "additional_arguments": {},
                    "urls": {},
                },
            },
            "approval_arguments": {
                "launch_path": "runs this command line",
                "additional_arguments": (
                    "starts the app with these command-line arguments"
                ),
                "urls": "opens these links or files, each in the app that handles it",
            },
        },
    ],
}
CLICK = {"tool": "click", "arguments": {"element_token": "s1:4"}}
SEE = {"tool": "get_window_state", "arguments": {"pid": 4821, "window_id": 12}}
PASTE = {"tool": "clipboard_read", "arguments": {}}
COPY = {"tool": "clipboard_write", "arguments": {"text": "INV-2044"}}
FILE = {"tool": "clipboard_write", "arguments": {"file_path": "/home/me/cv.pdf"}}
SCRIPT = {"tool": "run_script", "arguments": {"script": "return 1"}}


def connected(machine_id: str = "machine-1", name: str = "OFFICE-PC") -> LocalPCShim:
    """A connected computer that offers computer use and recording."""
    shim = LocalPCShim.__new__(LocalPCShim)
    shim.sandbox_id = "session-1"
    shim.platform = "windows"
    shim.arch = "x86_64"
    shim.machine_id = machine_id
    shim.display_name = name
    shim.allowed_root = "C:\\Users\\Ada\\Projects"
    shim.capabilities = ["computer_use", "recording"]
    shim.capability_set = frozenset(shim.capabilities)
    shim.computer_use_driver = ComputerUseDriver(
        name="cua-driver", version="0.38.0", runtime="direct"
    )
    shim.computer_use_tools = sorted(tool["name"] for tool in CATALOG["tools"])
    shim._connection_generation = 1
    shim.computer = MagicMock()
    shim.computer.tools = AsyncMock(return_value=CATALOG)
    # What reached it, as a call can be ended right before it is sent, and what it
    # answers with.
    shim.computer.sent = []
    shim.computer.answers = [{"type": "text", "text": "Copied."}]

    async def call(
        tool: str,
        arguments: dict[str, Any],
        *,
        approved_arguments: Sequence[str] = (),
        before_send: Callable[[], Awaitable[None]] | None = None,
        **_: Any,
    ) -> dict[str, Any]:
        if before_send is not None:
            await before_send()
        shim.computer.sent.append((tool, arguments, list(approved_arguments)))
        return {"tool": tool, "is_error": False, "content": shim.computer.answers}

    shim.computer.call = AsyncMock(side_effect=call)
    shim.recording = MagicMock()
    return shim


class Turn(BaseModel):
    """A turn that has begun: the tools Otto has in it, and what the approved
    calls it ran first came to."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tools: dict[str, held.McpHandler]
    # What the chat shows while an approved call runs.
    heard: list[str] = []
    delivered: list[PendingMessage] = []

    async def call(self, args: dict[str, Any]) -> dict[str, Any]:
        return await self.tools["local_pc_computer"](args)


async def begin_turn(user_id: str, chat: ChatSession, computer: LocalPCShim) -> Turn:
    """The chat's next turn, begun as the engine begins it."""
    tool_adapter.set_execution_context(user_id, chat, sandbox=computer)
    has_it = await service._offers_local_pc_computer(computer, chat, user_id)
    turn = Turn(
        tools=tool_adapter.held_call_handlers(
            use_local_pc_computer=has_it, use_recording=True
        )
    )
    async for status in held.resolve_answered(
        user_id, chat, turn.delivered.append, mcp_handlers=turn.tools
    ):
        turn.heard.append(status.message)
    return turn


def asked_of(computer: LocalPCShim) -> list[tuple[str, list[str]]]:
    """What the computer was asked to do, each with the arguments that the
    person is said to have approved."""
    return [(tool, approved) for tool, _, approved in computer.computer.sent]


def hello_of(computer: LocalPCShim) -> ShimHello:
    """What the computer said of itself as it connected."""
    return ShimHello(
        machine_id=computer.machine_id,
        display_name=computer.display_name,
        platform=computer.platform,
        arch=computer.arch,
        allowed_root=computer.allowed_root,
        capabilities=computer.capabilities,
        computer_use_driver=computer.computer_use_driver,
        computer_use_tools=computer.computer_use_tools,
    )


class Scene:
    """One person, their chats and computers, and what is on record of them."""

    def __init__(self) -> None:
        # What ``copilot-auto-mode`` is served as: true, "enforce", "shadow" or off.
        self.approvals: bool | str = True
        self.computer = connected()
        # Whether the computer is on, and AutoGPT running there.
        self.online = True
        # The organizations, by id: a team's by its name, their own by None.
        self.organizations: dict[str, str | None] = {ACME: "Acme", OWN: None}
        # A supervisor that would let anything run: only the person's word may
        # stand for a call that asks.
        self.supervisor = AsyncMock(
            return_value=Judgement(allowed=True, reason="looks fine")
        )
        # Each event the shadow gate records.
        self.shadowed = Mock()
        self.redis = _Redis(server=FakeServer(), decode_responses=False)
        self.cards = _Cards()
        self.chats: dict[str, ChatSession] = {}

    def chat(
        self,
        mode: AutopilotMode = "auto",
        *,
        id: str = "session-1",
        expert: str | None = None,
        organization: str | None = OWN,
        folders: int = 1,
        source_platform: str | None = None,
    ) -> ChatSession:
        grant = "a" * 64
        chat = ChatSession(
            session_id=id,
            user_id=USER,
            expert_id=expert,
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            organization_id=organization,
            metadata=ChatSessionMetadata(
                origin="interactive",
                autopilot_mode=mode,
                source_platform=source_platform,
                execution_target=LocalExecutionTargetMetadata(
                    machine_id=self.computer.machine_id,
                    directory_ref="ref",
                    allowed_root=self.computer.allowed_root,
                    root_fingerprint=grant,
                    root_grant="grant",
                ),
                local_folders=[
                    LocalFolderGrant(
                        folder_id=f"f{n}",
                        directory_ref="ref",
                        allowed_root=f"D:\\more-{n}",
                        root_fingerprint=grant,
                        root_grant="grant",
                    )
                    for n in range(1, folders)
                ],
            ),
            messages=[ChatMessage(role="user", content="whats on my screen")],
        )
        self.chats[id] = chat
        return chat

    async def turn(self, chat: ChatSession) -> Turn:
        return await begin_turn(USER, chat, self.computer)

    async def answer(
        self,
        approved: bool = True,
        rule: ChatRule | None = None,
        scope: Scope = "chat",
        *,
        cards: int = 1,
        for_one_call: bool = False,
    ) -> None:
        """Answer the *cards* that wait, by what the web chat, Home and the
        mobile app send: a *rule* picked from the menu, or what the main button
        says. *for_one_call*: an app from before it could say "for this chat"."""
        waiting = self.cards.waiting()
        assert len(waiting) == cards

        def sent(card: PendingHumanReviewModel) -> ReviewItem:
            for_the_chat = approved and approve_covers_chat(card) and not for_one_call
            return ReviewItem(
                node_exec_id=card.node_exec_id,
                approved=approved,
                chat_rule=rule or ("allow" if for_the_chat else None),
                chat_rule_scope=scope,
            )

        await reviews.process_reviews(
            USER, [sent(card) for card in waiting], wait_for_other_cards=True
        )

    async def answer_the_popup(self, chat: ChatSession, allow: bool) -> None:
        driver = self.computer.computer_use_driver
        await set_computer_use_consent(
            chat.session_id,
            USER,
            approved=allow,
            machine_id=self.computer.machine_id,
            driver=driver.label if driver else None,
            tools=self.computer.computer_use_tools,
        )

    async def status(self, chat: ChatSession) -> ExecutorStatus:
        """What the web page reads every few seconds."""
        return await routes.get_session_executor(chat.session_id, USER)

    async def stands(self, chat: ChatSession) -> tuple[str, str | None, bool] | None:
        """What the page says of computer use in the chat: how it goes, how far that
        holds, and whether it has "Stop allowing"."""
        stands = (await self.status(chat)).computer_use_stands
        return (stands.how, stands.scope, stands.can_stop) if stands else None

    async def stop_allowing(self, chat: ChatSession) -> None:
        """Press the page's "Stop allowing"."""
        await routes.stop_allowing_computer_use(chat.session_id, USER)

    async def popup_opens(self, chat: ChatSession) -> bool:
        """The page's own rule (``LocalPCComputerUseConsent.tsx``), as it was
        before cards asked as well: a tab open since then has it."""
        status = await self.status(chat)
        answered = status.computer_use_consent in ("approved", "denied")
        return bool(status.computer_use_tools) and not answered

    def sent(self) -> list[tuple[str, list[str]]]:
        return asked_of(self.computer)

    @contextmanager
    def playing(self) -> Iterator["Scene"]:
        redis = AsyncMock(return_value=self.redis)
        cost = TrialCostContext(user_id=USER, trial_id=None)
        with ExitStack() as stack:
            for target, stand_in in {
                "backend.util.feature_flag._evaluate_flag_value": self._flag,
                # A flag forced in the environment would be read first.
                "backend.util.feature_flag._env_flag_override": Mock(return_value=None),
                "backend.util.encryption.ENCRYPTION_KEY": Fernet.generate_key().decode(),
                f"{_GATE}.supervise": self.supervisor,
                f"{_GATE}.capture_cost_context": AsyncMock(return_value=cost),
                f"{_GATE}.action_shadow.posthog_client.capture": self.shadowed,
                f"{_GATE}.chat_rules.get_redis_async": redis,
                f"{_GATE}.chat_rules.get_chat_session_metadata": self._chat_info,
                f"{_GATE}.held.get_redis_async": redis,
                f"{_GATE}.held.review_db": lambda: self.cards,
                f"{_GATE}.review.review_db": lambda: self.cards,
                f"{_GATE}.review.resolve_references": AsyncMock(return_value=[]),
                f"{_REVIEWS}.get_reviews_by_node_exec_ids": self.cards.get_reviews_by_node_exec_ids,
                f"{_REVIEWS}.process_all_reviews_for_execution": self.cards.answer,
                f"{_REVIEWS}.get_chat_session_metadata": AsyncMock(return_value=None),
                f"{_REVIEWS}.wake_for_held_calls": AsyncMock(return_value=True),
                f"{_ASKING}.get_redis_async": redis,
                f"{_ASKING}.team_org_snapshot": self._team,
                f"{_ASKING}.org_plan_db": lambda: MagicMock(query_org_name=self._team),
                "backend.api.features.local_executor.consent.get_redis_async": redis,
                f"{routes.__name__}.get_chat_session_metadata": self._chat_info,
                f"{routes.__name__}._get_session_executor_hello": self._hello,
            }.items():
                stack.enter_context(patch(target, stand_in))
            # A name is kept for minutes, past the test that made it up.
            computer_use_asking._team_name.cache_clear()
            yield self

    async def settle(self) -> None:
        """Wait for what the shadow gate judges in the background."""
        async with asyncio.timeout(10):
            while action_shadow._in_flight:
                await asyncio.gather(*action_shadow._in_flight)
        await self.redis.aclose()

    async def _flag(self, flag_key, user_id, default=None, *, attributes=None):
        served = {
            Flag.COPILOT_AUTO_MODE.value: self.approvals,
            Flag.LOCAL_PC_EXECUTOR.value: True,
            Flag.LOCAL_PC_COMPUTER_USE.value: True,
        }
        return served.get(flag_key, default), flag_key in served

    async def _chat_info(self, session_id: str, *_: Any, **__: Any) -> ChatSessionInfo:
        chat = self.chats[session_id]
        return ChatSessionInfo(**chat.model_dump(exclude={"messages"}))

    async def _team(self, organization_id: str) -> str | None:
        return self.organizations[organization_id]

    async def _hello(self, *_: Any) -> ShimHello | None:
        return hello_of(self.computer) if self.online else None


def held_for_a_card(result: dict[str, Any]) -> bool:
    """Whether Otto was told that the call waits for the person."""
    return read(result).get("type") == "approval_required"


def read(result: dict[str, Any]) -> dict[str, Any]:
    """The first thing Otto reads in a result, where it is structured."""
    try:
        said = json.loads(result["content"][0]["text"])
    except ValueError:
        return {}
    return said if isinstance(said, dict) else {}


class _Redis(FakeRedis):
    async def mget_nonatomic(self, keys: list[str]) -> list[bytes | None]:
        # The cluster client's own; one server needs nothing more than this.
        return await self.mget(keys)


class _Cards:
    """The review table, as far as the gate and the review service use it."""

    def __init__(self) -> None:
        self.rows: dict[str, PendingHumanReviewModel] = {}
        self.time = datetime.now(UTC)

    def waiting(self) -> list[PendingHumanReviewModel]:
        rows = self.rows.values()
        return [row for row in rows if row.status == ReviewStatus.WAITING]

    async def get_reviews_by_node_exec_ids(
        self, ids: list[str], user_id: str
    ) -> dict[str, PendingHumanReviewModel]:
        # Copies, as a read is: answering a card later leaves it as it was read.
        return {i: self.rows[i].model_copy() for i in ids if i in self.rows}

    async def get_or_create_human_review(self, **card: Any) -> None:
        # No two cards are opened at once, as they can be on a coarse clock.
        self.time += timedelta(seconds=1)
        row = PendingHumanReviewModel(
            node_exec_id=card["node_exec_id"],
            user_id=card["user_id"],
            session_id=card["chat_session_id"],
            organization_id=card["organization_id"],
            payload=sanitize_json(card["input_data"]),
            instructions=card["message"],
            editable=card["editable"],
            status=ReviewStatus.WAITING,
            created_at=self.time,
        )
        self.rows.setdefault(row.node_exec_id, row)

    async def delete_review_as_read(
        self, review_id: str, user_id: str, status: ReviewStatus, created_at: datetime
    ) -> int:
        row = self.rows.get(review_id)
        if row is None or (row.status, row.created_at) != (status, created_at):
            return 0
        del self.rows[review_id]
        return 1

    async def answer(
        self,
        *,
        user_id: str,
        review_decisions: dict[str, tuple[ReviewStatus, Any, str | None]],
    ) -> ProcessedReviews:
        for review_id, (status, _, _) in review_decisions.items():
            self.rows[review_id].status = status
            self.rows[review_id].reviewed_at = datetime.now(UTC)
        answered = {i: self.rows[i].model_copy() for i in review_decisions}
        return ProcessedReviews(answered, should_resume=False)
