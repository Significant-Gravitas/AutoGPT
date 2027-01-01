"""The chat that the tests of outward calls play in (``outward_test``): the real gate and
judge of ``deciding_harness_test``, and a tool that says what it would have sent."""

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

from backend.blocks.email_block import SendEmailBlock
from backend.copilot.gate.deciding_harness_test import TunedChat, jev_answers
from backend.copilot.gate.subject import Subject, block_subject
from backend.copilot.model import ChatSession
from backend.copilot.tools.base import BaseTool
from backend.copilot.tools.models import ResponseType, ToolResponseBase

_GATE = "backend.copilot.gate"


class Outward(BaseTool):
    """``run_capability``, which reaches nothing."""

    has_gate_subject = True

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.subject: Subject | None = block_subject(SendEmailBlock(), {})

    @property
    def name(self) -> str:
        return "run_capability"

    @property
    def description(self) -> str:
        return "sends something"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"input": {"type": "object"}}}

    async def gate_subject(self, user_id, session, args) -> Subject | None:
        return self.subject

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        self.sent.append(kwargs["input"])
        return ToolResponseBase(type=ResponseType.BLOCK_OUTPUT, message="sent")


class OutwardChat(TunedChat):
    """Jev would run every call, and Sonnet finds that it was asked for, as a weighty one,
    unless a test says otherwise."""

    def __init__(self, variant: Any = "tuned") -> None:
        super().__init__(variant)
        self.tool = Outward()
        self.jev_says.return_value = jev_answers("contained", "explicit")
        self.says("consequential", "explicit")
        self.types("email everybody on the list")
        self.is_multiplayer = False
        # Whom the chat is with, by what the platform knows of them.
        person = SimpleNamespace(timezone="Asia/Tokyo")
        self.people = SimpleNamespace(get_user_by_id=AsyncMock(return_value=person))
        self.calls = 0
        # Tools of the test's own.
        self.others: list[BaseTool] = []

    def stand_ins(self) -> dict[str, Any]:
        tools = {tool.name: tool for tool in (self.tool, self.shell, *self.others)}
        redis = AsyncMock(return_value=self.redis)
        return super().stand_ins() | {
            f"{_GATE}.outward_count.get_redis_async": redis,
            f"{_GATE}.their_day.user_db": lambda: self.people,
            "backend.copilot.tools.get_tool": tools.get,
        }

    def session(self) -> ChatSession:
        shared = {"is_multiplayer": self.is_multiplayer}
        return super().session().model_copy(update=shared)

    async def send(self, to: str = "sam@example.com") -> dict[str, Any]:
        """What the assistant is handed: a result, or the gate's refusal."""
        given = {"to_email": to, "subject": "Hi"}
        self.calls += 1
        output = await self.tool.execute(
            "user-1", self.session(), f"call-{self.calls}", input=given
        )
        return json.loads(output.output)

    @property
    def sonnet_read(self) -> tuple[str, str]:
        """Its instructions, and what it was shown of the last call."""
        rubric, prompt = self.sonnet_says.await_args.kwargs["messages"]
        return rubric["content"], prompt["content"]
