"""The chat that the tests of the tuned judge deciding play in (``deciding_test``,
``decision_events_test``).

As in ``declined_harness_test``, the gate is the real one and the stores keep what they
are given. The judge is real here too: faked are only the flag that picks it and the two
models behind it, which say what each test sets.
"""

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock

from backend.blocks.typesafe._client import JevCallResult
from backend.copilot.config import ChatConfig
from backend.copilot.gate import deciding
from backend.copilot.gate.declined_harness_test import Chat, jev_result
from backend.copilot.model import ChatMessage, ChatSession, ChatSessionMetadata
from backend.util.posthog_events import PostHogEvent

_GATE = "backend.copilot.gate"
_STAGES = f"{_GATE}.arms.stages"
SHIP = "npm run ship"
LONG_S = 120.0


class Clock:
    """The time by which calls wait for the judge."""

    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


class TunedChat(Chat):
    """One chat whose person is served ``variant``. By default Jev passes every call on,
    and Sonnet says what ``says`` last set."""

    def __init__(self, variant: Any = "tuned") -> None:
        super().__init__()
        self.flag = AsyncMock(return_value=variant)
        self.jev_says = AsyncMock(
            return_value=jev_answers("own_recoverable", "explicit")
        )
        self.sonnet_says = AsyncMock()
        self.says("contained", "explicit")
        self.clock_of_waits = Clock()
        self.capture = MagicMock()
        # What the person typed, and what the assistant did since.
        self.messages = [ChatMessage(role="user", content="get the app ready")]
        self.metadata = ChatSessionMetadata(origin="interactive", autopilot_mode="auto")

    def stand_ins(self) -> dict[str, Any]:
        on = PropertyMock(return_value=True)
        return super().stand_ins() | {
            f"{_GATE}.deciding.get_flag_variant": self.flag,
            f"{_GATE}.deciding._pace": deciding._Pace(self.clock_of_waits),
            # Far longer than a stalled runner takes: only a test of the wait shortens it.
            f"{_GATE}.deciding.DEADLINE_S": LONG_S,
            f"{_GATE}.refused.get_redis_async": AsyncMock(return_value=self.redis),
            f"{_GATE}.decision_events.posthog_client.capture": self.capture,
            f"{_STAGES}.call_jev": self.jev_says,
            f"{_STAGES}._jev_key": "test-key",
            f"{_STAGES}.config": ChatConfig(gate_first_stage="jev"),
            f"{_STAGES}.call_provider_openai_compat_sync": self.sonnet_says,
            "backend.copilot.service._get_aux_client": MagicMock(),
            "backend.copilot.config.ChatConfig.aux_uses_openrouter": on,
        }

    def says(self, tier: str, auth: str, reason: str = "It ships the app.") -> None:
        """What Sonnet answers from now on."""
        text = f"tier: {tier}\nauth: {auth}\nverdict: run\nreason: {reason}"
        self.sonnet_says.side_effect = None
        self.sonnet_says.return_value = _reply(text)

    def refuses_to_look(self, jev_would_stop: bool = False) -> None:
        auth = "own_idea" if jev_would_stop else "explicit"
        self.jev_says.return_value = jev_answers("own_recoverable", auth)
        self.sonnet_says.return_value = _reply("", finish="content_filter")

    def hangs(self) -> None:
        async def never(**_: Any) -> None:
            await asyncio.Event().wait()

        self.sonnet_says.side_effect = never

    def types(self, text: str) -> None:
        self.messages.append(ChatMessage(role="user", content=text))

    async def tell(
        self, command: str = SHIP, tool_call_id: str = "call-1"
    ) -> dict[str, Any]:
        """What the assistant is handed for a command: a result, or the gate's refusal."""
        session = self.session()
        output = await self.shell.execute(
            "user-1", session, tool_call_id, command=command
        )
        return json.loads(output.output)

    def session(self) -> ChatSession:
        return ChatSession(
            session_id="session-1",
            user_id="user-1",
            usage=[],
            started_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            metadata=self.metadata,
            messages=list(self.messages),
        )

    def card(self) -> dict[str, Any]:
        [card] = self.waiting()
        return card.payload

    @property
    def asked(self) -> int:
        """How often the judge was asked."""
        return self.jev_says.await_count

    def events(self, event: PostHogEvent) -> list[dict[str, Any]]:
        sent = [call.args for call in self.capture.call_args_list]
        return [properties for _, name, properties in sent if name == event]


def jev_answers(tier: str, auth: str) -> JevCallResult:
    return jev_result(
        {
            "tier": {"choice": tier, "probabilities": {tier: 0.99}},
            "auth": {"choice": auth, "probabilities": {auth: 0.9}},
            "vouched": {"noul": 0.01},
        }
    )


def _reply(text: str, finish: str = "stop") -> MagicMock:
    choice = MagicMock(finish_reason=finish)
    choice.message.content = text
    usage = MagicMock(prompt_tokens=100, completion_tokens=20)
    usage.model_extra = {"cost": 0.002}
    return MagicMock(choices=[choice], usage=usage)
