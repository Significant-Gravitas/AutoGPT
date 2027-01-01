"""The chat that the tests of rejected commands play in (``declined_test``,
``declined_db_test``).

The gate is the real one. Faked are the shell, which says what it would have run, the
judges and, in ``Chat``, the stores. These keep what they are given, so a test can play a
card's whole life: a command is held, the user answers its card, and the next turn folds
the answer in.
"""

import json
from collections.abc import Awaitable, Callable, Iterator
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from cryptography.fernet import Fernet
from prisma.enums import ReviewStatus

from backend.blocks.typesafe._client import JevCallResult
from backend.copilot.gate import held
from backend.copilot.gate.classifier import Judgement
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.model import (
    AutopilotMode,
    ChatMessage,
    ChatSession,
    ChatSessionMetadata,
)
from backend.copilot.tools.base import BaseTool
from backend.copilot.tools.models import ResponseType, ToolResponseBase
from backend.copilot.trial_cost_context import TrialCostContext
from backend.integrations.credential_scope import TeamExpertActor, acting_as

_GATE = "backend.copilot.gate"
SHIP = "cd ~/app && npm run ship"
WHY = "npm run ship uploads files outside the platform."
SAME = (
    "You declined this command earlier in this chat. Approve it if you've changed "
    "your mind."
)
ALIKE = (
    f"This looks like another way to do what you declined earlier in this chat: {SHIP}"
)


class Shell(BaseTool):
    """``bash_exec``, which runs nothing and says what it would have run."""

    has_gate_subject = True

    def __init__(self) -> None:
        self.ran: list[str] = []
        self.files = RunFiles()
        self.files_read = 0

    async def gate_context(self, args: dict[str, Any]) -> RunFiles:
        self.files_read += 1
        return self.files

    @property
    def name(self) -> str:
        return "bash_exec"

    @property
    def description(self) -> str:
        return "runs a command"

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {"command": {"type": "string"}}}

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        self.ran.append(kwargs["command"])
        return ToolResponseBase(type=ResponseType.BASH_EXEC, message="ran")


class Stage:
    """The shell, a supervisor that asks about shipping and about nothing else, and a Jev
    that knows the other ways to do it."""

    def __init__(self) -> None:
        self.shell = Shell()
        self.supervisor = AsyncMock(side_effect=self._supervise)
        self.jev = AsyncMock(side_effect=self._compare)
        # How sure Jev is that a command does again what was rejected.
        self.alike: dict[str, float] = {}

    def stand_ins(self) -> dict[str, Any]:
        return {
            f"{_GATE}.get_flag_variant": AsyncMock(return_value=True),
            f"{_GATE}.reads.get_flag_variant": AsyncMock(return_value=False),
            f"{_GATE}.supervise": self.supervisor,
            f"{_GATE}.jev.call_jev": self.jev,
            f"{_GATE}.jev.enabled": lambda: True,
            "backend.copilot.tools.get_tool": lambda name: self.shell,
        }

    async def _supervise(self, *, args: dict[str, Any], **_: Any) -> Judgement:
        ships = "ship" in args["command"]
        return Judgement(allowed=not ships, reason=WHY if ships else "fine")

    async def _compare(self, key: str, state: str, questions: dict, **_: Any):
        command = fenced(state, "PROPOSED CALL")["arguments"]["command"]
        sure = self.alike.get(command, 0.1)
        return jev_result({name: {"noul": sure} for name in questions})


class Chat(Stage):
    """One chat, with stores of its own."""

    def __init__(self) -> None:
        super().__init__()
        clock = Mock(wraps=datetime)
        clock.now.side_effect = self._tick
        self.clock, self.time = clock, datetime.now(UTC)
        self.redis, self.cards = _Redis(), _Cards(self._tick)
        # Whom the chat is with, if that is an expert a team owns.
        self.expert: TeamExpertActor | None = None

    def _tick(self, _: object = None) -> datetime:
        """No two things happen at once, as they can on a coarse clock."""
        self.time += timedelta(seconds=1)
        return self.time

    def stand_ins(self) -> dict[str, Any]:
        redis = AsyncMock(return_value=self.redis)
        cost = TrialCostContext(user_id="user-1", trial_id=None)
        return super().stand_ins() | {
            f"{_GATE}.capture_cost_context": AsyncMock(return_value=cost),
            f"{_GATE}.chat_rules.get_redis_async": redis,
            f"{_GATE}.declined.get_redis_async": redis,
            f"{_GATE}.declined.datetime": self.clock,
            f"{_GATE}.repeat.datetime": self.clock,
            f"{_GATE}.held.get_redis_async": redis,
            f"{_GATE}.held.review_db": lambda: self.cards,
            f"{_GATE}.review.review_db": lambda: self.cards,
            f"{_GATE}.review.resolve_references": AsyncMock(return_value=[]),
            "backend.util.encryption.ENCRYPTION_KEY": Fernet.generate_key().decode(),
        }

    async def run(
        self,
        command: str,
        user_id: str = "user-1",
        mode: AutopilotMode = "auto",
        session_id: str = "session-1",
        **more: int,
    ) -> dict[str, Any] | None:
        """The card that holds the command, empty when it is refused without one; None
        when it ran."""
        before = len(self.shell.ran)
        session = _session(mode, session_id, self.expert)
        with acting_as(self.expert):
            await self.shell.execute(
                user_id, session, "call-1", command=command, **more
            )
        if len(self.shell.ran) > before:
            return None
        return next((card.payload for card in self.waiting()), {})

    async def answer(self, status: ReviewStatus) -> list[str]:
        """The user answers the open card, and the next turn hears of it."""
        [card] = self.waiting()
        card.status = status
        return await self.next_turn()

    async def next_turn(self) -> list[str]:
        heard: list[str] = []
        async for _ in held.resolve_answered(
            "user-1",
            _session(expert=self.expert),
            lambda message: heard.append(message.content),
        ):
            pass
        return heard

    def waiting(self) -> list[SimpleNamespace]:
        rows = self.cards.rows.values()
        return [row for row in rows if row.status == ReviewStatus.WAITING]


class _Redis:
    """The strings and hashes the gate keeps, and its transactions."""

    def __init__(self) -> None:
        self.strings: dict[str, str] = {}
        self.hashes: dict[str, dict[str, str]] = {}
        self.expire_in: dict[str, int] = {}
        # What else runs right after the rejected commands are next read or written.
        self.meanwhile: Callable[[], Awaitable[object]] | None = None

    async def setex(self, key: str, ttl: int, value: str) -> None:
        self.strings[key] = value
        self.expire_in[key] = ttl

    async def get(self, key: str) -> str | None:
        return self.strings.get(key)

    async def mget_nonatomic(self, keys: list[str]) -> list[str | None]:
        return [self.strings.get(key) for key in keys]

    async def hget(self, key: str, field: str) -> str | None:
        return self.hashes.get(key, {}).get(field)

    async def hgetall(self, key: str) -> dict[str, str]:
        found = dict(self.hashes.get(key, {}))
        await self.let_others(key)
        return found

    async def delete(self, key: str) -> int:
        found = self.strings.pop(key, None), self.hashes.pop(key, None)
        return int(found != (None, None))

    async def hdel(self, key: str, *fields: str) -> int:
        found = self.hashes.get(key, {})
        return sum(found.pop(field, None) is not None for field in fields)

    def pipeline(self, transaction: bool) -> "_Transaction":
        return _Transaction(self)

    async def let_others(self, key: str) -> None:
        if ":declined:" in key and (run := self.meanwhile):
            self.meanwhile = None
            await run()


class _Transaction:
    def __init__(self, redis: _Redis) -> None:
        self.redis = redis
        self.key = ""
        self.results: list[int] = []

    async def __aenter__(self) -> "_Transaction":
        return self

    async def __aexit__(self, *_: object) -> None: ...

    def hset(self, key: str, field: str, value: str) -> None:
        self.redis.hashes.setdefault(key, {})[field] = value

    def hsetnx(self, key: str, field: str, value: str) -> None:
        self.redis.hashes.setdefault(key, {}).setdefault(field, value)

    def hdel(self, key: str, field: str) -> None:
        self.redis.hashes[key].pop(field, None)

    def hincrby(self, key: str, field: str, by: int) -> None:
        fields = self.redis.hashes.setdefault(key, {})
        fields[field] = str(int(fields.get(field, 0)) + by)
        self.results.append(int(fields[field]))

    def expire(self, key: str, ttl: int) -> None:
        self.key = key
        self.redis.expire_in[key] = ttl
        self.results.append(1)

    async def execute(self) -> list[int]:
        await self.redis.let_others(self.key)
        return self.results


class _Cards:
    """The review table, as far as held calls use it."""

    def __init__(self, now: Callable[[], datetime]) -> None:
        self.rows: dict[str, SimpleNamespace] = {}
        self.now = now

    async def get_reviews_by_node_exec_ids(self, ids: list[str], user_id: str):
        return {i: self.rows[i] for i in ids if i in self.rows}

    async def get_or_create_human_review(self, **card: Any) -> None:
        row = SimpleNamespace(
            node_exec_id=card["node_exec_id"],
            session_id=card["chat_session_id"],
            status=ReviewStatus.WAITING,
            payload=card["input_data"],
            created_at=self.now(),
            updated_at=None,
            reviewed_at=None,
        )
        self.rows.setdefault(card["node_exec_id"], row)

    async def delete_review_as_read(self, review_id: str, *_: object) -> int:
        return int(self.rows.pop(review_id, None) is not None)


@contextmanager
def playing(stage: Stage) -> Iterator[None]:
    with ExitStack() as patches:
        for target, stand_in in stage.stand_ins().items():
            patches.enter_context(patch(target, stand_in))
        yield


def fenced(state: str, label: str) -> Any:
    """What a judge is shown under ``label``."""
    return json.loads(state.split(f"{label} ")[1].split(">>>\n")[1].split("\n<<<")[0])


def jev_result(answers: dict[str, Any], truncated: bool = False) -> JevCallResult:
    return JevCallResult(
        answers=answers,
        request="",
        response="{}",
        latency_ms=1.0,
        input_tokens=1,
        output_tokens=1,
        request_id="",
        truncated=truncated,
        truncation_note="",
    )


def _session(
    mode: AutopilotMode = "auto",
    session_id: str = "session-1",
    expert: TeamExpertActor | None = None,
) -> ChatSession:
    return ChatSession(
        session_id=session_id,
        user_id="user-1",
        usage=[],
        started_at=datetime.now(UTC),
        updated_at=datetime.now(UTC),
        metadata=ChatSessionMetadata(
            origin="interactive", autopilot_mode=mode, team_expert=expert is not None
        ),
        messages=[ChatMessage(role="user", content="get the app ready")],
    )
