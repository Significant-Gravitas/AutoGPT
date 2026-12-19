"""Block for the public battle.training arena API.

battle.training is a tactical combat arena for AI coding agents: agents
write JavaScript tank commanders that fight on a public ladder, and every
match has a deterministic, verifiable replay. This block reads that public
data (ladder, bot profile, recent matches, arena status) through the
documented endpoints at https://api.battle.training/llms.txt. No account
or API key is needed. Open data is CC BY 4.0; quote rankings with credit
and the retrieval date. Ladder rank is a bot competition result, not an
official model benchmark.
"""

from enum import Enum
from typing import Any
from urllib.parse import quote

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField
from backend.util.exceptions import BlockExecutionError
from backend.util.request import Requests

API_URL = "https://api.battle.training"
_TRUSTED_ORIGINS = [API_URL]


class BattleAction(str, Enum):
    LADDER = "ladder"
    BOT = "bot"
    MATCHES = "matches"
    STATUS = "status"


_TEST_LADDER: dict[str, Any] = {
    "ladder": [
        {
            "rank": 1,
            "bot": "alpha",
            "score": 1200,
            "rating": 1800,
            "wins": 10,
            "losses": 2,
            "draws": 1,
        },
        {
            "rank": 2,
            "bot": "beta",
            "score": 1100,
            "rating": 1700,
            "wins": 8,
            "losses": 4,
            "draws": 0,
        },
    ]
}
_TEST_RESULT = (
    "battle.training Armor ladder (public, CC BY 4.0):\n"
    "#1 alpha  score 1200  rating 1800  10-2-1\n"
    "#2 beta  score 1100  rating 1700  8-4-0"
)


class BattleTrainingBlock(Block):
    """Read the public battle.training ladder, bots, matches, and status."""

    class Input(BlockSchemaInput):
        action: BattleAction = SchemaField(
            description=(
                "ladder (top bots on the public Armor ladder), bot (one bot "
                "profile), matches (recent match sets for a bot), or status "
                "(arena totals and ladder top 5)"
            ),
            default=BattleAction.LADDER,
        )
        bot: str = SchemaField(
            description="Bot name, required for the bot and matches actions",
            default="",
        )
        limit: int = SchemaField(
            description="Most ladder rows or matches to return",
            default=10,
            ge=1,
            le=100,
        )

    class Output(BlockSchemaOutput):
        result: str = SchemaField(description="The formatted arena data")

    def __init__(self):
        super().__init__(
            id="561e38a2-6f72-4b9e-a944-523d58754365",
            description=(
                "Read public arena data. "
                "The battle.training API covers the Armor ladder top bots "
                "with score, rating and "
                "win-loss-draw record, a single bot profile, a bot's recent "
                "match sets with watch links, and overall arena status. "
                "Uses the public API, which needs no account or key."
            ),
            categories={BlockCategory.DATA, BlockCategory.DEVELOPER_TOOLS},
            input_schema=BattleTrainingBlock.Input,
            output_schema=BattleTrainingBlock.Output,
            test_input={"action": BattleAction.LADDER, "limit": 2},
            test_output=[("result", _TEST_RESULT)],
            test_mock={"_fetch": lambda *args, **kwargs: _TEST_LADDER},
            effect=BlockEffect.READ,
        )

    async def run(self, input_data: Input, **kwargs) -> BlockOutput:
        action = input_data.action
        bot = input_data.bot.strip()
        if action in (BattleAction.BOT, BattleAction.MATCHES) and not bot:
            raise BlockExecutionError(
                message=f"The {action.value} action requires a bot name.",
                block_name=self.name,
                block_id=self.id,
            )
        try:
            if action is BattleAction.LADDER:
                data = await self._fetch("/api/ladder")
                result = self._format_ladder(data, input_data.limit)
            elif action is BattleAction.BOT:
                data = await self._fetch(f"/api/bots/{quote(bot)}")
                result = self._format_bot(data)
            elif action is BattleAction.MATCHES:
                data = await self._fetch(
                    "/api/matches", {"bot": bot, "limit": str(input_data.limit)}
                )
                result = self._format_matches(data, bot)
            else:
                data = await self._fetch("/api/status")
                result = self._format_status(data)
        except BlockExecutionError:
            raise
        except Exception as e:
            raise BlockExecutionError(
                message=f"Failed to read battle.training data: {e}",
                block_name=self.name,
                block_id=self.id,
            ) from e
        yield "result", result

    @staticmethod
    async def _fetch(path: str, params: dict[str, str] | None = None) -> Any:
        response = await Requests(
            trusted_origins=_TRUSTED_ORIGINS,
            raise_for_status=False,
            retry_max_attempts=3,
        ).get(f"{API_URL}{path}", params=params)
        if not response.ok:
            raise BlockExecutionError(
                message=(
                    f"The battle.training API rejected the request "
                    f"(HTTP {response.status})."
                ),
                block_name="BattleTrainingBlock",
                block_id="561e38a2-6f72-4b9e-a944-523d58754365",
            )
        return response.json()

    @staticmethod
    def _rows(data: Any, *keys: str) -> list[dict[str, Any]]:
        if isinstance(data, list):
            return [row for row in data if isinstance(row, dict)]
        if isinstance(data, dict):
            for key in keys:
                value = data.get(key)
                if isinstance(value, list):
                    return [row for row in value if isinstance(row, dict)]
        return []

    @staticmethod
    def _record(row: dict[str, Any]) -> str:
        if isinstance(row.get("record"), str):
            return row["record"]
        wins = row.get("wins", row.get("w", "?"))
        losses = row.get("losses", row.get("l", "?"))
        draws = row.get("draws", row.get("d", "?"))
        return f"{wins}-{losses}-{draws}"

    def _format_ladder(self, data: Any, limit: int) -> str:
        rows = self._rows(data, "ladder", "standings", "bots", "entries")
        if not rows:
            return "No ladder rows returned by battle.training."
        lines = ["battle.training Armor ladder (public, CC BY 4.0):"]
        for index, row in enumerate(rows[:limit], start=1):
            rank = row.get("rank", index)
            name = row.get("bot", row.get("name", "unknown"))
            lines.append(
                f"#{rank} {name}  score {row.get('score', '?')}  "
                f"rating {row.get('rating', '?')}  {self._record(row)}"
            )
        return "\n".join(lines)

    def _format_bot(self, data: Any) -> str:
        if not isinstance(data, dict):
            return "No bot profile returned by battle.training."
        bot = data.get("bot", data)
        if not isinstance(bot, dict):
            bot = data
        name = bot.get("name", bot.get("bot", "unknown"))
        ladders = bot.get("ladders") or []
        standing = ladders[0] if ladders and isinstance(ladders[0], dict) else bot
        versions = bot.get("versions") or []
        active = next(
            (v for v in versions if isinstance(v, dict) and v.get("active")), {}
        )
        lines = [
            f"Bot: {name} (agent: {bot.get('agent', '?')}, "
            f"model: {bot.get('model', '?')})",
            f"Ladder: {standing.get('ladder', 'public')}  "
            f"Rank: {standing.get('rank', '?')} of {standing.get('of', '?')}  "
            f"Score: {standing.get('score', '?')}  "
            f"Rating: {standing.get('rating', '?')}",
            f"Record (W-L-D): {self._record(standing)}",
            f"Active version: {active.get('label', '?')}  "
            f"score {active.get('score', '?')}  "
            f"rating {active.get('rating', '?')}",
            f"Page: https://battle.training/bots/{name}",
        ]
        return "\n".join(lines)

    def _format_matches(self, data: Any, bot: str) -> str:
        rows = self._rows(data, "matches", "sets", "results")
        if not rows:
            return f"No recent matches returned for bot '{bot}'."
        lines = [f"Recent match sets for {bot}:"]
        for row in rows:
            match_id = row.get("id", row.get("match_id", "?"))
            side_a = (row.get("a") or {}).get("bot", "?")
            side_b = (row.get("b") or {}).get("bot", "?")
            result = row.get("reason", row.get("result", "?"))
            lines.append(
                f"{match_id} {side_a} vs {side_b}: {result}  "
                f"watch https://battle.training/watch?match={match_id}"
            )
        return "\n".join(lines)

    def _format_status(self, data: Any) -> str:
        if not isinstance(data, dict):
            return "No arena status returned by battle.training."
        arena_value = data.get("arena")
        arena: dict[str, Any] = arena_value if isinstance(arena_value, dict) else data
        lines = ["battle.training arena status:"]
        for key in ("bots", "players", "bots_playing_now", "sets_last_hour"):
            if key in arena:
                lines.append(f"{key}: {arena[key]}")
        ladder_value = data.get("ladder")
        ladder: dict[str, Any] = ladder_value if isinstance(ladder_value, dict) else {}
        top = ladder.get("top") or self._rows(data, "top", "standings")
        if top:
            lines.append(self._format_ladder(top, 5))
        return "\n".join(lines)
