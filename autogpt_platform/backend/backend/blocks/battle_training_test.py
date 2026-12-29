"""Unit tests for the battle.training block, with the API mocked away."""

from typing import Any

import pytest

from backend.blocks import battle_training
from backend.blocks.battle_training import BattleAction, BattleTrainingBlock
from backend.util.exceptions import BlockExecutionError


async def run_block(
    monkeypatch: pytest.MonkeyPatch, payload: Any, **input_kwargs: Any
) -> list[tuple[str, Any]]:
    block = BattleTrainingBlock()
    requested: list[Any] = []

    async def fake_fetch(path: str, params: dict[str, str] | None = None) -> Any:
        requested.append((path, params))
        return payload

    monkeypatch.setattr(block, "_fetch", fake_fetch)
    outputs = [
        item async for item in block.run(BattleTrainingBlock.Input(**input_kwargs))
    ]
    run_block.requested = requested  # type: ignore[attr-defined]
    return outputs


@pytest.mark.asyncio
async def test_ladder_formats_rows_and_honours_limit(
    monkeypatch: pytest.MonkeyPatch,
):
    payload = {
        "ladder": [
            {
                "rank": 1,
                "bot": "alpha",
                "score": 9,
                "rating": 8,
                "wins": 3,
                "losses": 1,
                "draws": 0,
            },
            {"rank": 2, "bot": "beta", "score": 7, "rating": 6, "record": "2-2-1"},
        ]
    }
    outputs = await run_block(monkeypatch, payload, action=BattleAction.LADDER, limit=1)
    assert outputs == [
        (
            "result",
            "battle.training Armor ladder (public, CC BY 4.0):\n"
            "#1 alpha  score 9  rating 8  3-1-0",
        )
    ]
    assert run_block.requested == [("/api/ladder", None)]  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_bot_profile_and_matches(monkeypatch: pytest.MonkeyPatch):
    profile = {
        "name": "alpha",
        "agent": "codex",
        "model": "gpt-x",
        "ladders": [
            {
                "ladder": "Armor",
                "rank": 1,
                "of": 50,
                "score": 9,
                "rating": 8,
                "wins": 3,
                "losses": 1,
                "draws": 0,
            }
        ],
        "versions": [{"label": "v2", "active": True, "score": 9, "rating": 8}],
    }
    outputs = await run_block(
        monkeypatch, profile, action=BattleAction.BOT, bot="alpha"
    )
    assert "Bot: alpha" in outputs[0][1]
    assert "Active version: v2" in outputs[0][1]

    matches = {
        "matches": [
            {"id": "m1", "a": {"bot": "alpha"}, "b": {"bot": "beta"}, "reason": "ko"}
        ]
    }
    outputs = await run_block(
        monkeypatch, matches, action=BattleAction.MATCHES, bot="alpha", limit=5
    )
    assert "m1 alpha vs beta: ko" in outputs[0][1]
    assert run_block.requested == [  # type: ignore[attr-defined]
        ("/api/matches", {"bot": "alpha", "limit": "5"})
    ]


@pytest.mark.asyncio
async def test_status_includes_arena_totals_and_top(
    monkeypatch: pytest.MonkeyPatch,
):
    payload = {
        "arena": {"bots": 42, "sets_last_hour": 7},
        "ladder": {
            "top": [
                {"rank": 1, "bot": "alpha", "score": 9, "rating": 8, "record": "3-1-0"}
            ]
        },
    }
    outputs = await run_block(monkeypatch, payload, action=BattleAction.STATUS)
    assert "bots: 42" in outputs[0][1]
    assert "#1 alpha" in outputs[0][1]


@pytest.mark.asyncio
async def test_bot_actions_require_a_bot_name(
    monkeypatch: pytest.MonkeyPatch,
):
    block = BattleTrainingBlock()
    with pytest.raises(BlockExecutionError):
        async for _ in block.run(BattleTrainingBlock.Input(action=BattleAction.BOT)):
            pass


@pytest.mark.asyncio
async def test_empty_and_invalid_payloads(monkeypatch: pytest.MonkeyPatch):
    outputs = await run_block(monkeypatch, {}, action=BattleAction.LADDER)
    assert outputs == [("result", "No ladder rows returned by battle.training.")]

    outputs = await run_block(monkeypatch, "nope", action=BattleAction.BOT, bot="alpha")
    assert outputs == [("result", "No bot profile returned by battle.training.")]

    outputs = await run_block(
        monkeypatch, {"matches": []}, action=BattleAction.MATCHES, bot="alpha"
    )
    assert outputs == [("result", "No recent matches returned for bot 'alpha'.")]

    outputs = await run_block(monkeypatch, [], action=BattleAction.STATUS)
    assert outputs == [("result", "No arena status returned by battle.training.")]

    # List payloads and a status without a nested arena/ladder object.
    outputs = await run_block(
        monkeypatch,
        [{"name": "alpha", "score": 9, "rating": 8, "w": 3, "l": 1, "d": 0}],
        action=BattleAction.LADDER,
    )
    assert "#1 alpha  score 9  rating 8  3-1-0" in outputs[0][1]

    outputs = await run_block(
        monkeypatch, {"bots": 3, "players": 2}, action=BattleAction.STATUS
    )
    assert "bots: 3" in outputs[0][1]
    assert "players: 2" in outputs[0][1]


@pytest.mark.asyncio
async def test_fetch_failure_is_wrapped(monkeypatch: pytest.MonkeyPatch):
    block = BattleTrainingBlock()

    async def failing_fetch(path: str, params: dict[str, str] | None = None) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(block, "_fetch", failing_fetch)
    with pytest.raises(BlockExecutionError):
        async for _ in block.run(BattleTrainingBlock.Input()):
            pass


class _FakeResponse:
    def __init__(self, ok: bool, status: int, payload: Any):
        self.ok = ok
        self.status = status
        self._payload = payload

    def json(self) -> Any:
        return self._payload


@pytest.mark.asyncio
async def test_fetch_uses_trusted_origin_and_checks_status(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[Any] = []
    responses = [
        _FakeResponse(True, 200, {"ladder": []}),
        _FakeResponse(False, 503, {}),
    ]

    class FakeRequests:
        def __init__(self, **kwargs: Any):
            calls.append(kwargs)

        async def get(self, url: str, params: dict[str, str] | None = None):
            calls.append((url, params))
            return responses.pop(0)

    monkeypatch.setattr(battle_training, "Requests", FakeRequests)

    assert await BattleTrainingBlock._fetch("/api/ladder") == {"ladder": []}
    assert calls[0]["trusted_origins"] == ["https://api.battle.training"]
    assert calls[1] == ("https://api.battle.training/api/ladder", None)

    with pytest.raises(BlockExecutionError):
        await BattleTrainingBlock._fetch("/api/status")
