"""Tests for picking the expert a message to Otto belongs to, with Jev."""

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from pytest_mock import MockerFixture

from backend.api.features.experts.models import PROTECTED_SOUL_RULES, Expert
from backend.blocks.typesafe._client import JevCallResult
from backend.copilot import auto_routing


def _expert(
    expert_id: str,
    name: str,
    role: str,
    *,
    archived: bool = False,
    paused: bool = False,
    job_title: str | None = None,
    tagline: str | None = None,
) -> Expert:
    return Expert(
        id=expert_id,
        name=name,
        avatar_url=None,
        role=role,
        job_title=job_title,
        tagline=tagline,
        bio=None,
        skills=[],
        identity="",
        voice_preferences="",
        boundaries="",
        protected_soul_rules=list(PROTECTED_SOUL_RULES),
        is_template=False,
        source_template_id=None,
        is_archived=archived,
        workflows=[],
        schedules_paused_at=datetime.now(UTC) if paused else None,
    )


MAX = _expert("e-max", "Max", "Sales", job_title="Account Executive")
MINA = _expert("e-mina", "Mina", "Bookkeeping", tagline="Keeps the books clean")


def _result(answer: dict | None, *, truncated: bool = False) -> JevCallResult:
    return JevCallResult(
        answers={} if answer is None else {"to": answer},
        request="",
        response=None,
        latency_ms=300.0,
        input_tokens=250,
        output_tokens=5,
        request_id="",
        truncated=truncated,
        truncation_note="",
    )


@pytest.fixture
def team(mocker: MockerFixture):
    def install(experts: list[Expert]) -> AsyncMock:
        db = mocker.MagicMock()
        db.list_experts = AsyncMock(return_value=experts)
        mocker.patch.object(auto_routing, "experts_db", return_value=db)
        return db.list_experts

    install([MAX, MINA])
    return install


@pytest.fixture
def jev(mocker: MockerFixture):
    mocker.patch.object(auto_routing, "_api_key", "test-key")

    def install(**kwargs) -> AsyncMock:
        mock = AsyncMock(**kwargs)
        mocker.patch.object(auto_routing, "call_jev", new=mock)
        return mock

    return install


@pytest.mark.asyncio
async def test_a_sure_pick_returns_that_expert(team, jev):
    call = jev(
        return_value=_result(
            {"choice": "teammate_2", "probabilities": {"teammate_2": 0.92}}
        )
    )

    picked = await auto_routing.pick_expert("user-1", "  Chase the unpaid invoices ")

    assert picked == MINA
    state, questions = call.await_args.args[1], call.await_args.args[2]
    assert state["message"] == "Chase the unpaid invoices"
    criteria = questions["to"].criteria
    assert set(criteria) == {"otto", "teammate_1", "teammate_2"}
    assert criteria["teammate_1"] == "Max, Sales: Account Executive"
    assert criteria["teammate_2"] == "Mina, Bookkeeping: Keeps the books clean"


@pytest.mark.asyncio
async def test_confidence_stands_in_for_missing_probabilities(team, jev):
    jev(return_value=_result({"choice": "teammate_1", "confidence": 0.8}))

    assert await auto_routing.pick_expert("user-1", "Find me leads") == MAX


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        {"choice": "otto", "confidence": 0.99},  # Otto's
        {"choice": "teammate_1", "probabilities": {"teammate_1": 0.6}},  # unsure
        {"choice": "teammate_1"},  # no probability at all
        # A distribution that doesn't back the choice beats its confidence.
        {
            "choice": "teammate_1",
            "confidence": 0.9,
            "probabilities": {"otto": 1.0},
        },
        {"choice": "teammate_1", "probabilities": {"teammate_1": 1.1}},  # > 1
        {"choice": "teammate_1", "confidence": float("nan")},  # not a number
        {"choice": "teammate_9", "confidence": 0.99},  # not on the list
        {"choice": "Max", "confidence": 0.99},  # a name, not a key
        {"choice": 1, "confidence": 0.99},  # not text
        {"pick": "teammate_1"},  # not the shape asked for
        None,  # no answer
    ],
)
async def test_an_unusable_pick_keeps_it_with_otto(team, jev, answer):
    jev(return_value=_result(answer))

    assert await auto_routing.pick_expert("user-1", "Find me leads") is None


@pytest.mark.asyncio
async def test_a_cut_state_keeps_it_with_otto(team, jev):
    jev(
        return_value=_result(
            {"choice": "teammate_1", "confidence": 1.0}, truncated=True
        )
    )

    assert await auto_routing.pick_expert("user-1", "Find me leads") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", [TimeoutError(), asyncio.TimeoutError(), RuntimeError("boom")]
)
async def test_a_failed_call_keeps_it_with_otto(team, jev, failure):
    jev(side_effect=failure)

    assert await auto_routing.pick_expert("user-1", "Find me leads") is None


@pytest.mark.asyncio
async def test_no_key_never_calls_jev(team, jev, mocker: MockerFixture):
    call = jev(return_value=_result({"choice": "teammate_1", "confidence": 1.0}))
    mocker.patch.object(auto_routing, "_api_key", "")

    assert await auto_routing.pick_expert("user-1", "Find me leads") is None
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_empty_message_never_calls_jev(team, jev):
    call = jev(return_value=_result({"choice": "teammate_1", "confidence": 1.0}))

    assert await auto_routing.pick_expert("user-1", "   ") is None
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_only_experts_who_can_take_work_are_offered(team, jev):
    team(
        [
            _expert("e-gone", "Gone", "Support", archived=True),
            _expert("e-paused", "Paused", "Legal", paused=True),
            MAX,
        ]
    )
    call = jev(return_value=_result({"choice": "teammate_1", "confidence": 0.9}))

    assert await auto_routing.pick_expert("user-1", "Find me leads") == MAX
    criteria = call.await_args.args[2]["to"].criteria
    assert set(criteria) == {"otto", "teammate_1"}


@pytest.mark.asyncio
async def test_an_empty_team_never_calls_jev(team, jev):
    team([])
    call = jev(return_value=_result({"choice": "teammate_1", "confidence": 1.0}))

    assert await auto_routing.pick_expert("user-1", "Find me leads") is None
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_team_lookup_keeps_it_with_otto(team, jev):
    team([]).side_effect = RuntimeError("db down")
    call = jev(return_value=_result({"choice": "teammate_1", "confidence": 1.0}))

    assert await auto_routing.pick_expert("user-1", "Find me leads") is None
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_message_and_the_team_are_capped(team, jev):
    team([_expert(f"e-{i}", f"Expert {i}", "Ops") for i in range(30)])
    call = jev(return_value=_result({"choice": "otto", "confidence": 0.9}))

    await auto_routing.pick_expert("user-1", "word " * 1000)

    state, questions = call.await_args.args[1], call.await_args.args[2]
    assert len(state["message"]) <= auto_routing.MAX_MESSAGE_CHARS
    assert len(questions["to"].criteria) == auto_routing.MAX_EXPERTS + 1


@pytest.mark.asyncio
async def test_a_slow_pick_past_the_deadline_keeps_it_with_otto(
    team, jev, mocker: MockerFixture
):
    mocker.patch.object(auto_routing, "_DEADLINE_SECONDS", 0.05)

    async def _slow(*args, **kwargs):
        await asyncio.sleep(1)
        return _result({"choice": "teammate_1", "confidence": 1.0})

    jev(side_effect=_slow)

    assert await auto_routing.pick_expert("user-1", "Find me leads") is None
