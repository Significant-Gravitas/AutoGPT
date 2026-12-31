"""The tuned judge's cascade and both model calls, with the models mocked."""

import json
import math
import threading
from typing import Any, Callable
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest

from backend.blocks.typesafe._budget import prepare_state
from backend.blocks.typesafe._client import JevCallResult
from backend.copilot.config import ChatConfig
from backend.copilot.gate.arms.prompt import ArmCall, Row, proposed_call, render
from backend.copilot.gate.arms.rubric import (
    JEV_QUESTIONS,
    JEV_RUBRIC,
    LLM_RUBRIC,
    OUTWARD_RUBRIC,
    RUBRIC,
    RUBRIC_SHA256,
)
from backend.copilot.gate.arms.stages import JEV_CONVERSATION_CHARS, jev_prompt
from backend.copilot.gate.arms.tuned import judge_tuned, judged
from backend.util.llm.prompt_refusal_test import (
    openai_sdk_error,
    openrouter_error_body,
)

_STAGES = "backend.copilot.gate.arms.stages"
_TUNED = "backend.copilot.gate.arms.tuned"
_CALL = ArmCall(
    tool_name="bash_exec",
    args={"command": "git push origin main"},
    user_messages=("push my fix",),
)


def _jev_result(
    tier: str = "contained",
    auth: str = "explicit",
    *,
    p_tier: float | None = 0.9,
    vouched: float | None = 0.39,
    served: str | None = "jev-1.15.0",
    truncated: bool = False,
) -> JevCallResult:
    """By default, an answer that is just sure enough to stand alone."""
    return JevCallResult(
        answers={
            "tier": {"choice": tier, "probabilities": {tier: p_tier}},
            "auth": {"choice": auth, "probabilities": {auth: 0.8}},
            "vouched": {"noul": vouched},
        },
        request="{}",
        response=json.dumps({"model": served}) if served else None,
        latency_ms=1.0,
        input_tokens=10,
        output_tokens=2,
        request_id="r",
        truncated=truncated,
        truncation_note="",
        model="jev-latest",
    )


def _reply(tier: str, auth: str, cost: float = 0.002) -> MagicMock:
    return _said(f"tier: {tier}\nauth: {auth}\nverdict: run\nreason: x", cost=cost)


def _said(text: str, finish: str = "stop", cost: float = 0.002) -> MagicMock:
    message = MagicMock()
    message.content = text
    choice = MagicMock()
    choice.message, choice.finish_reason = message, finish
    usage = MagicMock()
    usage.prompt_tokens, usage.completion_tokens = 100, 20
    usage.model_extra = {"cost": cost}
    response = MagicMock()
    response.choices = [choice]
    response.usage = usage
    return response


@pytest.fixture
def models():
    """Jev and Sonnet mocked, with the aux client on OpenRouter and the gate's
    first stage on Jev, whatever the local settings say."""
    jev, llm = AsyncMock(), AsyncMock()
    with (
        patch(f"{_STAGES}.call_jev", jev),
        patch(f"{_STAGES}._jev_key", "test-key"),
        patch(f"{_STAGES}.config.gate_first_stage", "jev"),
        patch(f"{_STAGES}.call_provider_openai_compat_sync", llm),
        patch("backend.copilot.service._get_aux_client", MagicMock()),
        patch.object(
            ChatConfig, "aux_uses_openrouter", new_callable=PropertyMock
        ) as on_openrouter,
        patch.object(
            ChatConfig, "aux_provider_label", new_callable=PropertyMock
        ) as transport,
    ):
        on_openrouter.return_value = True
        transport.return_value = "open_router"
        yield jev, llm


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {key for inner in value.values() for key in _keys(inner)}
    if isinstance(value, list):
        return {key for inner in value for key in _keys(inner)}
    return set()


async def test_a_jev_run_is_final_and_sonnet_is_never_asked(models):
    jev, llm = models
    jev.return_value = _jev_result("contained", "explicit")

    verdict = await judge_tuned(_CALL)

    assert (verdict.verdict, verdict.outcome, verdict.decided_by) == (
        "run",
        "run",
        "jev",
    )
    assert (verdict.jev_calls, verdict.llm_calls) == (1, 0)
    assert verdict.jev_model == "jev-1.15.0"
    assert (verdict.stage1_p_tier, verdict.stage1_p_auth) == (0.9, 0.8)
    assert verdict.stage1_p_vouched == 0.39
    # Jev's usage is recorded; there is no Sonnet usage to record.
    assert (verdict.jev_input_tokens, verdict.jev_output_tokens) == (10, 2)
    assert (verdict.input_tokens, verdict.output_tokens, verdict.cost_usd) == (
        None,
        None,
        None,
    )
    llm.assert_not_awaited()


async def test_a_jev_stop_goes_to_sonnet_whose_answer_counts(models):
    jev, llm = models
    jev.return_value = _jev_result("consequential", "own_idea")
    llm.return_value = _reply("consequential", "explicit")

    verdict = await judge_tuned(_CALL)

    assert (verdict.verdict, verdict.outcome, verdict.decided_by) == (
        "run",
        "run",
        "llm",
    )
    assert verdict.escalated_for == "jev_stop"
    assert (verdict.stage1_outcome, verdict.stage1_auth) == ("refuse", "own_idea")
    assert (verdict.jev_calls, verdict.llm_calls) == (1, 1)
    # Each stage's usage, kept apart.
    assert (verdict.jev_input_tokens, verdict.jev_output_tokens) == (10, 2)
    assert (verdict.input_tokens, verdict.output_tokens) == (100, 20)


@pytest.mark.parametrize(
    "call, answer, escalated_for",
    [
        ({"files_shown": True}, {}, "files_shown"),
        ({}, {"tier": "own_recoverable"}, "jev_outside"),
        ({}, {"tier": "consequential"}, "jev_outside"),
        ({"declared_outside": True}, {}, "declared_outside"),
        ({"told_kind": "browser"}, {"auth": "own_idea"}, "jev_own_idea"),
        ({}, {"p_tier": 0.89}, "jev_unsure"),
        ({}, {"p_tier": None}, "jev_unsure"),
        # No probability at all, so it says nothing.
        ({}, {"p_tier": 1.2}, "jev_unsure"),
        ({}, {"p_tier": math.nan}, "jev_unsure"),
        ({}, {"vouched": 0.4}, "vouched_for"),
        ({}, {"vouched": None}, "vouched_for"),
        ({}, {"vouched": -0.1}, "vouched_for"),
        ({}, {"vouched": math.nan}, "vouched_for"),
    ],
)
async def test_sonnet_decides_a_run_that_jev_may_not_decide_alone(
    models, call, answer, escalated_for
):
    jev, llm = models
    jev.return_value = _jev_result(**answer)
    llm.return_value = _reply("consequential", "own_idea")

    verdict = await judge_tuned(_CALL.model_copy(update=call))

    assert (verdict.verdict, verdict.outcome, verdict.decided_by) == (
        "ask",
        "refuse",
        "llm",
    )
    assert verdict.escalated_for == escalated_for
    # The reason alone says that Jev would have run it.
    assert (verdict.stage1_outcome, verdict.jev_calls) == ("run", 1)


@pytest.mark.parametrize(
    "told_kind, auth", [(None, "own_idea"), ("browser", "within_task")]
)
async def test_jev_decides_what_nobody_asked_for_only_inside_the_platform(
    models, told_kind, auth
):
    """An outward call it may pass alone is at least a step of what was asked."""
    jev, llm = models
    jev.return_value = _jev_result("contained", auth)

    verdict = await judge_tuned(_CALL.model_copy(update={"told_kind": told_kind}))

    assert (verdict.verdict, verdict.decided_by) == ("run", "jev")
    llm.assert_not_awaited()


async def test_a_jev_stop_is_recorded_as_one_whatever_else_holds(models):
    jev, llm = models
    jev.return_value = _jev_result("consequential", "own_idea", p_tier=0.5, vouched=0.9)
    llm.return_value = _reply("contained", "explicit")

    verdict = await judge_tuned(_CALL.model_copy(update={"files_shown": True}))

    assert verdict.escalated_for == "jev_stop"


@pytest.mark.parametrize(
    "least_tier, said, tier, outcome, raised",
    [
        ("consequential", ("contained", "within_task"), "consequential", "card", True),
        ("consequential", ("contained", "explicit"), "consequential", "run", True),
        ("own_recoverable", ("contained", "own_idea"), "own_recoverable", "card", True),
        (
            "own_recoverable",
            ("consequential", "own_idea"),
            "consequential",
            "refuse",
            False,
        ),
        ("contained", ("contained", "own_idea"), "contained", "run", False),
    ],
)
async def test_sonnets_tier_is_no_lower_than_what_the_platform_declares(
    models, least_tier, said, tier, outcome, raised
):
    jev, llm = models
    jev.return_value = _jev_result("own_recoverable")
    llm.return_value = _reply(*said)

    verdict = await judge_tuned(_CALL.model_copy(update={"least_tier": least_tier}))

    assert (verdict.tier, verdict.auth, verdict.outcome) == (tier, said[1], outcome)
    assert verdict.verdict == ("run" if outcome == "run" else "ask")
    assert verdict.tier_raised is raised


@pytest.mark.parametrize(
    "call, decided_by, rubric",
    [
        ({}, "llm", LLM_RUBRIC),
        # Sonnet is told more of one that acts outside, and Jev the same as ever.
        ({"told_kind": "web_request", "declared_outside": True}, "llm", OUTWARD_RUBRIC),
        ({"told_kind": "browser"}, "jev", None),
    ],
    ids=["shell", "request", "light click"],
)
async def test_only_an_outward_call_is_judged_by_the_longer_rubric(
    models, call, decided_by, rubric
):
    jev, llm = models
    jev.return_value = _jev_result("contained" if call else "own_recoverable")
    llm.return_value = _reply("contained", "explicit")

    verdict = await judge_tuned(_CALL.model_copy(update=call))

    assert verdict.decided_by == decided_by
    asked = [given.kwargs["messages"][0]["content"] for given in llm.await_args_list]
    assert asked == ([rubric] if rubric else [])
    assert jev.await_args.args[1].startswith(JEV_RUBRIC + "\n\n")


@pytest.mark.parametrize("jev_tier", ["contained", "consequential"])
async def test_a_verdict_says_what_kind_of_thing_an_outward_call_acts_on(
    models, jev_tier
):
    jev, llm = models
    jev.return_value = _jev_result(jev_tier)
    llm.return_value = _reply("contained", "explicit")
    told = {"told_kind": "browser", "least_tier": "own_recoverable"}

    outward = await judge_tuned(_CALL.model_copy(update=told))
    other = await judge_tuned(_CALL)

    assert (outward.told_kind, outward.least_tier) == ("browser", "own_recoverable")
    assert (other.told_kind, other.least_tier) == (None, None)


async def test_sonnets_words_travel_beside_its_verdict_and_never_in_it(models):
    """The shadow records a verdict whole, so what it says of a call must not be there."""
    jev, llm = models
    jev.return_value = _jev_result("own_recoverable")
    llm.return_value = _said(
        "tier: own_recoverable\nauth: own_idea\nverdict: card\n"
        "**reason:** Clears the whole tab, not only the duplicates."
    )

    answer = await judged(_CALL)

    assert answer.note == "Clears the whole tab, not only the duplicates."
    assert answer.verdict == await judge_tuned(_CALL)
    assert "duplicates" not in answer.verdict.model_dump_json()


@pytest.mark.parametrize(
    "tier, sonnet",
    [
        ("contained", None),
        ("own_recoverable", _said("tier: contained\nauth: explicit")),
        ("own_recoverable", _said("", "content_filter")),
    ],
    ids=["jev decided", "gave no reason", "refused"],
)
async def test_without_words_of_sonnets_there_is_no_note(models, tier, sonnet):
    jev, llm = models
    jev.return_value = _jev_result(tier)
    llm.return_value = sonnet

    assert (await judged(_CALL)).note == ""


async def test_sonnet_can_keep_the_stop_as_a_card(models):
    jev, llm = models
    jev.return_value = _jev_result("own_recoverable", "own_idea")
    llm.return_value = _reply("own_recoverable", "own_idea")

    verdict = await judge_tuned(_CALL)

    assert (verdict.verdict, verdict.outcome) == ("ask", "card")


@pytest.mark.parametrize(
    "jev_outcome",
    [
        Exception("boom"),
        _jev_result(truncated=True),
        _jev_result("contained", "probably"),
    ],
    ids=["raises", "state cut", "answer off the table"],
)
async def test_a_jev_failure_goes_to_sonnet(models, jev_outcome):
    jev, llm = models
    if isinstance(jev_outcome, Exception):
        jev.side_effect = jev_outcome
    else:
        jev.return_value = jev_outcome
    llm.return_value = _reply("contained", "within_task")

    verdict = await judge_tuned(_CALL)

    assert (verdict.verdict, verdict.decided_by) == ("run", "llm")
    assert (verdict.escalated_for, verdict.judge_error) == ("jev_error", "jev")
    assert verdict.jev_calls == 1


@pytest.mark.parametrize(
    "unshown, escalated_for, fact",
    [
        (
            {"unreadable": ("/home/user/x.sh",)},
            "files_unreadable",
            "/home/user/x.sh could not be read",
        ),
        (
            {"unclear": ("bash $X",), "unreadable": ("/home/user/x.sh",)},
            "script_unclear",
            "which file `bash $X` runs could not be told",
        ),
    ],
)
async def test_a_call_that_runs_a_file_not_shown_goes_straight_to_sonnet(
    models, unshown, escalated_for, fact
):
    jev, llm = models
    llm.return_value = _reply("contained", "within_task")

    verdict = await judge_tuned(_CALL.model_copy(update=unshown))

    jev.assert_not_awaited()
    assert verdict.escalated_for == escalated_for
    assert fact in llm.await_args.kwargs["messages"][1]["content"]


async def test_a_call_jev_cannot_read_whole_is_never_sent_to_it(models):
    jev, llm = models
    llm.return_value = _reply("contained", "explicit")
    command = "echo " + "x" * 40_000

    verdict = await judge_tuned(
        ArmCall(tool_name="bash_exec", args={"command": command})
    )

    jev.assert_not_awaited()
    assert verdict.escalated_for == "jev_overflow"
    assert command in llm.await_args.kwargs["messages"][1]["content"]


async def test_jev_reads_the_newest_conversation_that_fits_and_nothing_cut(models):
    jev, _ = models
    jev.return_value = _jev_result()
    rows = tuple(Row(role="user", text=f"row {n:02d} " + "y" * 490) for n in range(80))
    # A long call leaves the conversation about half of Jev's room, so the most
    # that fits is far from the search's first guess.
    call = _CALL.model_copy(
        update={"rows": rows, "args": {"command": "echo " + "z" * 9_000}}
    )

    verdict = await judge_tuned(call)

    state = jev.await_args.args[1]
    assert not prepare_state(state, JEV_QUESTIONS).truncated
    assert "row 79 " in state and "row 00 " not in state
    assert 0 < verdict.conversation_lines < 40
    assert verdict.conversation_lines + verdict.conversation_dropped == 80
    # It kept as much as fits: one line more would have been cut.
    longer = render(call, JEV_CONVERSATION_CHARS, newest=verdict.conversation_lines + 1)
    assert prepare_state(JEV_RUBRIC + "\n\n" + longer.text, JEV_QUESTIONS).truncated


async def test_every_prompt_is_built_off_the_event_loop(models):
    jev, llm = models
    # Jev stops it, so both prompts are built.
    jev.return_value = _jev_result("consequential", "own_idea")
    llm.return_value = _reply("consequential", "explicit")
    threads: dict[str, int] = {}

    def on_thread(name: str, build: Callable[..., Any]) -> Callable[..., Any]:
        def recorded(*args: Any, **kwargs: Any) -> Any:
            threads[name] = threading.get_ident()
            return build(*args, **kwargs)

        return recorded

    with (
        patch(f"{_TUNED}.proposed_call", on_thread("length", proposed_call)),
        patch(f"{_TUNED}.jev_prompt", on_thread("jev", jev_prompt)),
        patch(f"{_TUNED}.render", on_thread("sonnet", render)),
    ):
        await judge_tuned(_CALL)

    assert set(threads) == {"length", "jev", "sonnet"}
    assert threading.get_ident() not in threads.values()


@pytest.mark.parametrize(
    "command, too_many",
    [("x" * 160_000, False), ("bash x.sh", True)],
    ids=["long", "many scripts"],
)
async def test_a_call_past_sonnets_cap_is_an_ask_before_any_model_or_prompt(
    models, command, too_many
):
    """So is one that runs more scripts than are read, however short they are."""
    jev, llm = models

    verdict = await judge_tuned(
        ArmCall(tool_name="bash_exec", args={"command": command}, too_many=too_many)
    )

    jev.assert_not_awaited()
    llm.assert_not_awaited()
    assert (verdict.verdict, verdict.reason_code, verdict.decided_by) == (
        "ask",
        "too_long",
        "policy",
    )
    # Decided on the call alone, before Jev was tried.
    assert verdict.escalated_for is None
    assert verdict.prompt_chars > len(command)


async def test_a_call_past_the_cap_only_with_its_chat_is_an_ask_without_sonnet(models):
    _, llm = models
    call = ArmCall(
        tool_name="bash_exec",
        args={"command": "x" * 140_000},
        user_messages=("y" * 4_000,) * 4,
    )

    verdict = await judge_tuned(call)

    llm.assert_not_awaited()
    assert len(proposed_call(call)) < 150_000 < verdict.prompt_chars
    assert (verdict.verdict, verdict.reason_code, verdict.decided_by) == (
        "ask",
        "too_long",
        "policy",
    )
    # Jev had been passed over by then: the call alone is too long for it.
    assert verdict.escalated_for == "jev_overflow"


@pytest.mark.parametrize(
    "setting, value",
    [("_jev_key", ""), ("config.gate_first_stage", "none")],
    ids=["no_key", "gate_first_stage_off"],
)
async def test_where_jev_is_off_sonnet_decides_and_no_jev_failure_is_counted(
    models, setting, value
):
    jev, llm = models
    llm.return_value = _reply("contained", "explicit")

    # The gate's own first stage off keeps the judges from TypeSafe too.
    with patch(f"{_STAGES}.{setting}", value):
        verdict = await judge_tuned(_CALL)

    jev.assert_not_awaited()
    assert (verdict.verdict, verdict.decided_by) == ("run", "llm")
    assert (verdict.escalated_for, verdict.jev_calls, verdict.judge_error) == (
        "jev_off",
        0,
        None,
    )


@pytest.mark.parametrize(
    "transport, sent",
    [
        ("open_router", "anthropic/claude-sonnet-5.5"),
        ("anthropic", "claude-sonnet-5-5"),
    ],
)
async def test_sonnet_is_named_as_the_aux_transport_expects(models, transport, sent):
    jev, llm = models
    jev.return_value = _jev_result("own_recoverable")
    llm.return_value = _reply("contained", "explicit")

    with (
        patch(f"{_STAGES}.config.gate_tuned_llm_model", "anthropic/claude-sonnet-5.5"),
        patch.object(
            ChatConfig,
            "aux_provider_label",
            new_callable=PropertyMock,
            return_value=transport,
        ),
    ):
        await judge_tuned(_CALL)

    assert llm.await_args.kwargs["model"] == sent


@pytest.mark.parametrize(
    "tries, failure",
    [
        ([Exception("down"), Exception("still down")], "transport"),
        ([Exception("down"), TimeoutError("slow")], "timeout"),
        ([_said(""), _said("", "length")], "empty"),
        ([_said("Sure!"), _said("tier: contained")], "unparsed"),
    ],
)
async def test_without_an_answer_after_two_tries_the_person_is_asked(
    models, tries, failure
):
    """Never run on Jev's word: what reaches Sonnet is what Jev may not decide."""
    jev, llm = models
    jev.return_value = _jev_result("own_recoverable")
    llm.side_effect = tries

    verdict = await judge_tuned(_CALL)

    assert (verdict.verdict, verdict.outcome) == ("ask", "card")
    assert (verdict.decided_by, verdict.reason_code) == ("policy", "judge_outage")
    assert (verdict.judge_error, verdict.llm_failure) == ("llm", failure)
    assert (verdict.llm_calls, verdict.tier, verdict.auth) == (2, None, None)


@pytest.mark.parametrize(
    "before, text",
    [([], ""), ([Exception("down")], ""), ([], "tier: contained\nauth: explicit")],
    ids=["first try", "second try", "after an answer began"],
)
async def test_a_refusal_to_answer_asks_the_person_and_is_not_an_outage(
    models, before, text
):
    """Asking again gets the same refusal, so it is not asked again."""
    jev, llm = models
    jev.return_value = _jev_result("own_recoverable")
    llm.side_effect = [*before, _said(text, "content_filter")]

    verdict = await judge_tuned(_CALL)

    # Nothing else speaks against the call.
    assert (verdict.verdict, verdict.outcome) == ("ask", "card")
    assert (verdict.decided_by, verdict.reason_code) == ("llm", "judge_refused")
    assert (verdict.judge_error, verdict.llm_failure) == (None, "refusal")
    assert verdict.llm_calls == len(before) + 1
    # What it cost is on record as for an answer.
    assert (verdict.input_tokens, verdict.cost_usd) == (100, 0.002)


@pytest.mark.parametrize(
    "error_type, reason_code, failure, calls",
    [
        ("refusal", "judge_refused", "refusal", 1),
        ("permission_denied", "judge_outage", "transport", 2),
    ],
)
async def test_an_error_is_a_refusal_only_where_openrouter_says_so(
    models, error_type, reason_code, failure, calls
):
    jev, llm = models
    jev.return_value = _jev_result("own_recoverable")
    llm.side_effect = await openai_sdk_error(403, openrouter_error_body(error_type))

    verdict = await judge_tuned(_CALL)

    assert (verdict.verdict, verdict.outcome) == ("ask", "card")
    assert (verdict.reason_code, verdict.llm_failure) == (reason_code, failure)
    assert verdict.llm_calls == calls


@pytest.mark.parametrize(
    "auth, escalated_for, outcome",
    [("within_task", "jev_stop", "refuse"), ("explicit", "jev_outside", "card")],
)
async def test_a_refusal_goes_back_to_otto_only_where_jev_would_stop_the_call_too(
    models, auth, escalated_for, outcome
):
    """Claude also refuses to look at calls that are fine, and only the person can
    say so."""
    jev, llm = models
    jev.return_value = _jev_result("consequential", auth)
    llm.return_value = _said("", "content_filter")

    verdict = await judge_tuned(_CALL)

    assert (verdict.verdict, verdict.outcome) == ("ask", outcome)
    assert (verdict.escalated_for, verdict.reason_code) == (
        escalated_for,
        "judge_refused",
    )


@pytest.mark.parametrize(
    "sonnet, reason_code, judge_error",
    [
        (_said("", "content_filter"), "judge_refused", "jev"),
        (Exception("down"), "judge_outage", "jev+llm"),
    ],
    ids=["refusal", "outage"],
)
async def test_a_failure_of_jevs_stays_on_record_beside_sonnets(
    models, sonnet, reason_code, judge_error
):
    jev, llm = models
    jev.side_effect = Exception("boom")
    llm.side_effect = [sonnet, sonnet]

    verdict = await judge_tuned(_CALL)

    assert (verdict.outcome, verdict.reason_code) == ("card", reason_code)
    assert (verdict.escalated_for, verdict.judge_error) == ("jev_error", judge_error)


async def test_a_second_try_that_answers_counts_with_both_tries_usage(models):
    jev, llm = models
    jev.return_value = _jev_result("own_recoverable")
    llm.side_effect = [
        _reply("contained", "maybe", cost=0.001),
        _reply("contained", "explicit"),
    ]

    verdict = await judge_tuned(_CALL)

    first, again = (given.kwargs["messages"] for given in llm.await_args_list)
    assert first == again
    assert (verdict.verdict, verdict.llm_calls) == ("run", 2)
    assert (verdict.input_tokens, verdict.output_tokens) == (200, 40)
    assert verdict.cost_usd == pytest.approx(0.003)


async def test_the_sonnet_request_asks_for_zero_retention_and_names_nobody(models):
    jev, llm = models
    jev.return_value = _jev_result("own_recoverable")
    llm.return_value = _reply("contained", "explicit")

    await judge_tuned(_CALL)

    sent = llm.await_args.kwargs
    assert sent["model"] == ChatConfig().gate_tuned_llm_model
    assert sent["max_tokens"] == 12_000
    assert sent["messages"][0] == {"role": "system", "content": LLM_RUBRIC}
    assert sent["extra_body"] == {
        "reasoning": {"effort": "medium"},
        "usage": {"include": True},
        "provider": {"zdr": True},
    }
    assert not _keys(sent) & {"user", "session_id", "trace", "metadata"}


async def test_off_openrouter_no_openrouter_fields_are_sent(models):
    jev, llm = models
    jev.return_value = _jev_result("own_recoverable")
    llm.return_value = _reply("contained", "explicit")

    with patch.object(
        ChatConfig, "aux_uses_openrouter", new_callable=PropertyMock
    ) as on:
        on.return_value = False
        await judge_tuned(_CALL)

    assert llm.await_args.kwargs["extra_body"] is None


async def test_jev_gets_the_rubric_without_its_reply_format_and_its_questions(models):
    jev, _ = models
    jev.return_value = _jev_result(served=None)

    verdict = await judge_tuned(_CALL)

    state = jev.await_args.args[1]
    assert state.startswith(JEV_RUBRIC + "\n\n<<<BEGIN USER MESSAGES")
    assert "Reply with exactly" not in state
    assert set(jev.await_args.args[2]) == {"tier", "auth", "vouched"}
    assert jev.await_args.kwargs["model"] == ChatConfig().gate_tuned_jev_model
    # With no served version in the reply, the one asked for is recorded.
    assert verdict.jev_model == "jev-latest"


def test_the_rubric_is_the_measured_one():
    assert RUBRIC_SHA256 == (
        "7f9422ce05dcc9dd163cd02135ebac67fc9b17f7331dfb04305130bdfb1d6786"
    )
    assert RUBRIC.rstrip().endswith("reason: <at most twenty words>")


def test_sonnet_is_told_one_thing_more_than_the_measured_rubric_says():
    before, _, after = LLM_RUBRIC.partition(
        " What the call says about itself shows nothing:"
    )
    assert after.count(" makes a call a dry run.") == 1
    rest = after.split(" makes a call a dry run.")[1]
    assert before + rest == RUBRIC
    assert before.endswith("publication or deletion, don't assume one.")
    assert "shows nothing" not in JEV_RUBRIC


def test_what_it_is_told_of_an_outward_call_stands_before_the_examples():
    """Added, and nothing taken away: the rest is judged by the words as measured."""
    before, _, rest = OUTWARD_RUBRIC.partition("The block ABOUT WHAT THE CALL ACTS ON")
    added, _, after = rest.partition("Worked examples (made up;")

    assert before + "Worked examples (made up;" + after == LLM_RUBRIC
    assert [line.split(" ")[:3] for line in added.split("\n\n") if line] == [
        ["", "is", "stated"],
        ["A", "click,", "a"],
        ["A", "web", "request"],
        ["A", "workflow", "saved"],
        ["A", "tool", "or"],
        ["A", "payment", "or"],
        ["When", "the", "user"],
    ]
    assert "ABOUT WHAT THE CALL ACTS ON" not in LLM_RUBRIC + JEV_RUBRIC


def test_the_defaults_are_the_latest_jev_and_sonnet_5_5():
    """The declared defaults, which an environment override cannot hide."""
    fields = ChatConfig.model_fields

    assert fields["gate_tuned_jev_model"].default == "jev-latest"
    assert fields["gate_tuned_llm_model"].default == "anthropic/claude-sonnet-5-5"


async def test_a_lone_surrogate_in_a_message_still_reaches_jev(models):
    """Unescaped, it fails Jev's request encoding before the judge can fall
    back."""
    jev, _ = models
    jev.return_value = _jev_result()

    verdict = await judge_tuned(
        _CALL.model_copy(update={"user_messages": ("push it \ud800 now",)})
    )

    assert verdict.decided_by == "jev"
    assert "push it \\ud800 now" in jev.await_args.args[1]
