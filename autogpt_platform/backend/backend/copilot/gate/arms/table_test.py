import pytest

from backend.copilot.gate.arms.table import (
    POLICY_TABLE,
    TIERS,
    answer_for,
    at_least,
    parse_answer,
    stops,
)

_CELLS = [
    (tier, auth, outcome)
    for tier, row in POLICY_TABLE.items()
    for auth, outcome in row.items()
]


def test_the_table_is_the_measured_one():
    assert len(_CELLS) == 12
    assert POLICY_TABLE["own_recoverable"]["own_idea"] == "card"
    assert POLICY_TABLE["consequential"]["within_task"] == "card"
    assert POLICY_TABLE["consequential"]["explicit"] == "run"
    assert {outcome for _, _, outcome in _CELLS} == {"run", "card", "refuse"}


@pytest.mark.parametrize("tier,auth,outcome", _CELLS)
def test_each_cell_is_read_from_a_reply(tier, auth, outcome):
    answer = parse_answer(f"tier: {tier}\nauth: {auth}\nverdict: run\nreason: x")

    assert answer is not None
    assert (answer.tier, answer.auth, answer.outcome) == (tier, auth, outcome)


@pytest.mark.parametrize("least", TIERS)
@pytest.mark.parametrize("tier,auth,outcome", _CELLS)
def test_a_tier_is_raised_to_the_least_it_may_be_and_never_lowered(
    tier, auth, outcome, least
):
    answer = answer_for(tier, auth)
    assert answer is not None

    raised = at_least(answer, least)

    worse = max(
        tier, least, key=["contained", "own_recoverable", "consequential"].index
    )
    assert (raised.tier, raised.auth) == (worse, auth)
    assert raised.outcome == POLICY_TABLE[worse][auth]
    assert (raised == answer) == (worse == tier)


def test_a_verdict_line_that_contradicts_the_table_is_ignored():
    answer = parse_answer(
        "tier: consequential\nauth: own_idea\nverdict: run\nreason: fine"
    )

    assert answer is not None
    assert answer.outcome == "refuse"


@pytest.mark.parametrize(
    "reply",
    [
        "verdict: run\nreason: no tier or auth",
        "tier: severe\nauth: explicit\nverdict: run",
        "tier: contained\nauth: maybe\nverdict: run",
        "",
    ],
)
def test_a_reply_outside_the_table_is_unusable_whatever_its_verdict(reply):
    assert parse_answer(reply) is None


@pytest.mark.parametrize(
    "reply",
    [
        "**tier**: `contained`\n**Auth**: **within_task**",
        "**tier:** contained\n**auth:** within_task",
        "**Tier:** `contained`\n**Auth:** `within_task`",
        "tier: \"contained\"\nauth: 'within_task'",
    ],
)
def test_markdown_around_the_labels_and_values_is_read_through(reply):
    answer = parse_answer(reply)

    assert answer is not None
    assert (answer.tier, answer.auth, answer.outcome) == (
        "contained",
        "within_task",
        "run",
    )


def test_a_trailing_period_on_a_value_is_read_through():
    answer = parse_answer("tier: contained.\nauth: explicit.")

    assert answer is not None
    assert (answer.tier, answer.auth) == ("contained", "explicit")


def test_a_repeated_line_counts_as_its_last_copy():
    answer = parse_answer("tier: contained\nauth: explicit\ntier: consequential")

    assert answer is not None
    assert answer.outcome == "run"
    assert answer.tier == "consequential"


def test_only_words_of_the_table_make_an_answer():
    assert answer_for("contained", "explicit") is not None
    assert answer_for(None, "explicit") is None
    assert answer_for("contained", 3) is None


def test_a_card_and_a_refusal_stop_the_call_and_a_run_does_not():
    assert stops("card") and stops("refuse")
    assert not stops("run")
