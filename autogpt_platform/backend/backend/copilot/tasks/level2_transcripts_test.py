"""Level 2 on a fixed set of made-up chats (``keeper_transcripts.py``), with
Jev stubbed to give each chat's expected answer."""

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks import level2
from backend.copilot.tasks.facts import TaskFacts, row_facts
from backend.copilot.tasks.keeper_fixtures import make_facts, make_task, steps
from backend.copilot.tasks.keeper_transcripts import TRANSCRIPTS, Transcript
from backend.copilot.tasks.level1 import derive
from backend.copilot.tasks.level2_test import LIMITS, choice, jev_result
from backend.copilot.tasks.levels import as_decided
from backend.copilot.tasks.packet import build_packet


@pytest.fixture
def jev(mocker):
    mocker.patch.object(level2, "_api_key", "test-key")
    mocker.patch.object(level2.config, "task_keeper_jev_enabled", True)
    return mocker.patch.object(level2, "call_jev")


def _facts(transcript: Transcript) -> TaskFacts:
    return make_facts(
        steps=steps(*transcript.steps),
        rows=row_facts(transcript.rows, after_sequence=1).model_dump(),
        **transcript.facts,
    )


@pytest.mark.parametrize("transcript", TRANSCRIPTS, ids=lambda t: t.name)
async def test_each_made_up_chat_gets_its_expected_answer_applied(jev, transcript):
    facts = _facts(transcript)
    decision = derive(facts)
    assert decision is not None
    task = make_task(steps=facts.steps, last_sequence=1)
    packet = build_packet(as_decided(task, decision), transcript.rows, LIMITS)
    jev.return_value = jev_result(
        {key: choice(answer, p) for key, (answer, p) in transcript.jev.items()}
    )

    answers = await level2.check_task(packet)

    assert answers is not None
    _key, state, questions = jev.await_args.args
    assert set(transcript.jev) <= set(questions)
    for evidence in transcript.evidence:
        assert evidence in state["task"]
    outcome = level2.apply(decision, facts, answers, turn_id="turn-1")
    assert outcome.decision.status == transcript.status
    assert [s.state for s in outcome.decision.steps] == transcript.states
    assert outcome.settle is transcript.settle
    assert any(e.kind == "hint" for e in outcome.events) is transcript.hint


def test_the_set_covers_every_turn_answer_and_a_refused_finish():
    answers = {t.jev["turn"][0] for t in TRANSCRIPTS}
    refused = [
        t
        for t in TRANSCRIPTS
        if t.jev["turn"][0] == "finished" and t.status != ExpertTaskStatus.DONE
    ]

    assert answers == set(level2.TURN_EFFECTS)
    assert len(refused) >= 2
