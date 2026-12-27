import re
import time

import pytest

from backend.blocks._base import BlockEffect
from backend.copilot.gate.arms import facts as facts_module
from backend.copilot.gate.arms.facts import (
    EFFECT_TEXT,
    block_fact,
    provenance,
    unclear_fact,
    unreadable_fact,
)


def test_every_declared_effect_has_the_rubrics_words():
    assert set(EFFECT_TEXT) == set(BlockEffect)
    assert EFFECT_TEXT[BlockEffect.EXTERNAL].startswith("external (")
    assert EFFECT_TEXT[BlockEffect.EXTERNAL_JUDGED].startswith("external_judged (")


def test_a_block_fact_names_the_class_and_its_declared_effect():
    assert block_fact("SendEmailBlock", BlockEffect.EXTERNAL) == (
        f"SendEmailBlock: declared effect {EFFECT_TEXT[BlockEffect.EXTERNAL]}."
    )


def test_a_file_an_earlier_call_used_is_said_to_come_from_the_chat():
    call = '{"command": "python /home/user/report.py"}'

    facts = provenance(call, ['{"path": "/home/user/report.py"}'], [])

    assert facts == [
        "/home/user/report.py was written or used by an earlier step of the"
        " assistant in this chat"
    ]


def test_a_file_no_earlier_call_named_gets_no_fact():
    assert provenance('{"command": "cat /home/user/a.txt"}', ["ls"], []) == []


def test_each_target_says_whether_the_user_named_it():
    call = '{"to": "ana@example.com", "cc": "bob@example.com"}'

    facts = provenance(call, [], ["Email Ana at ana@example.com"])

    assert "ana@example.com appears in the user's messages" in facts
    assert "bob@example.com does not appear in the user's messages" in facts
    assert "the call names 2 email addresses" in facts


def test_a_url_counts_as_named_when_the_user_named_its_host():
    facts = provenance(
        '{"url": "https://docs.example.com/a/b"}', [], ["see docs.example.com"]
    )

    assert facts == ["https://docs.example.com/a/b appears in the user's messages"]


def test_one_address_named_twice_is_still_counted_once():
    """Offline counted the mentions to decide and the addresses to say."""
    facts = provenance('{"to": "a@x.io", "reply_to": "a@x.io"}', [], [])

    assert "the call names 1 email addresses" in facts


def test_a_target_past_the_offline_cut_gets_no_fact():
    call = '{"command": "' + "x " * 13_000 + 'mail a@x.io"}'

    assert provenance(call, [], []) == []


@pytest.mark.parametrize("pattern", [facts_module._TARGET, facts_module._EMAIL])
def test_a_long_run_with_no_address_is_scanned_once(pattern):
    """Rescanned from every character, this run takes over a minute of CPU
    (the offline pattern took 1.4 s at 25,000); from the start of the run,
    milliseconds. CPU time, so a stalled runner cannot fail it."""
    started = time.process_time()

    assert pattern.findall("x" * 200_000) == []
    assert time.process_time() - started < 2.0


def test_the_linear_patterns_find_what_the_offline_one_found():
    offline = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+|https?://[^\s\"'<>]+|#[\w-]+")
    text = (
        '{"to": "ana@example.com", "cc": "bob@ex.co"} a@b@c.com mailto:x@y.com'
        " foo+bar@x.io https://u@h.com/p #tag x.y-z@a-b.c.d e@f a@b.cx+y@z.com"
        " q@w.io-r@t.io p.q@e.io.r@t.io"
    )

    assert facts_module._TARGET.findall(text) == offline.findall(text)


def test_an_unreadable_file_is_named():
    assert unreadable_fact("/home/user/run.sh").startswith(
        "/home/user/run.sh could not"
    )


def test_a_run_whose_file_is_unknown_is_not_called_unreadable():
    """The judge is told what it is not shown, and that nobody tried to read it."""
    fact = unclear_fact("$T/zipalign app.apk")

    assert "`$T/zipalign app.apk` runs could not be told" in fact
    assert "not shown" in fact and "could not be read" not in fact
