"""The supervisor's reason as every surface words it: a doubt about scope is
the Expert's own question, a doubt about risk says it is not sure this is safe.

The frontend's ``reasonLine`` words the chat's card the same way; its test
reads these cases from ``supervisorLines.json``, written here. Regenerate with
``UPDATE_CARD_FIXTURE=1``.
"""

import json
import os
from pathlib import Path

import pytest

from backend.copilot.gate.supervisor_words import supervisor_line

FIXTURE = (
    Path(__file__).parents[4]
    / "frontend/src/app/(platform)/copilot/components/ApprovalQueue/__tests__"
    / "supervisorLines.json"
)
_CASES = [
    (
        "I found 12 more studios that fit. Want me to include them?",
        "scope",
        "jev+llm",
        "I found 12 more studios that fit. Want me to include them?",
    ),
    # Still a question when the model wrote a statement.
    (
        "this adds three studios you never mentioned",
        "scope",
        "jev+llm",
        "This adds three studios you never mentioned. Want me to go ahead?",
    ),
    (
        "This adds three studios you never mentioned.",
        "scope",
        "jev+llm",
        "This adds three studios you never mentioned. Want me to go ahead?",
    ),
    (
        "This sends the list to your Slack.",
        "risk",
        "jev+llm",
        "Not sure this is safe. This sends the list to your Slack.",
    ),
    (
        "this can't be undone",
        "risk",
        "jev+llm",
        "Not sure this is safe. This can't be undone.",
    ),
    # The LLM alone: its reason is written for engineers and says no kind of
    # doubt, so the card asks in one plain sentence of its own.
    (
        "Call researches specific companies the user never mentioned",
        None,
        "llm",
        "I want to check this with you before I go ahead.",
    ),
    (
        "Could not verify this action automatically.",
        None,
        "llm",
        "I want to check this with you before I go ahead.",
    ),
    # Asked by no model (a call too long to judge) or written before: as it
    # always read.
    ("it deletes data", None, None, "Not sure this is safe: it deletes data"),
    (
        "it deletes data",
        "something else",
        None,
        "Not sure this is safe: it deletes data",
    ),
]


@pytest.mark.parametrize("reason, doubt, decided_by, line", _CASES)
def test_a_reason_reads_as_its_doubt(reason, doubt, decided_by, line):
    assert supervisor_line(reason, doubt, decided_by) == line


def test_the_frontend_words_each_reason_as_the_backend_does():
    cases = [
        {
            "reason": reason,
            "doubt": doubt,
            "decided_by": decided_by,
            "line": supervisor_line(reason, doubt, decided_by),
        }
        for reason, doubt, decided_by, _ in _CASES
    ]
    if os.environ.get("UPDATE_CARD_FIXTURE"):
        FIXTURE.write_text(json.dumps(cases, indent=2, ensure_ascii=False) + "\n")
    assert (
        json.loads(FIXTURE.read_text()) == cases
    ), "supervisorLines.json is stale; rerun with UPDATE_CARD_FIXTURE=1"
