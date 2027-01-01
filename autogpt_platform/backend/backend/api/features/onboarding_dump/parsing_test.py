"""Tests for reading the one JSON object a model was asked for."""

import pytest

from backend.api.features.onboarding_dump.parsing import parse_response_json


@pytest.mark.parametrize(
    "content",
    [
        '{"a": 1}',
        '```json\n{"a": 1}\n```',
        'Here you go:\n{"a": 1}\nHope that helps.',
        'Here you go:\n{"a": 1}\n(The {brackets} are yours.)',
    ],
    ids=["alone", "fenced", "in-prose", "prose-with-braces"],
)
def test_the_object_is_read_out_of_what_surrounds_it(content: str):
    assert parse_response_json(content) == {"a": 1}


def test_a_corrected_answer_is_the_one_that_counts():
    content = (
        '{"providers": [{"provider": "stripe"}]}\n\n'
        "Wait, they said Razorpay, which isn't on the list. Corrected:\n\n"
        '{"providers": []}'
    )

    assert parse_response_json(content) == {"providers": []}


@pytest.mark.parametrize(
    "content",
    [
        "",
        "I can't help with that.",
        '["a"]',
        # Cut off at the token cap: what is whole inside it is not the answer.
        '{"providers": [{"provider": "slack"}, {"provider": "git',
    ],
    ids=["empty", "no-object", "a-list", "cut-off"],
)
def test_a_reply_without_a_whole_object_is_unreadable(content: str):
    assert parse_response_json(content) is None
