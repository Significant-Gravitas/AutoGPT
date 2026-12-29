"""What a linked chat channel shows of a card."""

from types import SimpleNamespace
from typing import Any

import pytest

from backend.copilot.bot.adapters.discord import config as discord_config
from backend.copilot.gate.channel import card_for
from backend.copilot.gate.check_words import CUT_SHORT, CardWords, card_words
from backend.copilot.gate.classifier import Judgement
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.plain_words import LINE_CHARS, PlainWords, Summary
from backend.copilot.gate.review import review_payload
from backend.copilot.gate.tuned_answer import TunedAnswer


def _card(
    words: CardWords, args: dict[str, Any], summary: Summary | None = None
) -> Any:
    judgement = Judgement(
        allowed=False, reason="for the assistant", tuned=TunedAnswer(card=words)
    )
    return SimpleNamespace(
        payload=review_payload(
            "bash_exec",
            args,
            reason_kind="subject",
            judgement=judgement,
            summary=summary,
        )
    )


def test_a_card_the_check_opens_says_in_a_channel_what_it_says_in_the_app():
    files = RunFiles(texts={"/home/user/ship.sh": "aws s3 cp ."})
    words = card_words(
        "within_task", answered=True, note="Uploads the build.", files=files
    )

    shown = card_for(_card(words, {}))

    assert shown.text.splitlines()[1:] == [
        "This fits what you asked, but it would be hard to undo and you didn't name it, "
        "so Otto is asking first.",
        "The check's note: “Uploads the build.”",
        "It runs code from /home/user/ship.sh, which the check read.",
    ]
    assert [option.choice for option in shown.options] == [
        "approve",
        "approve_chat",
        "judge",
        "reject",
    ]


def test_a_name_of_more_than_one_line_stays_within_the_headline():
    named = {"ask": "Run your workflow", "object": "Invoices\nof  May"}
    row: Any = SimpleNamespace(payload={"headline": named})

    assert card_for(row).text == "⏸️ **Run your workflow “Invoices of May”**"


_LONGEST = PlainWords(**{line: "x" * most for line, most in LINE_CHARS.items()})


@pytest.mark.parametrize(
    "answered, summary, others_n",
    [
        # The note, the files and that it is cut.
        (True, None, 3),
        # Those, and that nothing says what it does.
        (True, Summary(missing="too_long"), 4),
        # The files that nobody has checked, that it is cut, what it does and the note.
        (False, Summary(words=_LONGEST), 4),
        # That it is cut, what it does, the note and the files.
        (True, Summary(words=_LONGEST), 4),
    ],
)
def test_the_longest_card_still_fits_one_message(answered, summary, others_n):
    """One that does not is never posted, and nobody in the channel hears of the call."""
    names = [f"/home/user/{'long/' * 40}{n}.sh" for n in range(30)]
    files = RunFiles(
        texts={
            **dict.fromkeys(names, "ls"),
            **dict.fromkeys((f"no{n}" for n in names)),
        },
        unclear=names,
    )
    asks = "within_task" if answered else "too_long"
    words = card_words(asks, answered=answered, note="word " * 500, files=files)

    shown = card_for(_card(words, {"command": "x" * 100_000}, summary))

    assert CUT_SHORT in shown.text
    _, reason, *others = shown.text.splitlines()
    assert len(others) == others_n
    # However many could not be read, the reason still says what else is not known.
    assert "The check couldn't read …/long/" in reason
    assert " more. It isn't clear what this runs: …/long/" in reason
    assert len(shown.text) <= discord_config.MAX_MESSAGE_LENGTH


@pytest.mark.parametrize("files_n, last", [(1, "0.sh"), (2, "1.sh"), (30, " more")])
def test_a_long_name_costs_none_of_the_words_about_it(files_n, last):
    names = [f"/home/user/{'projects/' * 30}{n}.sh" for n in range(files_n)]
    unread = {f"/gone{name}": None for name in names}
    files = RunFiles(texts={**dict.fromkeys(names, "ls"), **unread}, unclear=names)

    words = card_words("unanswered", answered=False, files=files)

    [line] = words.unchecked
    # Of each its end is told, which says what file it is.
    assert line.startswith("It runs code from …/projects/")
    assert "/projects/0.sh, " in line
    assert line.endswith(
        f"{last}, which nobody has checked. Look at it before you approve."
    )
    assert words.reason.count(f"{last}.") == 2
    # All of the line's room is used.
    assert 250 < len(line) <= 300
