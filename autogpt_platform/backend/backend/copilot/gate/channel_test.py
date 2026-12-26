"""What a linked chat channel shows of a card."""

from types import SimpleNamespace
from typing import Any

from backend.copilot.bot.adapters.discord import config as discord_config
from backend.copilot.gate.channel import card_for
from backend.copilot.gate.check_words import CUT_SHORT, CardWords, card_words
from backend.copilot.gate.classifier import Judgement
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.review import review_payload
from backend.copilot.gate.tuned_answer import TunedAnswer


def _card(words: CardWords, args: dict[str, Any]) -> Any:
    judgement = Judgement(
        allowed=False, reason="for the assistant", tuned=TunedAnswer(card=words)
    )
    return SimpleNamespace(
        payload=review_payload(
            "bash_exec", args, reason_kind="subject", judgement=judgement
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


def test_the_longest_card_still_fits_one_message():
    """One that does not is never posted, and nobody in the channel hears of the call."""
    names = [f"/home/user/{'long' * 50}/{n}.sh" for n in range(30)]
    files = RunFiles(
        texts={
            **dict.fromkeys(names, "ls"),
            **dict.fromkeys((f"no{n}" for n in names)),
        },
        unclear=names,
    )
    words = card_words("within_task", answered=True, note="word " * 500, files=files)

    shown = card_for(_card(words, {"command": "x" * 100_000}))

    assert CUT_SHORT in shown.text
    # The headline, the reason, the note, the files and that.
    assert len(shown.text.splitlines()) == 5
    assert len(shown.text) <= discord_config.MAX_MESSAGE_LENGTH
