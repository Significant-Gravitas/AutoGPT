"""What a linked chat channel shows of a card."""

from types import SimpleNamespace
from typing import Any

from backend.copilot.gate.channel import card_for
from backend.copilot.gate.check_words import card_words
from backend.copilot.gate.classifier import Judgement
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.review import review_payload
from backend.copilot.gate.tuned_answer import TunedAnswer


def test_a_card_the_check_opens_says_in_a_channel_what_it_says_in_the_app():
    files = RunFiles(texts={"/home/user/ship.sh": "aws s3 cp ."})
    words = card_words("within_task", note="Uploads the build.", files=files)
    judgement = Judgement(
        allowed=False, reason="for the assistant", tuned=TunedAnswer(card=words)
    )
    card: Any = SimpleNamespace(
        payload=review_payload(
            "bash_exec", {}, reason_kind="check", judgement=judgement
        )
    )

    shown = card_for(card)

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
