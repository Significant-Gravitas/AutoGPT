"""What the tuned judge's verdict comes to where it decides a call (``deciding``)."""

from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.copilot.stopped_call import Stopped

from .arms.verdict import ArmVerdict
from .check_words import CardWords


class TunedAnswer(BaseModel):
    model_config = ConfigDict(frozen=True)

    # None where it was not asked: the call was sent back a moment before.
    verdict: ArmVerdict | None = None
    # The call goes back to the assistant with no card, and why.
    stopped: Stopped | None = None
    # What the card says, where one asks.
    card: CardWords | None = None
    # How long it was given.
    deadline_s: float | None = None
    # How often this same call was sent back before, and whether the person has typed since.
    refused_before: int = 0
    after_reply: bool = False
    # How many files changed on the person's own computer, for the event. None in it where
    # they were not looked for.
    changed: dict[str, int | str] = {}
    # What those files are now, for a card to carry (``shown_before``).
    state: dict[str, Any] = {}
