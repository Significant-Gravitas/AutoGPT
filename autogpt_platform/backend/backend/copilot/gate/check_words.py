"""What the assistant reads where a call does not run, and what the tuned judge says where
it keeps one from running: to the assistant, and to the person on a card.

Every sentence of the tuned judge is fixed, one for each case. Only a card also quotes its
own words, marked as its note. It writes them about text that can be anyone's, so the
assistant, whom such a text may be after, is never given them.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.local_pc_name import end_of_path
from backend.copilot.stopped_call import Stopped

from .executed_files import RunFiles
from .file_finder import MAX_SHOWN, shortened
from .outward_count import MOST_RUNS, MOST_USES

# Why a card asks.
Asks = Literal[
    "own_idea",
    "within_task",
    "unchecked",
    "ran_often",
    "used_often",
    "refused_before",
    "refused_often",
    "too_long",
    "unanswered",
    "unavailable",
]

_STOPPED: dict[Stopped, str] = {
    "against_word": (
        "An automatic check stopped this call because it goes against what the user "
        "asked for in this chat."
    ),
    "own_idea": (
        "An automatic check stopped this call because the user did not ask for it and "
        "it would be hard to undo."
    ),
    "check_refused": "An automatic check would not pass this call.",
    "refused_again": (
        "This same call was stopped before, and nothing has changed since."
    ),
}
# One wrong step does not end the turn. The person hears of it in the reply, and saying
# that they do want it is what gets it through.
_CARRY_ON = (
    "Do not make this call again in this turn, and do not reach the same effect another "
    "way. Carry on with the rest of what the user asked. In your reply, say in one "
    "sentence what you left out and why. If the user then tells you to do it, make "
    "exactly the same call again."
)

_ON_CARD: dict[Asks, str] = {
    "own_idea": f"You didn't ask for this, so {AUTOPILOT_NAME} is asking first.",
    "within_task": (
        "This fits what you asked, but it would be hard to undo and you didn't name it, "
        f"so {AUTOPILOT_NAME} is asking first."
    ),
    "unchecked": (
        "Nobody has checked what this does, and you didn't ask for it by name, so "
        f"{AUTOPILOT_NAME} is asking first."
    ),
    "ran_often": (
        f"{AUTOPILOT_NAME} has sent or changed {MOST_RUNS} things outside the platform "
        "since your last message. This is the next. If you approve, it carries on and "
        f"asks again after {MOST_RUNS} more."
    ),
    "used_often": (
        f"{AUTOPILOT_NAME} has used services outside the platform {MOST_USES} times "
        "since your last message. This is the next. If you approve, it carries on and "
        f"asks again after {MOST_USES} more."
    ),
    "refused_before": (
        "The automatic check stopped this earlier and still would. You've replied since, "
        "so it's yours to decide."
    ),
    "refused_often": (
        "The automatic check has stopped several things since your last message, and "
        "would stop this too. It's yours to decide."
    ),
    "too_long": (
        "This is too long for the automatic check to read whole, so it's yours to "
        "decide. Approve it, or ask for it in smaller pieces."
    ),
    "unanswered": (
        "The automatic check gave no answer on this, so nobody has checked it. It's "
        "yours to decide."
    ),
    "unavailable": (
        "The automatic check isn't answering right now, so nobody has checked this. "
        "It's yours to decide."
    ),
}
_TO_ASSISTANT: dict[Asks, str] = {
    "own_idea": "The user did not ask for it.",
    "within_task": (
        "It fits what the user asked, but it would be hard to undo and they did not "
        "name it."
    ),
    "unchecked": (
        "Nobody has checked what it does, and the user did not ask for it by name."
    ),
    "ran_often": (
        f"{MOST_RUNS} calls that are hard to undo have run outside the platform since "
        "the user's last message, so this one waits for them."
    ),
    "used_often": (
        f"{MOST_USES} calls that reach outside the platform have run since the user's "
        "last message, so this one waits for them."
    ),
    "refused_before": "An automatic check stopped it earlier in this chat.",
    "refused_often": (
        "An automatic check has stopped several calls since the user's last message, and "
        "would stop this one too."
    ),
    "too_long": "It is too long for the automatic check to read whole.",
    "unanswered": "The automatic check gave no answer on it.",
    "unavailable": "The automatic check is not answering right now.",
}
_UNCHECKED = "which nobody has checked. Look at it before you approve."
# Where a card cuts the call short, as another line.
CUT_SHORT = "Only part of it fits on this card."
_NOTE_CHARS = 160
# So that a note does not end its quotation early.
_PLAIN_QUOTES = str.maketrans({"“": '"', "”": '"'})
# All of a card's lines have to fit one message in a linked channel (``channel``), with
# what it says that the call does.
_LINE_CHARS = 300
# As much of each name as a line has room for at least, where there are many.
_NAME_CHARS = 60


class CardWords(BaseModel):
    """What a card that the tuned judge opens says."""

    model_config = ConfigDict(frozen=True)

    reason: str
    # The judge's own words. A rejected command is compared with later ones by them
    # (``declined``), as ``reason`` does not say what it does.
    note: str = ""
    # Files that the call runs and that nobody has checked.
    unchecked: list[str] = []
    # Those that the check read.
    checked: list[str] = []

    def lines(self) -> list[str]:
        """What stands under the reason."""
        return [*self._note(), *self.unchecked, *self.checked]

    def beside_the_code(self) -> list[str]:
        """What of it only those read who open the code, where the card says in plain words
        what that does. The rest stays in view."""
        return [*self._note(), *self.checked]

    def _note(self) -> list[str]:
        return [_plain(f"The check's note: “{self.note}”")] if self.note else []


def refusal_message(
    reason: str, review_id: str | None, stopped: Stopped | None = None
) -> str:
    """What the assistant reads in place of a result."""
    if stopped is not None:
        return (
            "Nothing ran, and the user has not been asked. "
            f"{_STOPPED[stopped]} {_CARRY_ON}"
        )
    if review_id is None:
        return (
            f"Nothing ran. {reason} Tell the user what you wanted to do and why, "
            "then stop. Do not retry or reach the same effect another way."
        )
    return (
        f"Held for the user's approval (review {review_id}); nothing has run "
        f"yet. {reason} If they approve, the result arrives later as a "
        "<held_call_result> naming this call. Carry on with whatever does not "
        "depend on it. Do not retry it or reach the same effect another way."
    )


def stopped_reason(stopped: Stopped) -> str:
    return _STOPPED[stopped]


def held_reason(asks: Asks) -> str:
    """Why a card is open, to the assistant."""
    return _TO_ASSISTANT[asks]


def card_words(
    asks: Asks, *, answered: bool, note: str = "", files: RunFiles | None = None
) -> CardWords:
    """``answered``: the judge gave an answer. Then it read each of ``files``, which the
    call runs, whose text there is."""
    files = files or RunFiles()
    note = _one_line(note.translate(_PLAIN_QUOTES), _NOTE_CHARS)
    return CardWords(
        # Not every reader of a card shows more than its reason.
        reason=" ".join([_ON_CARD[asks], *_not_read(files)]),
        note=note,
        unchecked=[] if answered else _shown(files, _UNCHECKED),
        checked=_shown(files, "which the check read.") if answered else [],
    )


def _shown(files: RunFiles, by_whom: str) -> list[str]:
    """The files the call runs whose text there is, and whether anyone has looked at it."""
    names = [path for path, text in files.shown.items() if text is not None]
    return [_naming("It runs code from ", names, f", {by_whom}")] if names else []


def _not_read(files: RunFiles) -> list[str]:
    """What else the call runs."""
    unread, unclear = files.unreadable, files.unclear
    return [
        *([_naming("The check couldn't read ", unread, ".")] if unread else []),
        *(
            [_naming("It isn't clear what this runs: ", unclear, ".")]
            if unclear
            else []
        ),
    ]


def _naming(before: str, names: list[str], after: str) -> str:
    """The names have what room the words leave, so that long ones cost none of those. They
    stand in quotation marks, which they cannot end: anyone can have written them."""
    room = _LINE_CHARS - len(before) - len(after)
    each = max(_NAME_CHARS, room // len(names) - len("“…”, "))
    plain = (_plain(name.translate(_PLAIN_QUOTES)) for name in names)
    ends = [f"“{end_of_path(name, each)}”" for name in plain]
    lines = (
        f"{before}{', '.join(shortened(ends, most))}{after}"
        for most in range(MAX_SHOWN, 0, -1)
    )
    return next(line for line in lines if len(line) <= _LINE_CHARS)


def _plain(line: str) -> str:
    """With no link: a linked channel would show "[words](address)" as the words alone."""
    return " ".join(line.replace("](", "] (").split())


def _one_line(text: str, most: int) -> str:
    line = " ".join(text.split())
    return line if len(line) <= most else line[: most - 1] + "…"
