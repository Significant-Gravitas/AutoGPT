"""The one next step level 3 writes for a task that finished with none.

A one-time step: its yes only sends the button's words to the task's chat
(``api/features/tasks/next_step.py``), so the step's prompt is the button's
words and what a click sends is exactly what the card showed. It never
repeats: the words call has no cron to give, and a step whose words name a
repeat is left out, since its yes could not set one up. Each line must pass
``card_line`` (one plain line, no link or markup, within the copy rules) and
the checks ``offer_next_step`` makes (``offered_step.next_step_from``: the
question under 15 words, no short form such as PM); otherwise there is no
step, and the model is not asked again.
"""

import re

from backend.copilot.tasks.offered_step import NEXT_STEP_LIMITS, next_step_from
from backend.copilot.tasks.words import card_line
from backend.data.expert_task_models import ExpertTaskEventDraft, ExpertTaskNextStep

NEXT_STEP_ASK = (
    "- next_step: the one next step to offer the customer now that the task "
    "is done, a single follow-up inside what the task was about, in three "
    "fields. next_ask: a plain question in the Expert's voice, in everyday "
    "words, under 15 words, with no short forms such as PM. next_button: what a yes "
    f"does, in a few words, under {NEXT_STEP_LIMITS['button']} characters; "
    "a yes sends these words to the Expert as the customer's message. "
    "next_title: a name for that next task, 2 to 6 words. Never a repeat or "
    "a schedule."
)
# Words that promise a repeat, which a yes to this step cannot set up.
_REPEATS = re.compile(
    r"\b(every|daily|weekly|monthly|yearly|hourly|each\s+(day|week|month|"
    r"morning|evening|night|year|hour)|repeat\w*|recurring|schedule\w*)\b",
    re.IGNORECASE,
)


def next_step_words(ask: str, button: str, title: str) -> ExpertTaskNextStep | None:
    """The step from the model's words, or None when any is unusable."""
    lines = {
        "ask": card_line(ask, NEXT_STEP_LIMITS["ask"]),
        "button": card_line(button, NEXT_STEP_LIMITS["button"]),
        "title": card_line(title.strip().rstrip("."), NEXT_STEP_LIMITS["title"]),
    }
    if not all(lines.values()):
        return None
    if any(_REPEATS.search(line or "") for line in lines.values()):
        return None
    step, _ = next_step_from({**lines, "prompt": lines["button"]})
    return step


def next_step_event(turn_id: str | None) -> ExpertTaskEventDraft:
    """The step's ``next_step_offered`` event, credited to level 3."""
    return ExpertTaskEventDraft(
        kind="next_step_offered",
        level=3,
        turn_id=turn_id,
        data={"repeats": False, "by": "keeper"},
    )
