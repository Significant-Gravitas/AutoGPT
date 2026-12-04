"""What a task waits on, in words, and when that is a new ask.

Level 1 logs ``needs_you`` when a task starts needing the person and again,
with no new status, each time it is asked something new, naming the kind of
ask. Otto's task email reads only the entry of a sign-in, a pause or a result
it cannot confirm (``backend/data/expert_task_email_sql.py``); the rest of
these rules no longer bear on it:

- approvals: a card parked this run (also one parked in the turn that
  answered another, though the count is the same), or cards the open
  question hid until it was answered (the question comes first);
- a question: asked in a run the person wrote in, or now in front of the
  approvals the ask before was about;
- a sign-in, a pause or a result it cannot confirm: when the words change.

Fewer approvals left to answer asks nothing new. An approval ask is saved
with the review ids of every card it shows, so the email knows which cards
it told whatever ask came between.
"""

from backend.copilot.tasks.facts import TaskFacts
from backend.data.expert_task_models import APPROVAL_ASK, QUESTION_ASK

PAUSED = "Paused. Pick it up in chat."
QUESTION = "Your answer"
SIGN_IN = "You to connect an account"


def asked_anew(facts: TaskFacts, reason: str, waiting_on: str | None) -> bool:
    """Whether the ask level 1 made of *facts* (its *reason* and the words it
    waits on) holds something the ask before did not."""
    if reason == APPROVAL_ASK:
        return facts.new_approvals > 0 or facts.waiting_on == QUESTION
    if reason == QUESTION_ASK:
        return facts.rows.question_asked or facts.waiting_on != QUESTION
    return waiting_on != facts.waiting_on


def ask_cards(facts: TaskFacts, reason: str) -> list[str] | None:
    """The review ids an approval ask is saved with: every card it shows."""
    if reason != APPROVAL_ASK or not facts.waiting_review_ids:
        return None
    return facts.waiting_review_ids
