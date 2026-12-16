"""Short forms a customer may not know, kept off a task card's words.

A step named "Draft the PM brief" was seen on a card: "PM" may be a product
manager or a project manager, and the customer reads the card, not the
Expert's notes. Only a fixed list of workplace short forms is caught, plurals
and "PM's" included. Everything else passes: app and company names are often
written in capitals (AWS, IBM), and customers read some initialisms as words
(CRM, SEO, FAQ, PDF, CEO), so a broader rule would make the Expert rewrite a
good line. AM and PM right after a clock time ("5:00 PM", "8 AM") are the
clock, which the cards' own repeat buttons use.

Kept out of ``words.card_line``, which also words approval cards and
onboarding's idea asks. A step name is never rewritten (ticks carry by name,
and "PM" has no single expansion): ``step_names_note`` tells the Expert, on
the to-do tool's answer in the same turn (``todo_note.py``) and in the next
turn's task block (``context.py``), and it writes the name out.
"""

import re
from collections.abc import Sequence

_LISTED = frozenset(
    "PM QA KPI OKR ICP CTA ROI MVP PRD GTM TAM SOP ETA EOD WIP TBD FYI POC SLA "
    "CAC LTV ARR MRR NPS".split()
)
# A word of two to five capitals, with a plural "s" if it has one.
_CAPITALS = re.compile(r"\b([A-Z]{2,5})s?\b")
# A clock time ends right before: "5:00 PM", "8 AM"; never a digit inside
# a word ("Q3 PM").
_CLOCK_BEFORE = re.compile(r"(?<!\w)\d{1,2}(?::\d{2})?\s*$")
_CLOCK_MARKS = frozenset({"AM", "PM"})
# At most this many steps named with a short form are listed in a note.
_STEPS_NAMED = 3


def short_forms(text: str) -> list[str]:
    """The listed short forms in *text*, as written ("KPIs"), in order."""
    return [
        found.group(0)
        for found in _CAPITALS.finditer(text)
        if found.group(1) in _LISTED and not _is_clock(text, found)
    ]


def _is_clock(text: str, found: re.Match[str]) -> bool:
    """Whether *found* is AM or PM right after a time."""
    if found.group(0) not in _CLOCK_MARKS:
        return False
    # The lookbehind sees the text before the window, "Q" in "Q12 PM" too.
    window = max(0, found.start() - 8)
    return _CLOCK_BEFORE.search(text, window, found.start()) is not None


def step_names_note(steps: Sequence[tuple[int, str]], then: str) -> str:
    """A note naming each of *steps* (its place in the list, its name) that
    uses a short form, up to three, ending with what to do *then*; "" with
    none. The Expert reads it, never the customer."""
    named = [
        f'step {place} ("{name}") uses {", ".join(forms)}'
        for place, name in steps
        if (forms := short_forms(name))
    ][:_STEPS_NAMED]
    if not named:
        return ""
    return f"Plain words: {'; '.join(named)}. The customer reads step names: {then}"
