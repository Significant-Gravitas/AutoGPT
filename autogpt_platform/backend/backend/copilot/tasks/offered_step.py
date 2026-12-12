"""The one next step a finished task offers, checked the same way whoever
wrote it: the Expert through ``offer_next_step``, or the keeper's small
model (``level3.py``) when the Expert offered none.

A repeat's button is the server's words for its cron (``cadence.py``),
whatever was written for it, so a click never sets up a repeat the button
did not name.
"""

from typing import Any

from backend.copilot.tasks.cadence import repeat_button
from backend.copilot.tasks.words import card_line
from backend.data.expert_task_models import ExpertTaskNextStep
from backend.util.cron import validate_cron

# Field -> the most characters it may hold.
NEXT_STEP_LIMITS = {"ask": 200, "button": 40, "title": 80, "prompt": 4_000}


def next_step_from(args: dict[str, Any]) -> tuple[ExpertTaskNextStep | None, str]:
    """The step from *args* (``ask``, ``button``, ``title``, ``prompt`` and
    an optional ``cron``), or None and what is wrong with them."""
    fields = {key: str(args.get(key) or "").strip() for key in NEXT_STEP_LIMITS}
    missing = [key for key, value in fields.items() if not value]
    if missing:
        return None, f"Give {', '.join(missing)}."
    too_long = [
        key for key, limit in NEXT_STEP_LIMITS.items() if len(fields[key]) > limit
    ]
    if too_long:
        return None, f"Shorten {', '.join(too_long)}."
    cron = str(args.get("cron") or "").strip() or None
    if cron is not None:
        try:
            validate_cron(cron, "UTC")
        except ValueError:
            return None, f"`cron` must be a 5-field cron expression, not {cron!r}."
    # What the card shows; a repeat's button is the server's own words.
    shown = ("ask", "title") if cron else ("ask", "button", "title")
    off = [
        key for key in shown if card_line(fields[key], NEXT_STEP_LIMITS[key]) is None
    ]
    if off:
        return None, (
            f"Write {', '.join(off)} again as one plain line the customer reads: "
            "no link, no markup, and never the words agent, job, subtask or "
            "sandbox."
        )
    return (
        ExpertTaskNextStep(
            ask=fields["ask"],
            button=repeat_button(cron) if cron else fields["button"],
            title=fields["title"],
            prompt=fields["prompt"],
            cron=cron,
        ),
        "",
    )
