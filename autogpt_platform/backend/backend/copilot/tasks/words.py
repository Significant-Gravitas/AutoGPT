"""The words on a task when no model writes them.

A task needs a title the moment it starts. Until the small-model level writes
one (and whenever it is off, slow or off-format), the title is the first
to-do item, else what the customer asked, trimmed.
"""

from collections.abc import Sequence

from backend.data.expert_task_models import ExpertTaskStep

TITLE_MAX_CHARS = 60
UNTITLED = "New task"


def fallback_title(steps: Sequence[ExpertTaskStep], ask: str) -> str:
    """The first step's name, else the ask, trimmed to a title."""
    for source in [*(step.name for step in steps), ask]:
        title = trim_words(source, TITLE_MAX_CHARS)
        if title:
            return title
    return UNTITLED


def trim_words(text: str, limit: int) -> str:
    """*text*'s first line, at most *limit* characters, cut at a word."""
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    line = " ".join(line.split())
    if len(line) <= limit:
        return line
    cut = line[: limit - 1].rstrip()
    space = cut.rfind(" ")
    if space > limit // 2:
        cut = cut[:space].rstrip()
    return f"{cut.rstrip(',.;:')}…"
