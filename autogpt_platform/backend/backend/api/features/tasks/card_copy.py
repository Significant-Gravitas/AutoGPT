"""The words on Home cards. The Expert asks, in first person; nothing here says
"agent" or "graph" (root AGENTS.md, "User-facing copy")."""

import re

from pydantic import BaseModel

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.tasks.approvals import result_line
from backend.copilot.tasks.level1 import PAUSED, QUESTION
from backend.copilot.tasks.words import fallback_result
from backend.copilot.turn_pause import PauseReason, TurnPause
from backend.data.expert_task_models import ExpertTask
from backend.data.expert_task_reads import AskingText

from .models import ApprovalPart, HomeCardKind, TaskView

SETUP_ASK = "Can you connect the account I need?"
WHY_NOW: dict[HomeCardKind, str] = {
    "approvals": "Nothing runs until you say so.",
    "question": "I can't go on until you answer.",
    "setup": "I'm waiting on it to go on.",
    "stuck": "Nothing more runs until it's sorted.",
}
PAUSE_WHY = "Nothing more runs until you pick it up."
ASKING_TEXT_MAX_CHARS = 2_000
"""The most of what the Expert wrote when it asked that a question card
shows. Past it, the card could not show all a pick decides on, so the
question is answered in the chat."""
_PAUSED_FOR: dict[PauseReason, str] = {
    "daily": "I paused to stay within today's budget.",
    "weekly": "I paused to stay within this week's budget.",
    "trial": "I paused because the trial allowance is used up.",
    "task": "I paused because this task reached its size limit.",
    "steps": "I paused to check in after a long run.",
}
# A paused task waits on its pause marker's words (or level 1's own line).
_PAUSE_ASKS: dict[str, str] = {
    PAUSED: "I paused. Want me to carry on?",
    **{
        TurnPause(reason=reason, started=False).summary: (
            "I haven't started yet. Want me to try again?"
        )
        for reason in _PAUSED_FOR
    },
    **{
        TurnPause(reason=reason).summary: f"{line} Want me to carry on?"
        for reason, line in _PAUSED_FOR.items()
    },
}
# Words before a thing ("an update") and after it ("email to the client").
_ARTICLES = frozenset({"a", "an", "the", "this", "these", "your", "my", "our"})
_LINKS = frozenset({"in", "on", "into", "to", "from", "for", "with", "of", "about"})
# A title starting with one of these is not something to do ("A digest of...").
_NOT_VERBS = frozenset(
    {"a", "an", "the", "your", "my", "our", "this", "these", "daily", "weekly"}
)


class CardHeadline(BaseModel):
    ask: str
    text: str


def stuck_ask(task: ExpertTask) -> str:
    step = next(
        (step.name for step in task.steps if step.state in ("failed", "doing")), None
    )
    if step:
        return f"I got stuck at “{step}”. Can you take a look?"
    return "I got stuck and stopped. Can you take a look?"


def waiting_ask(waiting_on: str | None) -> str:
    """What a task waiting on the customer asks when no card says it better."""
    if not waiting_on or waiting_on == QUESTION:
        return "I need your answer in the chat."
    if waiting_on.startswith("Your OK"):
        return "I need your OK in the chat."
    if waiting_on.startswith("Can't confirm"):
        return f"I {waiting_on[0].lower()}{waiting_on[1:]}"
    return waiting_on


def pause_ask(waiting_on: str | None) -> str | None:
    """What a task paused for budget or a long run asks; None when it is not
    paused."""
    return _PAUSE_ASKS.get(waiting_on or "")


def review_headline(review: PendingHumanReviewModel) -> CardHeadline:
    payload = review.payload if isinstance(review.payload, dict) else {}
    raw = payload.get("headline")
    headline = raw if isinstance(raw, dict) else {}
    ask = str(headline.get("ask") or "Run this step")
    thing = str(headline.get("object") or "")
    return CardHeadline(ask=ask, text=f"{ask} “{thing}”" if thing else ask)


def approvals_ask(ask: str, parts: list[ApprovalPart]) -> str:
    """One approval asks its own headline; several name what they are ("OK
    to create these 10 library folders?"), or count them when the ask names
    no thing after its verb."""
    if len(parts) == 1:
        return f"OK to {lower_first(parts[0].headline or ask)}?"
    return f"OK to {_these(lower_first(ask), len(parts))}?"


def _these(ask: str, count: int) -> str:
    """ "create library folder" as "create these 10 library folders": the
    thing after the verb, without its article, its last word made plural."""
    verb, _, rest = ask.partition(" ")
    words = rest.split()
    while words and words[0].lower() in _ARTICLES:
        words = words[1:]
    end = next((i for i, w in enumerate(words) if w.lower() in _LINKS), len(words))
    if end == 0 or not words[end - 1].isalpha():
        return f"{ask}, all {count}"
    words[end - 1] = _plural(words[end - 1])
    return " ".join([verb, f"these {count}", *words])


def _plural(word: str) -> str:
    if re.search(r"[^aeiou]y$", word):
        return f"{word[:-1]}ies"
    if re.search(r"(s|x|ch|sh)$", word):
        return f"{word}es"
    return f"{word}s"


def result_ask(view: TaskView) -> str:
    """The result line a model wrote; the plain one ("Finished", and the
    files) is no ask, so the Expert says what they finished."""
    summary = view.result.summary if view.result is not None else ""
    if summary and summary != fallback_result(view.result):
        return summary
    return f"I finished “{view.title}”."


def result_why(view: TaskView) -> str:
    line = result_line(view.result)
    if line:
        return line
    files = len(view.result.files) if view.result is not None else 0
    if files:
        return f"{files} file{'s' * (files != 1)} saved"
    return ""


def holds_why(kind: HomeCardKind, holds: int) -> str:
    what = "approval" if kind == "question" else "task"
    return f"Holding up {holds} {what}{'s' * (holds != 1)}"


def idea_ask(title: str) -> str:
    """A suggested task asked by the Expert who would do it: "Want me to find
    20 agencies?" when the title starts with something to do, else the title
    quoted."""
    text = title.strip().rstrip(".")
    first = text.split(" ", 1)[0]
    if first.isalpha() and first[1:].islower() and first.lower() not in _NOT_VERBS:
        return f"Want me to {lower_first(text)}?"
    return f"Want me to start “{text}”?"


def lower_first(text: str) -> str:
    """*text* with its first letter lowercased, unless its first word is a name
    or an acronym ("LinkedIn", "AI")."""
    first = text.split(" ", 1)[0]
    if len(first) > 1 and not first[1:].islower():
        return text
    return text[:1].lower() + text[1:]


def without_held_bytes(review: PendingHumanReviewModel) -> PendingHumanReviewModel:
    """The card without a held read's ``content`` (up to 70k characters the
    card never shows), as Home's approvals already send it."""
    if not isinstance(review.payload, dict) or "content" not in review.payload:
        return review
    payload = {k: v for k, v in review.payload.items() if k != "content"}
    return review.model_copy(update={"payload": payload})


def picks_on_home(written: AskingText | None) -> bool:
    """Whether a pick on Home may answer a question whose asking turn wrote
    *written* (None: nothing): the card shows all of it, so all of it was
    read and it is short enough to show."""
    if written is None:
        return True
    return written.whole and len(written.text) <= ASKING_TEXT_MAX_CHARS
