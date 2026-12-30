"""The words on Home cards. The Expert asks, in first person; nothing here says
"agent" or "graph" (root AGENTS.md, "User-facing copy")."""

from pydantic import BaseModel

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.gate.headline import alone_ask, group_ask
from backend.copilot.tasks.approvals import result_line
from backend.copilot.tasks.level1 import PAUSED, QUESTION
from backend.copilot.tasks.sign_ins import all_done, sign_in_app
from backend.copilot.tasks.words import card_line, fallback_result, lower_first
from backend.copilot.turn_pause import PauseReason, TurnPause
from backend.data.expert_task_models import ExpertTask, ExpertTaskStep
from backend.data.expert_task_reads import AskingText, TaskChat

from .answered import TaskAnswered
from .models import ApprovalPart, HomeCardKind, TaskView

SETUP_ASK = "Can you connect the account I need?"
SETUP_ASK_MAX_CHARS = 120
# What the Expert needs a named app for when its step says nothing to do.
_GO_ON = "go on"
WHY_NOW: dict[HomeCardKind, str] = {
    "approvals": "Nothing runs until you say so.",
    "question": "I can't go on until you answer.",
    "setup": "I'm waiting on it.",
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
# A title starting with one of these is something to do ("Build a list of..."):
# the usual ones, and the first word of every role set's and generic
# starter's title (card_copy_test checks they all are).
_VERBS = frozenset(
    {
        *"build draft set write research turn find watch gather track send".split(),
        *"create summarize plan review check monitor compile prepare".split(),
        *"answer clean get keep prep pull schedule screen".split(),
        *"have put".split(),
    }
)
# A step starting with one of these is something the Expert does, so a
# sign-in's ask can say what the app is for ("so I can read new posts").
_STEP_VERBS = _VERBS | frozenset(
    "read collect search scan post update compare analyze fetch save share add "
    "sort".split()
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


def question_headline(chat: TaskChat) -> str | None:
    """What a question card leads with: the first question the chat asked,
    as asked, when its questions are known and agree with the open ask;
    else the open ask as stored. None when the chat asks nothing known."""
    first = chat.questions[0] if chat.questions else None
    if chat.question is None:
        return first
    if first is not None and "; ".join(chat.questions) == chat.question:
        return first
    return chat.question


def setup_ask(task: ExpertTask) -> str | None:
    """What a task waiting on a sign-in asks: the app by name and what the
    Expert needs it for, the step it is on when that names something to do
    ("Connect Reddit so I can read new posts?"), else "go on"; the plain
    ask when no app is named. None beside a full set of ticked steps: the
    work finished without it."""
    if all_done(task.steps):
        return None
    app = sign_in_app(task.waiting_on)
    if app is None:
        return SETUP_ASK
    ask = f"Connect {app} so I can {_purpose(task.steps)}?"
    return card_line(ask, SETUP_ASK_MAX_CHARS) or f"Connect {app} so I can {_GO_ON}?"


def _purpose(steps: list[ExpertTaskStep]) -> str:
    """The step in progress (else the first not done), for the middle of a
    sentence, when its first word is something to do; else "go on"."""
    step = next((s for s in steps if s.state == "doing"), None) or next(
        (s for s in steps if s.state != "done"), None
    )
    text = step.name.strip().rstrip(".").strip() if step else ""
    first = text.split(" ", 1)[0]
    if first.lower() in _STEP_VERBS and first[1:].islower():
        return lower_first(text)
    return _GO_ON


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
    """One approval asks its own headline. Several name what they are ("OK
    to create these 10 library folders?") when the gate's table says how
    for their tool; else they ask for the one thing they share, or the ask
    as it reads alone, counted ("OK to run “Gmail Send”, all 3?")."""
    if len(parts) == 1:
        return f"OK to {lower_first(parts[0].headline or ask)}?"
    tool = _tool_of(parts[0])
    group = group_ask(tool, len(parts))
    if group:
        return f"OK to {group}?"
    headlines = {part.headline for part in parts}
    shared = headlines.pop() if len(headlines) == 1 else None
    return f"OK to {lower_first(shared or alone_ask(tool, ask))}, all {len(parts)}?"


def _tool_of(part: ApprovalPart) -> str:
    """The tool the part's call was held for: its link's, else its card's."""
    payload = part.review.payload if part.review is not None else None
    tool = payload.get("tool") if isinstance(payload, dict) else None
    return part.tool or (tool if isinstance(tool, str) else "")


def result_lead(view: TaskView) -> str:
    """The words a finished task's result leads with, on Home's result card
    and the chat's task card alike: the Expert's conclusion in one sentence
    (``result.found``: its own, level 3's, or the sentence in its finishing
    reply that states the result, ``tasks.conclusion``), else
    ``result_ask``."""
    found = view.result.found if view.result is not None else ""
    return found or result_ask(view)


def result_ask(view: TaskView) -> str:
    """The result line a model wrote; the plain one ("Finished", and the
    files) is no ask, so the Expert says what they finished. A title that
    ends in its own mark ("?", "!", or "…" where it was cut) closes the line;
    any other gets one full stop, after the quote."""
    summary = view.result.summary if view.result is not None else ""
    if summary and summary != fallback_result(view.result):
        return summary
    title = view.title.rstrip().rstrip(".")
    stop = "" if title.endswith(("?", "!", "…")) else "."
    return f"I finished “{title}”{stop}"


def result_why(view: TaskView) -> str:
    line = result_line(view.result)
    if line:
        return line
    files = len(view.result.files) if view.result is not None else 0
    if files:
        return f"{files} file{'s' * (files != 1)} saved"
    return ""


def answered_line(answered: TaskAnswered, name: str) -> str:
    """What a task says while the Expert carries on with the person's
    answer: what was approved and who is on it ("3 approved. Nadia is on
    it."). Home's toast says the same sentence the moment the answer is
    given. With no name (the Expert's details did not load) the name's
    sentence is left out. Approvals whose results the chat has not got yet
    (nothing counted) read as a question's answer: the Expert has it."""
    if answered.question or not (answered.approved or answered.declined):
        return f"{name} has your answer." if name else "Your answer is in."
    if answered.approved:
        said, then = f"{answered.approved} approved.", "is on it."
    else:
        them = "it" if answered.declined == 1 else "them"
        said, then = "None approved.", f"is carrying on without {them}."
    return f"{said} {name} {then}" if name else said


def holds_why(kind: HomeCardKind, holds: int) -> str:
    what = "approval" if kind == "question" else "task"
    return f"Holding up {holds} {what}{'s' * (holds != 1)}"


def idea_ask(title: str, ask: str | None = None) -> str:
    """A suggested task asked by the Expert who would do it: the finished
    question stored with it when the plan was made, as written. An idea
    stored before has none: "Want me to find 20 agencies?" when its title
    starts with a known thing to do, else the title quoted ("Want me to
    start “every Monday, a digest”?")."""
    if ask and ask.strip():
        return ask.strip()
    text = title.strip().rstrip(".")
    first = text.split(" ", 1)[0]
    if first.lower() in _VERBS and first[1:].islower():
        return f"Want me to {lower_first(text)}?"
    return f"Want me to start “{text}”?"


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
