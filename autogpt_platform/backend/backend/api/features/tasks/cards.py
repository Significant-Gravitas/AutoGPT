"""Home cards from tasks: what each task asks of the customer right now, and
the order they come in.

One card per ask. Approvals of the same kind from the same park of one task
are one card with parts, never across tasks (``approval_group_key``). Order:
cards that need the customer, the one holding up the most other waiting items
first, then the oldest; skipped ones behind the rest of those, still shown and
marked (they still need the customer); then new results, newest first; then
results already seen that finished in the last day, newest first, so a result
looked at once stays for the day. A task whose chat runs a turn asks nothing:
it works.
"""

import hashlib
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime, timedelta

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.approvals import approval_group_key
from backend.copilot.tasks.level1 import QUESTION
from backend.copilot.tasks.sign_ins import is_sign_in
from backend.data.expert_task_models import ExpertTask
from backend.data.expert_task_reads import AskingText, TaskChat

from . import card_copy
from .models import ApprovalPart, HomeCardKind, HomeTaskCard, TaskView
from .views import ViewInputs, link_text, waiting_links

S = ExpertTaskStatus
SEEN_RESULTS_KEPT = timedelta(hours=26)
"""How long after it finished a seen result is still sent: the longest
calendar day anywhere is 25 hours, and the browser keeps those that
finished on its own today."""


def compose_cards(
    open_tasks: Sequence[ExpertTask],
    finished: Sequence[ExpertTask],
    views: dict[str, TaskView],
    inputs: ViewInputs,
    now: datetime,
) -> list[HomeTaskCard]:
    """Every card, in the order Home shows them."""
    asked_in: set[str] = set()
    # A task that waits on the chat's question claims it before its neighbours.
    ordered = sorted(open_tasks, key=lambda task: task.waiting_on != QUESTION)
    needs = [
        card
        for task in ordered
        for card in _needs_cards(task, views[task.id], inputs, asked_in)
    ]
    needs = _with_holds(needs)
    results = [
        _result_card(views[task.id]) for task in finished if _shows_result(task, now)
    ]
    return _in_order(needs, results)


def is_new_result(card: HomeTaskCard) -> bool:
    """A result nobody has looked at yet: only these count as new."""
    return card.kind == "result" and not card.task.seen


def _shows_result(task: ExpertTask, now: datetime) -> bool:
    """A result shows until it is seen, and once seen for the day it
    finished in. A task closed with nothing to show (seen the moment it
    finished) never shows."""
    if task.seen_at is None:
        return True
    if task.finished_at is None or task.seen_at == task.finished_at:
        return False
    return task.finished_at >= now - SEEN_RESULTS_KEPT


def _needs_cards(
    task: ExpertTask, view: TaskView, inputs: ViewInputs, asked_in: set[str]
) -> list[HomeTaskCard]:
    if view.live_status == S.STUCK:
        return [_card("stuck", view, card_copy.stuck_ask(task), _waiting_since(task))]
    if view.live_status != S.NEEDS_YOU:
        return []
    cards = _approval_cards(task, view, inputs)
    chat = inputs.chats.get(task.session_id)
    question = card_copy.question_headline(chat) if chat is not None else None
    claims = task.waiting_on == QUESTION or not cards
    if chat is not None and question and claims and task.session_id not in asked_in:
        asked_in.add(task.session_id)
        cards.append(_question_card(task, view, chat, question, inputs.asking_texts))
    elif not cards and is_sign_in(task.waiting_on):
        # None beside a full set of ticked steps: the work finished without it.
        if ask := card_copy.setup_ask(task):
            cards.append(_card("setup", view, ask, _waiting_since(task)))
    elif not cards and (pause := card_copy.pause_ask(task.waiting_on)):
        since = _waiting_since(task)
        cards.append(_card("question", view, pause, since, why_now=card_copy.PAUSE_WHY))
    elif not cards:
        ask = card_copy.waiting_ask(task.waiting_on)
        cards.append(_card("question", view, ask, _waiting_since(task)))
    return cards


def _question_card(
    task: ExpertTask,
    view: TaskView,
    chat: TaskChat,
    question: str,
    asking_texts: dict[str, AskingText] | None,
) -> HomeTaskCard:
    """The chat's own question (the first, when it asked several), with the
    choices it offered and what the Expert wrote when it asked: a pick
    decides on that, so a card that cannot show all of it (too long, more
    than was read, or not read) offers no choices."""
    card = _card(
        "question",
        view,
        question,
        chat.question_asked_at or _waiting_since(task),
    )
    written = (asking_texts or {}).get(task.session_id)
    if asking_texts is None or not card_copy.picks_on_home(written):
        return card
    return card.model_copy(
        update={
            "options": chat.question_options,
            "allow_multiple": chat.question_allow_multiple,
            "context": written.text if written and chat.question_options else None,
        }
    )


def _approval_cards(
    task: ExpertTask, view: TaskView, inputs: ViewInputs
) -> list[HomeTaskCard]:
    groups: defaultdict[str, list[ApprovalPart]] = defaultdict(list)
    asks: dict[str, str] = {}
    for link in waiting_links(inputs.links.get(task.id, []), inputs.reviews):
        review = inputs.reviews[link.ref_id]
        key = approval_group_key(task.id, link)
        headline = card_copy.review_headline(review)
        asks.setdefault(key, headline.ask)
        groups[key].append(
            ApprovalPart(
                review_id=link.ref_id,
                tool_call_id=link.tool_call_id,
                tool=link_text(link, "tool"),
                headline=link_text(link, "headline") or headline.text,
                review=card_copy.without_held_bytes(review),
                created_at=review.created_at,
            )
        )
    return [
        _card(
            "approvals",
            view,
            card_copy.approvals_ask(asks[key], parts),
            min(part.created_at for part in parts),
            card_id=f"approvals-{task.id}-{_digest(key)}",
            approvals=parts,
        )
        for key, parts in groups.items()
    ]


def _result_card(view: TaskView) -> HomeTaskCard:
    return _card(
        "result",
        view,
        view.result_lead or card_copy.result_lead(view),
        view.finished_at or view.updated_at,
        why_now=card_copy.result_why(view),
    )


def _card(
    kind: HomeCardKind,
    view: TaskView,
    ask: str,
    created_at: datetime,
    *,
    card_id: str | None = None,
    approvals: list[ApprovalPart] | None = None,
    why_now: str | None = None,
) -> HomeTaskCard:
    return HomeTaskCard(
        id=card_id or f"{kind}-{view.id}",
        kind=kind,
        task=view,
        expert=view.expert,
        ask=ask,
        why_now=card_copy.WHY_NOW.get(kind, "") if why_now is None else why_now,
        created_at=created_at,
        skipped=view.skipped,
        approvals=approvals or [],
    )


def _with_holds(cards: list[HomeTaskCard]) -> list[HomeTaskCard]:
    """A question holds up the approvals waiting behind it in its chat; a
    sign-in holds up the Expert's other tasks waiting on one."""
    parts: defaultdict[str, int] = defaultdict(int)
    setups: defaultdict[str, int] = defaultdict(int)
    for card in cards:
        parts[card.task.session_id] += len(card.approvals)
        setups[_owner(card)] += card.kind == "setup"
    held = []
    for card in cards:
        holds = 0
        if card.kind == "question":
            holds = parts[card.task.session_id]
        elif card.kind == "setup":
            holds = setups[_owner(card)] - 1
        why = card_copy.holds_why(card.kind, holds) if holds else card.why_now
        held.append(card.model_copy(update={"holds": holds, "why_now": why}))
    return held


def _in_order(
    needs: list[HomeTaskCard], results: list[HomeTaskCard]
) -> list[HomeTaskCard]:
    ranked = sorted(needs, key=lambda card: (-card.holds, card.created_at))
    newest = sorted(results, key=lambda card: card.created_at, reverse=True)
    # Only an open task can be skipped, so a result never is.
    return [
        *(card for card in ranked if not card.skipped),
        *(card for card in ranked if card.skipped),
        *(card for card in newest if is_new_result(card)),
        *(card for card in newest if not is_new_result(card)),
    ]


def _waiting_since(task: ExpertTask) -> datetime:
    """When the task last moved: its last turn. A skip or a "seen" changes the
    record but not this, so they never reorder Home by themselves."""
    return task.last_turn_at or task.created_at


def _owner(card: HomeTaskCard) -> str:
    return card.expert.id if card.expert else ""


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:12]
