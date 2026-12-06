"""What a ``needs_you`` entry of level 1 names, and whether it asks something
new (pure).

An entry names the item it waits on, which Otto's task email tells once: a
question by its own item, a sign-in, a pause or a result to check by its
words and the person's last own message before it (``expert_task_asks``).
An entry made while the task already waited says whether it asks something
new (``new_ask``): one of two cards answered changes the words but asks
nothing, so no wait starts.
"""

from collections.abc import Callable

from backend.copilot.tasks.facts import TaskFacts
from backend.copilot.tasks.words import approvals_line, count_in, unconfirmed_line
from backend.data.expert_task_asks import wait_item
from backend.data.expert_task_models import APPROVAL_ASK, QUESTION_ASK, WORDS_ASKS

UNCONFIRMED_ASK = "unconfirmed"
# The asks whose words count what waits, so fewer of them is no new ask.
_COUNTED: dict[str, Callable[[int], str]] = {
    APPROVAL_ASK: approvals_line,
    UNCONFIRMED_ASK: unconfirmed_line,
}


def asked_item(facts: TaskFacts, reason: str, waiting_on: str | None) -> str | None:
    """The item a question or an ask in words is; None for any other ask,
    or when what the chat asks could not be read."""
    if facts.asks is None:
        return None
    if reason == QUESTION_ASK:
        return facts.asks.question
    if reason in WORDS_ASKS:
        return wait_item(waiting_on, facts.asks.wrote_at)
    return None


def new_ask(facts: TaskFacts, reason: str, waiting_on: str | None) -> bool:
    """Whether the task, already waiting, asks something new: another kind
    of ask, a new item, or more cards or results to check. Fewer of the
    same is an answer, not an ask, unless the person wrote since it was
    asked: what waits then was asked again, however many."""
    write = _COUNTED.get(reason)
    if write is None or _checks_again(facts, reason):
        return True
    before = count_in(facts.waiting_on, write)
    now = count_in(waiting_on, write)
    return before is None or now is None or now > before


def _checks_again(facts: TaskFacts, reason: str) -> bool:
    """Whether the results to check came back after the person wrote:
    writing clears every one (``outcomes.result_after``), so any left are
    new. Seen in this run's rows, which holds when the latest entry named
    no item; or, when the run they wrote in could not read the item, in
    that item: the words before with an earlier message. New words alone
    make a new item but ask nothing."""
    if reason != UNCONFIRMED_ASK:
        return False
    if facts.rows.customer_wrote_at is not None:
        return True
    asks = facts.asks
    if asks is None or asks.logged is None:
        return False
    return asks.logged != wait_item(facts.waiting_on, asks.wrote_at)
