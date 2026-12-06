"""Approvals and the task they belong to.

After a turn, the keeper ties each approval card the turn parked to the chat's
open task (``start.py``). This module says what that link records, so Home can
show the approvals of one kind from one park as one card, and what the answers
came to, in the words a card shows. Once the cards are tied, the chat's
awaiting-review alert, raised when they were parked, is brought in line at
once (``settle_review_alert``). Nothing here runs on the turn's own path.
"""

import logging
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from backend.copilot.gate.headline import gated_tools, headline_for
from backend.copilot.gate.review import HELD_GENERATION, GateReviewPayload
from backend.copilot.model import ChatMessage
from backend.copilot.tasks.rows import tool_calls
from backend.copilot.tasks.signals import APPROVAL_TYPE, TaskSignal
from backend.data.db_accessors import review_alerts_db, review_db
from backend.data.expert_task_models import ExpertTaskLink, ExpertTaskResult

logger = logging.getLogger(__name__)

# What a held call did, in the past form a card counts it in; the same words
# the page answers a group of approvals in (``approvalWords.ts``).
_PAST: dict[str, str] = {
    "send": "sent",
    "post": "posted",
    "publish": "published",
    "reply": "sent",
    "refund": "refunded",
    "delete": "deleted",
    "create": "created",
    "edit": "edited",
    "update": "updated",
    "schedule": "scheduled",
    "move": "moved",
    "share": "shared",
    "invite": "invited",
    "upload": "uploaded",
    "book": "booked",
    "cancel": "cancelled",
    "run": "run",
    "start": "started",
    "pause": "paused",
    "resume": "resumed",
}


class ApprovalCard(BaseModel):
    """What the keeper reads off an approval card while the card still exists."""

    review_id: str
    tool_call_id: str
    subject_key: str
    headline: str
    generation: str | None = None


class ParkContext(BaseModel):
    """Where this run's approval cards were parked."""

    turn_id: str
    turn_from: int
    """Rows from this sequence on were saved in the turn being kept."""
    review_ids: list[str] = Field(default_factory=list)
    """The review ids of the cards parked in this run's rows."""
    cards: dict[str, ApprovalCard] = Field(default_factory=dict)
    """The cards still stored, by review id."""

    def tie(self, signal: TaskSignal) -> TaskSignal:
        """*signal* with its approval link recording the subject, the headline
        and the turn the card was parked in; any other signal as it is."""
        link = signal.link
        if link is None or link.kind != "approval":
            return signal
        data: dict[str, Any] = {**link.data, "turn": self._turn_of(signal)}
        card = self.cards.get(link.ref_id)
        # A card under the same review id from another park is not this call's.
        if card is not None and card.tool_call_id == link.tool_call_id:
            data |= {"subject_key": card.subject_key, "headline": card.headline}
            if card.generation:
                data["generation"] = card.generation
        data.setdefault("subject_key", data.get("tool") or "")
        return signal.model_copy(
            update={"link": link.model_copy(update={"data": data})}
        )

    def _turn_of(self, signal: TaskSignal) -> str:
        # A row from before this turn (a run that missed it) has no turn id to
        # go by, so its card is a group of its own rather than joining one.
        if signal.sequence >= self.turn_from:
            return self.turn_id
        return f"row:{signal.sequence}"


async def park_context(
    rows: Sequence[ChatMessage], *, user_id: str, turn_id: str, turn_from: int
) -> ParkContext:
    """The park context for the approval cards in *rows*. Reads the cards
    only when there are some; a failed read leaves the links to the rows."""
    review_ids = sorted(
        {
            str(call.result.get("review_id"))
            for call in tool_calls(rows)
            if call.result is not None
            and call.result_type == APPROVAL_TYPE
            and call.result.get("review_id")
        }
    )
    context = ParkContext(turn_id=turn_id, turn_from=turn_from, review_ids=review_ids)
    if not review_ids:
        return context
    try:
        reviews = await review_db().get_reviews_by_node_exec_ids(review_ids, user_id)
    except Exception:
        logger.warning("Could not read the approval cards a turn parked")
        return context
    context.cards = {
        card.review_id: card
        for review in reviews.values()
        if (card := card_of(review.node_exec_id, review.payload)) is not None
    }
    return context


async def settle_review_alert(
    user_id: str,
    session_id: str,
    parks: ParkContext | None,
    *,
    cards_waiting: bool,
) -> None:
    """After a run, bring the chat's awaiting-review alert in line now, not
    at the alert engine's next pass: resolved when tasks that need the person
    hold every waiting card, its count refreshed otherwise, never raised
    anew. For a run that tied the cards it parked to a task, and for any run
    while a card waits: the run may have moved the card's task to need the
    person, and an alert already sent, which the engine no longer re-derives,
    would go on counting that card, so the next card parked would not look
    new and would not ring the phone. Nothing when the run parked no card and
    none waits. Never raises: a failure is only logged."""
    if not cards_waiting and (parks is None or not parks.review_ids):
        return
    try:
        await review_alerts_db().sync_chat_review_alert(user_id, session_id)
    except Exception:
        logger.warning(
            f"Could not settle the review alert of chat {session_id[:8]} after "
            "its cards joined a task",
            exc_info=True,
        )


def card_of(review_id: str, payload: Any) -> ApprovalCard | None:
    """The card's subject and headline; None for a card that is not the gate's."""
    try:
        parsed = GateReviewPayload.model_validate(payload)
    except ValidationError:
        return None
    generation = payload.get(HELD_GENERATION) if isinstance(payload, dict) else None
    return ApprovalCard(
        review_id=review_id,
        tool_call_id=parsed.tool_call_id,
        subject_key=parsed.subject.key,
        headline=parsed.headline.text,
        generation=generation if isinstance(generation, str) else None,
    )


def approval_group_key(task_id: str, link: ExpertTaskLink) -> str:
    """Approvals that share this key are one card on Home: the same task, the
    same subject (else the same tool) and the same park turn. A card parked in
    a later turn has another key, so it never joins an older group."""
    subject = _text(link.data.get("subject_key")) or _text(link.data.get("tool")) or "-"
    turn = _text(link.data.get("turn")) or f"link:{link.id}"
    return f"{task_id}|{subject}|{turn}"


def result_line(result: ExpertTaskResult | None) -> str:
    """What the answers came to, as a card says it, in the past form of what
    they did: "10 sent", "8 created, 2 not created", "9 sent, 1 failed",
    "9 sent, can't confirm 1". Empty when no approved action ran or was
    declined."""
    if result is None:
        return ""
    verb = result.verb or "sent"
    parts = [
        text
        for count, text in (
            (result.sent, f"{result.sent} {verb}"),
            (result.not_sent, f"{result.not_sent} not {verb}"),
            (result.failed, f"{result.failed} failed"),
            (result.unconfirmed, f"can't confirm {result.unconfirmed}"),
        )
        if count
    ]
    line = ", ".join(parts)
    return line[:1].upper() + line[1:]


def past_verb(tool_name: str) -> str:
    """The past form of what a held call does, from the words its card names
    it with ("created" for ``create_folder``, "sent" for ``gmail_send``);
    "done" when they name no action this knows."""
    if tool_name in gated_tools():
        words = headline_for(tool_name, {}).ask.split()
    else:
        words = tool_name.replace("-", "_").split("_")
    for word in words:
        if word.lower() in _PAST:
            return _PAST[word.lower()]
    return "done"


def _text(value: Any) -> str:
    return value if isinstance(value, str) else ""
