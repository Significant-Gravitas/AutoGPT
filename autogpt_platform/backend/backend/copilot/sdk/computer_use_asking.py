"""How a chat asks its user about computer use.

Computer use runs on the user's word, and never depends on which system puts
the question to them. :func:`how_chat_asks` is the one answer the start of a
turn, a call and a dry run all read:

- ``approval_system``: the approval gate is active for the chat. It asks on
  its card, and a call runs on its verdict (``computer_use_approval``,
  ``gate.mcp_seam.approved_for``).
- ``review``: the gate is not. The call asks on a review card, the kind a
  chat already gets from ``run_capability`` for an irreversible block or a
  connected tool's write. The card names what the gate's card would name,
  from the same subject.
- ``cannot``: no signed-in user, or no chat to put a card in.

On a review card:

- The row holds what was shown and what an approval runs
  (:class:`ComputerUseReview`), and is not editable.
- Its node id carries the subject's key, so the review system's own record
  of "approve future" for a chat and a node id is "for the rest of this
  chat" for exactly that subject: that computer, that kind of call.
- While a card for a subject waits, another call on it opens no second one.
- ``resume_capability`` runs an approved call, once (:class:`Approval`),
  and only while the call is still the subject its id names: another
  computer, or a call that has come to reach the disk, does not run on that
  yes.
"""

import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from backend.copilot import gate
from backend.copilot.constants import (
    COMPUTER_USE_NODE_PREFIX,
    COPILOT_NODE_EXEC_ID_SEPARATOR,
    parse_node_id_from_exec_id,
)
from backend.copilot.context import get_execution_context
from backend.copilot.gate.headline import Headline
from backend.copilot.gate.mcp_seam import approved_for
from backend.copilot.gate.subject import Subject
from backend.copilot.model import ChatSession
from backend.copilot.sdk.computer_use_approval import ActsOn, Kind
from backend.copilot.sdk.computer_use_results import err, ours
from backend.copilot.tools.models import ReviewRequiredResponse
from backend.copilot.tools.review_card import review_card_location
from backend.data.db_accessors import review_db
from backend.util.json import same_json

Asks = Literal["approval_system", "review", "cannot"]

# Whether "Allow for the rest of this chat" is on when a review card opens,
# for each kind of subject. Each is the product owner's to set.
#
# Seeing the screen and working the mouse and keyboard: the dialog this card
# replaces asked once per chat.
REMEMBER_SCREEN_CONTROL = True
# The clipboard may hold something the user copied for another purpose.
REMEMBER_CLIPBOARD = False
# A call that reaches the disk: a script, a file written, a link opened.
REMEMBER_DISK_CALL = False
_REMEMBER: dict[Kind, bool] = {
    "use": REMEMBER_SCREEN_CONTROL,
    "clipboard": REMEMBER_CLIPBOARD,
    "disk": REMEMBER_DISK_CALL,
}


async def how_chat_asks(user_id: str | None, session: ChatSession | None) -> Asks:
    """How a call in this chat asks its user to approve computer use.

    A review card is opened wherever the gate is not active, as the other
    reviews of a chat are: it waits in the chat and under Needs you on Home,
    on a platform that posts no cards and in a thread nobody is watching too
    (``review_card_location`` tells the model which). So what is left of
    "cannot ask" is a call with no user or no chat."""
    if not user_id or session is None:
        return "cannot"
    if await gate.gate_active(user_id, session):
        return "approval_system"
    return "review"


async def how_this_chat_asks() -> Asks:
    """:func:`how_chat_asks` for the turn a tool is running in."""
    return await how_chat_asks(*get_execution_context())


def not_what_was_approved(called: str) -> str:
    """What a call nothing approved as it stands is answered with, in a chat
    that can ask: the word given was for what the call was when it was
    checked or shown, and it is something else now (the tool list reads
    differently, or the chat works on another computer). *called* is the
    tool the model named."""
    return (
        f"`{called}` did not run: the call no longer matches what was "
        "approved, so nothing approved it as it stands. Nothing ran. Make the "
        "call again."
    )


class ComputerUseReview(BaseModel):
    """A review row's payload: what its card shows, and what its approval
    runs. The heading, the computer's name and the reason are the subject's
    own, as the approval system's card has them."""

    model_config = ConfigDict(frozen=True)

    headline: Headline
    reason: str
    cannot_be_undone: bool
    # The call as the card shows it: the driver's tool and its arguments, or
    # the dry run and what it was given.
    tool: str
    arguments: dict[str, Any]
    # Whether "Allow for the rest of this chat" is on when the card opens.
    remember: bool
    # The computer's name as shown, "" for one that gave none.
    computer: str = ""
    # The MCP tool an approval runs, and how long its call may take.
    replays: str
    timeout_seconds: int | None = None

    @classmethod
    def of(
        cls,
        acts: ActsOn,
        *,
        computer: str,
        replays: str,
        tool: str,
        arguments: dict[str, Any],
        timeout_seconds: int | None = None,
    ) -> "ComputerUseReview":
        subject = acts.subject
        assert subject.preview is not None
        return cls(
            headline=Headline(ask=subject.preview.ask, object=subject.preview.object),
            reason=subject.reason,
            cannot_be_undone=subject.irreversible,
            tool=tool,
            arguments=arguments,
            remember=_REMEMBER[acts.kind],
            computer=computer,
            replays=replays,
            timeout_seconds=timeout_seconds,
        )

    def call(self) -> dict[str, Any]:
        """The arguments of the MCP tool an approval runs: the call as it was
        made. A dry run's are what the card shows; a computer-use call names
        the driver's tool and its arguments."""
        if self.tool == self.replays:
            return self.arguments
        timeout = (
            {"timeout_seconds": self.timeout_seconds} if self.timeout_seconds else {}
        )
        return {"tool": self.tool, "arguments": self.arguments, **timeout}

    def is_the_call_of(self, other: object) -> bool:
        """Whether the payload *other* holds the same call as this one."""
        held = other if isinstance(other, dict) else {}
        return all(
            same_json(held.get(field), getattr(self, field))
            for field in ("replays", "tool", "arguments", "timeout_seconds")
        )


def review_node_id(subject_key: str) -> str:
    """The node a review of *subject_key* belongs to. The review system keys
    "approve future" to a chat and this id, and nothing else."""
    return f"{COMPUTER_USE_NODE_PREFIX}{subject_key}"


def _new_review_id(node_id: str) -> str:
    return f"{node_id}{COPILOT_NODE_EXEC_ID_SEPARATOR}{uuid.uuid4().hex[:8]}"


async def ask_on_a_review(
    called: str, review: ComputerUseReview, acts: ActsOn
) -> dict[str, Any] | None:
    """Put the call to the user on a review card. None when they already
    allowed its subject for the rest of this chat, so the call runs now; else
    the result the call is answered with while their answer is awaited.

    *called* is the tool the model named; *acts* is what the call acts on."""
    subject = acts.subject
    user_id, session = get_execution_context()
    assert user_id and session is not None, "a chat that asks on a review has both"
    node_id = review_node_id(subject.key)
    reviews = review_db()
    if await reviews.check_approval(
        node_exec_id=_new_review_id(node_id),
        node_id=node_id,
        user_id=user_id,
        chat_session_id=session.session_id,
    ):
        return None
    where = review_card_location(session.metadata)
    waiting = [
        row
        for row in await reviews.get_pending_reviews_for_chat_session(
            session.session_id, user_id
        )
        if row.node_id == node_id
    ]
    same = next((row for row in waiting if review.is_the_call_of(row.payload)), None)
    if waiting and same is None:
        # One card for a subject at a time: answered with "for the rest of
        # this chat", it covers this call too.
        asked = waiting[0].node_exec_id
        return err(
            "APPROVAL_PENDING",
            f"`{called}` did not run: the user is already being asked about "
            f"this kind of call in this chat (review_id='{asked}'), and this "
            "call opens no second card. Make no more of these calls until "
            f"they answer. Then call resume_capability(review_id='{asked}') "
            "for the call they were asked about, and make this call again if "
            f"it is still needed. {where}",
            {"review_id": asked},
        )
    review_id = same.node_exec_id if same else _new_review_id(node_id)
    if same is None:
        await reviews.get_or_create_human_review(
            user_id=user_id,
            node_exec_id=review_id,
            chat_session_id=session.session_id,
            input_data=review.model_dump(),
            message=review.headline.text,
            editable=False,
            organization_id=session.organization_id,
            team_id=session.team_id,
        )
    return ours(
        ReviewRequiredResponse(
            message=(
                f"`{called}` needs the user's approval and has not run. "
                f"{subject.reason} Tell the user; after they approve, call "
                f"resume_capability(review_id='{review_id}'). {where}"
            ),
            session_id=session.session_id,
            block_id=review.replays,
            # The chat's row for the call reads "Review <this>", or "Review
            # this action" without one. A disk call is named by a sentence
            # (its card's heading), which does not read after "Review".
            block_name="" if acts.reaches_disk else subject.name,
            review_id=review_id,
            input_data={"tool": review.tool, "arguments": review.arguments},
        ).model_dump_json(exclude_none=True)
    )


async def answer_unless_allowed(
    called: str,
    asks: Asks,
    acts: ActsOn,
    approval: "Approval | None",
    review: ComputerUseReview,
    *,
    details: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """What a call is answered with in place of running, or None when the
    user's word lets it run now. *asks* is how this chat asks; *approval* is
    the yes on a review card that ``resume_capability`` is running; *review*
    is what a review card would hold for the call."""
    refused = err("APPROVAL_REQUIRED", not_what_was_approved(called), details)
    if approval is not None:
        if asks == "review" and approval.covers(acts.subject):
            return None
        # The yes was for another computer or another kind of call, or the
        # chat asks through the approval system now: it runs nothing, here or
        # later.
        await approval.spend()
        return refused
    if asks == "approval_system":
        # A verdict the gate reached on this subject, or the user's approval
        # of the exact call on the gate's card.
        return None if approved_for(acts.subject.key) else refused
    return await ask_on_a_review(called, review, acts)


class Approval(BaseModel):
    """The user's yes on one review card, being run by ``resume_capability``."""

    model_config = ConfigDict(frozen=True)

    review_id: str
    user_id: str

    def covers(self, subject: Subject) -> bool:
        """Whether the call is still the subject its card asked about. The
        id's node names that subject, and nothing can rewrite an id."""
        return parse_node_id_from_exec_id(self.review_id) == review_node_id(subject.key)

    async def claim(self) -> bool:
        """Take the approval for one run, just before the call is sent: of
        several resumes of one card, one gets it."""
        return await review_db().claim_approved_review(self.review_id, self.user_id)

    async def spend(self) -> None:
        """Use the approval up: its call was sent to the computer, whatever
        came back, or it can no longer be the call that was approved."""
        await review_db().delete_review_by_node_exec_id(self.review_id, self.user_id)


def already_run(called: str) -> dict[str, Any]:
    """What a resume that lost the claim is answered with."""
    return err(
        "APPROVAL_SPENT",
        f"`{called}` did not run again: this approval was already used by an "
        "earlier resume_capability call. One approval runs one call.",
    )
