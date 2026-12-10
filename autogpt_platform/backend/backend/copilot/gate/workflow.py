"""Cards the gate opened in a chat for a workflow step's review pause.

Workflow steps no longer pause for a review, so the gate opens no new card;
the ones still waiting keep working. Answering a card answers its step's row
and resumes the run, and answering the row on the run page closes the card.
"""

import logging
from collections.abc import Iterable

from prisma.enums import ReviewStatus
from pydantic import BaseModel

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.constants import COPILOT_STEP_CARD_PREFIX, step_card_id
from backend.copilot.model import get_chat_session_metadata
from backend.data.db_accessors import review_db

from . import chat_rules
from . import review as review_store

logger = logging.getLogger(__name__)

APPROVED_IN_CHAT = "Approved in chat"
DECLINED_IN_CHAT = "Declined in chat"


class StepAnswers(BaseModel):
    # The steps whose rows took their card's answer, for the route to resume.
    answered: list[review_store.WorkflowStep] = []
    # Cards whose step could not take the answer; each stays for a retry.
    failed: list[str] = []


async def finish_step_cards(
    user_id: str, cards: Iterable[PendingHumanReviewModel]
) -> StepAnswers:
    """Answer each answered workflow card's row the way the card was answered.
    A card is consumed once its row has the answer, or already had another."""
    finished = StepAnswers()
    for card in cards:
        step = step_of(card)
        if step is None or card.status == ReviewStatus.WAITING:
            continue
        approved = card.status == ReviewStatus.APPROVED
        try:
            # No reviewed data: the step runs on the input its card showed.
            await review_db().process_all_reviews_for_execution(
                user_id=user_id,
                review_decisions={
                    step.node_exec_id: (
                        card.status,
                        None,
                        APPROVED_IN_CHAT if approved else DECLINED_IN_CHAT,
                    )
                },
            )
            finished.answered.append(step)
        except ValueError:
            # Answered differently on the run page first: that answer stands.
            logger.warning(
                f"Step {step.node_exec_id} kept its answer from the run page",
                exc_info=True,
            )
        except Exception:
            logger.warning(
                f"Step {step.node_exec_id} could not take its card's answer",
                exc_info=True,
            )
            finished.failed.append(card.node_exec_id)
            await _reopen(user_id, card.node_exec_id)
            continue
        await review_store.close(card.node_exec_id, user_id)
        if not approved and card.session_id:
            await _ask_from_now_on(user_id, card)
    return finished


async def close_step_cards(user_id: str, node_exec_ids: Iterable[str]) -> None:
    """The steps were answered on the run page, so their cards leave the chat."""
    for node_exec_id in node_exec_ids:
        await review_store.close(step_card_id(user_id, node_exec_id), user_id)


async def card_chat_for_run(user_id: str, graph_exec_id: str) -> str | None:
    """The chat holding a card for one of this run's waiting steps, if any."""
    try:
        rows = await review_db().get_pending_reviews_for_execution(
            graph_exec_id, user_id
        )
        cards = await review_db().get_reviews_by_node_exec_ids(
            [step_card_id(user_id, row.node_exec_id) for row in rows], user_id
        )
    except Exception:
        logger.warning(f"Could not read step cards of run {graph_exec_id}")
        return None
    return next(
        (
            card.session_id
            for card in cards.values()
            if card.status == ReviewStatus.WAITING and card.session_id
        ),
        None,
    )


def awaiting_whom(card_chat: str | None, session_id: str | None) -> str:
    """How a parked run's state reads to the model that asks about it."""
    if card_chat is None:
        return "is awaiting human review"
    if card_chat == session_id:
        return "is waiting for the user's approval in this chat"
    return "is waiting for the user's approval in the chat that started it"


def step_of(card: PendingHumanReviewModel) -> review_store.WorkflowStep | None:
    if not is_step_card(card):
        return None
    payload = card.payload if isinstance(card.payload, dict) else {}
    try:
        return review_store.WorkflowStep.model_validate(payload.get("workflow"))
    except Exception:
        logger.warning(f"Workflow card {card.node_exec_id} names no step")
        return None


def is_step_card(card: PendingHumanReviewModel) -> bool:
    return card.node_exec_id.startswith(COPILOT_STEP_CARD_PREFIX)


def step_rule_keys(cards: Iterable[PendingHumanReviewModel]) -> dict[str, str]:
    """The subject each workflow card can set a rule on, from the card the
    server wrote: a step has no held call to read it from."""
    keys: dict[str, str] = {}
    for card in cards:
        payload = card.payload if isinstance(card.payload, dict) else {}
        subject = payload.get("subject")
        if is_step_card(card) and isinstance(subject, dict) and subject.get("key"):
            keys[card.node_exec_id] = str(subject["key"])
    return keys


async def _reopen(user_id: str, card_id: str) -> None:
    # Back in the chat's queue, so the user can answer it again.
    try:
        await review_db().reopen_review(card_id, user_id)
    except Exception:
        logger.warning(f"Could not reopen card {card_id}", exc_info=True)


async def _ask_from_now_on(user_id: str, card: PendingHumanReviewModel) -> None:
    # As a declined direct call does: the block asks for the rest of the chat.
    key = step_rule_keys([card]).get(card.node_exec_id)
    if not key or not card.session_id:
        return
    try:
        chat = await get_chat_session_metadata(card.session_id, user_id)
        await chat_rules.set_ask(
            card.session_id, key, user_id, chat.expert_id if chat else None
        )
    except Exception:
        # The step already has its answer; a lost rule must not strand its run.
        logger.warning(
            f"Could not set an ask rule from card {card.node_exec_id}",
            exc_info=True,
        )
