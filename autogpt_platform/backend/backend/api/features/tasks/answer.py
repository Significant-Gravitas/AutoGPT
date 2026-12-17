"""A question answered on Home by picking one of its options.

The pick goes to the task's chat as the person's message, in the same words
the chat's own question card sends (``buildAnswersMessage`` in the frontend's
``QuestionDock/helpers.ts``, which ``experts/onboarding.py`` also reads), and
the same way the chat API admits a message (``send_to_chat``). Only one
question with choices, one pick, can be answered here, and only when its
card shows all the Expert wrote when it asked; anything else is answered in
the chat. A question the chat answered or asked again since the
card was read takes no answer from Home: it was answered elsewhere. A
question answered from Home is closed once the answer is sent. Its row is
marked (``signals.HOME_ANSWER_KEY``), so the keeper counts the answer as
given on Home, once, and not as one written in the chat.
"""

import uuid
from datetime import datetime

from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException

from backend.copilot import db as chat_db
from backend.copilot.tasks.signals import HOME_ANSWER_KEY
from backend.data import expert_task_reads
from backend.data.expert_task_models import ExpertTask

from . import card_copy
from .actions import own_task
from .chat_send import send_to_chat

ANSWERED = "This question was already answered."
IN_THE_CHAT = "This question is answered in the chat."
# The answer's message id is derived from the question and the pick, so a
# double click is one message.
_MESSAGE_IDS = uuid.UUID("0b6f4a52-3c9e-4d3b-9a7e-2f1c8d5e6a14")


async def answer_question(
    user_id: str,
    task_id: str,
    *,
    option: str,
    asked_at: datetime,
    ctx: RequestContext,
) -> ExpertTask:
    """Send *option* as the answer to the question the task's chat asked at
    *asked_at*. Raises 404 for a task that is not the user's, 409 when the
    question moved on or one pick cannot answer it, 422 for a pick it did
    not offer, and what ``send_to_chat`` raises when the chat cannot take it."""
    task = await own_task(user_id, task_id)
    chats = await expert_task_reads.get_task_chats(user_id, [task.session_id])
    chat = chats.get(task.session_id)
    if (
        chat is None
        or chat.archived
        or chat.question is None
        or chat.question_asked_at is None
        or _to_ms(chat.question_asked_at) != _to_ms(asked_at)
    ):
        raise HTTPException(status_code=409, detail=ANSWERED)
    if not chat.question_options or chat.question_allow_multiple:
        raise HTTPException(status_code=409, detail=IN_THE_CHAT)
    written = await expert_task_reads.get_asking_texts(user_id, [task.session_id])
    if not card_copy.picks_on_home(written.get(task.session_id)):
        raise HTTPException(status_code=409, detail=IN_THE_CHAT)
    if option not in chat.question_options:
        raise HTTPException(status_code=422, detail="That is not one of the choices.")
    await send_to_chat(
        user_id=user_id,
        session_id=task.session_id,
        message=answer_message(chat.question, option),
        message_id=str(
            uuid.uuid5(
                _MESSAGE_IDS,
                f"{task.session_id}:{chat.question_asked_at.isoformat()}:{option}",
            )
        ),
        ctx=ctx,
        metadata={HOME_ANSWER_KEY: True},
    )
    # The answer may wait a while for its turn (the turn queue, or a turn
    # running in the chat), and only the turn clears the question: closed
    # now, Home stops offering it and a second pick is turned away.
    await chat_db.clear_answered_pending_question(
        task.session_id, user_id, chat.question_asked_at
    )
    return task


def answer_message(question: str, option: str) -> str:
    """The answer as the chat's question card sends it."""
    return f"**Here are my answers:**\n\n> {question}\n\n{option}\n\nPlease proceed."


def _to_ms(moment: datetime) -> datetime:
    """*moment* to the millisecond: a browser holds a time no finer, and the
    question's time comes back from it."""
    return moment.replace(microsecond=moment.microsecond // 1000 * 1000)
