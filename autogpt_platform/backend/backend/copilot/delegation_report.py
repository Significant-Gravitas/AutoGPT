"""The report a delegated Expert's turn end leaves for the session that delegated it.

``delegate_to_expert`` returns while the Expert works on, and after that the
delegator hears how it went only by polling. So the end of each delegated turn
leaves one report for the delegator, which its next turn reads and its chat
shows as a report row. Nothing is started or woken: the report waits for that
turn.
"""

import logging
import uuid
from itertools import takewhile

from pydantic import BaseModel

from backend.copilot.constants import COPILOT_SYSTEM_PREFIX, STREAM_INCOMPLETE_MARKER
from backend.copilot.continuation import KICKOFF_NOTES
from backend.copilot.expert_context import escape_prompt_xml_tags
from backend.copilot.expert_reach import reaches_chat
from backend.copilot.gate import resolve_mode
from backend.copilot.gate.content import judge_content
from backend.copilot.gate.reads import judged_source, screen_mode
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    get_chat_session,
    get_chat_session_metadata,
)
from backend.copilot.pending_messages import (
    REPORT_TTL_SECONDS,
    PendingMessage,
    PendingReport,
    push_pending_report,
    report_block,
)
from backend.copilot.tools.delegated_turn import delegated_turn
from backend.copilot.turn_pause import pause_of
from backend.data.db_accessors import background_task_db, experts_db, review_db
from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

SUMMARY_CHARS = 300
_CLAIM_PREFIX = "copilot:delegation-report:"
# The read that hands Otto the same words, so the note is judged as it would be.
_JUDGED_AS = "get_sub_session_result"


async def draft_report(
    user_id: str, session_id: str, turn_id: str, *, failed: bool
) -> "ReportDraft | None":
    """Read what the turn that just ended has to report to *session_id*'s
    delegator, before its end is published: a turn it lets start adds rows."""
    try:
        return await _draft(user_id, session_id, turn_id, failed=failed)
    except Exception:
        logger.warning(
            f"Could not read turn {turn_id} of session {session_id} for its "
            "delegator",
            exc_info=True,
        )
        return None


async def send_report(user_id: str, draft: "ReportDraft") -> None:
    """Judge the draft's words and leave the report; the judge can take seconds."""
    try:
        await _send(user_id, draft)
    except Exception:
        logger.warning(
            f"Could not report session {draft.session_id} to {draft.delegator_id}",
            exc_info=True,
        )


async def _draft(
    user_id: str, session_id: str, turn_id: str, *, failed: bool
) -> "ReportDraft | None":
    # Most turns end in a session nobody delegated, decided without the history.
    info = await get_chat_session_metadata(session_id, user_id)
    if info is None:
        return None
    delegator_id = info.metadata.delegated_by_session_id
    # A handoff gives the thread to the Expert; nobody is waiting for a report.
    if delegator_id is None or info.metadata.handed_off_from_expert_id:
        return None
    # A background subtask's end already wakes its parent with a follow-up turn.
    if (
        await background_task_db().background_child_result(session_id, user_id)
        is not None
    ):
        return None
    session = await get_chat_session(session_id, user_id)
    delegator = await get_chat_session(delegator_id, user_id)
    if session is None or delegator is None:
        return None
    if not await _may_read_this_turn(user_id, session, delegator):
        return None
    note_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{session_id}:{turn_id}"))
    if not await _claim(note_id):
        return None
    return ReportDraft(
        delegator_id=delegator_id,
        note_id=note_id,
        session_id=session_id,
        # A subtask carries the Expert that ran it, which is not its sender.
        expert_id=(
            None
            if session.expert_id == info.metadata.delegated_by_expert_id
            else session.expert_id
        ),
        outcome=await _outcome(user_id, session, failed=failed),
    )


async def _may_read_this_turn(
    user_id: str, session: ChatSession, delegator: ChatSession
) -> bool:
    """Whether ``get_sub_session_result`` would give the delegator this turn: it
    still reaches the chat, and the user has not gone on there by themselves."""
    if not await reaches_chat(user_id, session, delegator):
        return False
    return (
        session.expert_id == delegator.expert_id
        or delegated_turn(session, delegator.session_id) is None
    )


async def _send(user_id: str, draft: "ReportDraft") -> None:
    name = await _sender_name(user_id, draft.expert_id)
    outcome = draft.outcome
    held = bool(outcome.words) and await _held(
        user_id, draft.delegator_id, outcome.words
    )
    await push_pending_report(
        draft.delegator_id,
        PendingMessage(
            id=draft.note_id,
            content=report_block(_note(name, draft.session_id, outcome, held=held)),
            report=PendingReport(
                from_session_id=draft.session_id,
                from_name=name,
                title=f"{name} {outcome.title}",
                held=held,
            ),
        ),
    )


async def _outcome(user_id: str, session: ChatSession, *, failed: bool) -> "_Outcome":
    reviews = await review_db().get_pending_reviews_for_chat_session(
        session.session_id, user_id
    )
    question = session.metadata.pending_question
    this_turn = _this_turn(session)
    pause = next(filter(None, map(pause_of, this_turn)), None)
    if reviews:
        return _Outcome(title="is waiting on your approval")
    if failed:
        return _Outcome(title="stopped on an error")
    if question is not None:
        return _Outcome(title="is waiting on your answer", words=question.text)
    if pause is not None:
        return _Outcome(title="paused", detail=pause.summary)
    closing = _closing_text(this_turn)
    if closing == STREAM_INCOMPLETE_MARKER:
        return _Outcome(title="stopped before finishing")
    return _Outcome(title="finished", words=closing)


def _note(name: str, session_id: str, outcome: "_Outcome", *, held: bool) -> str:
    """What Otto reads; ``report_block`` wraps it."""
    headline = f"{escape_prompt_xml_tags(name)} {outcome.title}"
    if outcome.words and not held:
        headline += f": {_clip(outcome.words)}"
    elif outcome.detail:
        headline += f". {outcome.detail}"
    else:
        headline += "."
    pointer = "tool:get_sub_session_result has the full result."
    if held:
        pointer = f"The content judge held its words. {pointer}"
    return f"{headline}\n(From the chat {session_id}. {pointer})"


class _Outcome(BaseModel):
    # Follows the sender's name: "finished", "is waiting on your answer".
    title: str
    # The Expert's own words the note carries, which the judge reads first.
    words: str = ""
    # Our text after the title, never judged.
    detail: str = ""


class ReportDraft(BaseModel):
    delegator_id: str
    note_id: str
    session_id: str
    expert_id: str | None
    outcome: _Outcome


def _this_turn(session: ChatSession) -> list[ChatMessage]:
    """The rows after the message that started the turn, newest first."""
    return list(takewhile(lambda m: not _starts_a_turn(m), reversed(session.messages)))


def _starts_a_turn(message: ChatMessage) -> bool:
    # "Keep going" and the resume at a budget reset run as a turn whose
    # message is a note rather than the user's; a report starts none.
    return message.is_typed_by_user() or (
        message.role == "assistant" and message.content in KICKOFF_NOTES
    )


def _closing_text(this_turn: list[ChatMessage]) -> str:
    # This turn's only: an earlier turn's reply would be reported as this one's.
    # Of our own marker rows, only the one for a turn that never finished counts.
    return next(
        (
            m.content
            for m in this_turn
            if m.role == "assistant"
            and m.content
            and m.content.strip()
            and (
                not m.content.startswith(COPILOT_SYSTEM_PREFIX)
                or m.content == STREAM_INCOMPLETE_MARKER
            )
        ),
        "",
    )


def _clip(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > SUMMARY_CHARS:
        text = text[: SUMMARY_CHARS - 1].rstrip() + "…"
    return escape_prompt_xml_tags(text)


async def _held(user_id: str, delegator_id: str, words: str) -> bool:
    """Whether the content judge keeps the Expert's words from the delegator,
    as it would on the delegator's own read of them. A failure holds."""
    try:
        delegator = await get_chat_session_metadata(delegator_id, user_id)
        if delegator is None or resolve_mode(delegator) == "unsupervised":
            return False
        if await screen_mode(user_id, delegator) != "enforce":
            return False
        verdict = await judge_content(source=judged_source(_JUDGED_AS, {}), text=words)
    except Exception:
        logger.warning(f"Could not judge a report for {delegator_id}", exc_info=True)
        return True
    return verdict.held


async def _sender_name(user_id: str, expert_id: str | None) -> str:
    # A sub-session with no Expert is a subtask, as the chat calls it.
    if expert_id is None:
        return "Subtask"
    expert = await experts_db().get_expert(user_id, expert_id, include_workflows=False)
    return expert.name if expert else "Your expert"


async def _claim(note_id: str) -> bool:
    redis = await get_redis_async()
    return bool(
        await redis.set(
            f"{_CLAIM_PREFIX}{note_id}", "1", nx=True, ex=REPORT_TTL_SECONDS
        )
    )
