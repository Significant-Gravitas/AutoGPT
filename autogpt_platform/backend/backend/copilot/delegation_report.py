"""The report a delegated Expert's turn end leaves for the session that delegated it.

``delegate_to_expert`` returns while the Expert works on, and after that the
delegator hears how it went only by polling. So the end of each delegated turn
leaves one report for the delegator, which its next turn reads and its chat
shows as a report row. Nothing is started or woken: the report waits for that
turn.
"""

import logging
import uuid

from pydantic import BaseModel

from backend.copilot.background_task import BACKGROUND_TASK_KEY
from backend.copilot.expert_context import escape_prompt_xml_tags
from backend.copilot.expert_reach import still_reaches
from backend.copilot.gate import resolve_mode
from backend.copilot.gate.content import judge_content
from backend.copilot.gate.reads import judged_source, screen_mode
from backend.copilot.markers import closing_text, starts_a_turn, this_turn
from backend.copilot.model import (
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
from backend.copilot.turn_ending import has_no_answer, how_it_ended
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
    recorded = await background_task_db().background_child_result(session_id, user_id)
    session = await get_chat_session(session_id, user_id)
    # In a multiplayer chat, whoever's turn it was can have delegated.
    delegator = await get_chat_session(delegator_id, user_id, participants=True)
    if session is None or delegator is None:
        logger.info(f"No report of {session_id}: {delegator_id} is out of reach")
        return None
    # A background subtask's end already wakes its parent with a follow-up turn.
    if recorded is not None and not _was_resumed(session, delegator_id):
        return None
    if not await _may_read_this_turn(user_id, session, delegator):
        logger.info(f"No report of {session_id}: {delegator_id} may not read it")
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
        result_is_read=recorded is None,
    )


def _was_resumed(session: ChatSession, delegator_id: str) -> bool:
    """Whether a background subtask's last turn is one its parent asked for after
    the task it was started on. That task and the subtask's own wakes name no sender."""
    asked = next(filter(starts_a_turn, reversed(session.messages)), None)
    metadata = (asked.metadata if asked else None) or {}
    return (
        metadata.get("from_session_id") == delegator_id
        and BACKGROUND_TASK_KEY not in metadata
    )


async def _may_read_this_turn(
    user_id: str, session: ChatSession, delegator: ChatSession
) -> bool:
    """Whether ``get_sub_session_result`` would give the delegator this turn: it
    still reaches the chat, and the user has not gone on there by themselves."""
    if not await still_reaches(user_id, session.session_id, delegator):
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
            content=report_block(_note(name, draft, held=held)),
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
    turn = this_turn(session)
    pause = next(filter(None, map(pause_of, turn)), None)
    if reviews:
        return _Outcome(title="is waiting on your approval")
    if failed:
        return _Outcome(title="stopped on an error")
    if question is not None:
        return _Outcome(title="is waiting on your answer", words=question.text)
    if pause is not None:
        return _Outcome(title="paused", detail=pause.summary)
    if turn and has_no_answer(how_it_ended(turn[::-1])):
        return _Outcome(title="stopped before finishing")
    # This turn's only: an earlier turn's reply would be reported as this one's.
    return _Outcome(title="finished", words=closing_text(turn))


def _note(name: str, draft: "ReportDraft", *, held: bool) -> str:
    """What Otto reads; ``report_block`` wraps it."""
    outcome = draft.outcome
    headline = f"{escape_prompt_xml_tags(name)} {outcome.title}"
    if outcome.words and not held:
        headline += f": {_clip(outcome.words)}"
    elif outcome.detail:
        headline += f". {outcome.detail}"
    else:
        headline += "."
    pointer = "tool:get_sub_session_result has the full result."
    if not draft.result_is_read:
        pointer = (
            "tool:get_sub_session_result still gives its first result; ask for the "
            "rest of this one with tool:run_sub_session."
        )
    if held:
        pointer = f"The content judge held its words. {pointer}"
    return f"{headline}\n(From the chat {draft.session_id}. {pointer})"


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
    # False for a background subtask's later turn: ``get_sub_session_result`` reads
    # what was recorded when the task it was started on ended.
    result_is_read: bool


def _clip(text: str) -> str:
    text = " ".join(text.split())
    if len(text) > SUMMARY_CHARS:
        text = text[: SUMMARY_CHARS - 1].rstrip() + "…"
    return escape_prompt_xml_tags(text)


async def _held(user_id: str, delegator_id: str, words: str) -> bool:
    """Whether the content judge keeps the Expert's words from the delegator,
    as it would on the delegator's own read of them. A failure holds."""
    try:
        delegator = await get_chat_session_metadata(
            delegator_id, user_id, participants=True
        )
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
