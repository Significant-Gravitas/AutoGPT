"""What each chat's open ask asked, question by question, for Home's question
card: the newest asking tool row of each chat (an Expert's opening question
card, or ``ask_question``), read as the questions it holds, in order. One
query, whatever the number of chats, and only ever the named user's rows
(and, for Home, the workspace's in view)."""

from collections.abc import Sequence

from pydantic import BaseModel, ValidationError

from backend.copilot.tools.models import (
    ClarificationNeededResponse,
    ExpertOnboardingResponse,
    ResponseType,
)
from backend.data.db import query_raw_with_schema
from backend.data.expert_task_scope import TaskScope, scope_params, scope_sql

# Each chat's newest asking row: a backward scan of the chat's range of the
# (sessionId, sequence) index, one row. $1 chats, $2 user, $3 to $5 the
# workspace (``scope_sql``).
_ASKING_ROWS = f"""
SELECT s.id AS session_id, q.content
FROM {{schema_prefix}}"ChatSession" s
CROSS JOIN LATERAL (
  SELECT r.content
  FROM {{schema_prefix}}"ChatMessage" r
  WHERE r."sessionId" = s.id AND r.role = 'tool'
    AND (r.content LIKE '%"expert_onboarding"%'
      OR r.content LIKE '%"agent_builder_clarification_needed"%')
  ORDER BY r.sequence DESC
  LIMIT 1
) q
WHERE s.id = ANY($1::text[]) AND s."userId" = $2 AND {scope_sql("s", 3)}"""


class _AskingRow(BaseModel):
    session_id: str
    content: str | None = None


async def get_asked_questions(
    user_id: str, session_ids: Sequence[str], scope: TaskScope | None = None
) -> dict[str, list[str]]:
    """The questions each of the user's chats among *session_ids* last asked,
    as asked and in order, keyed by session id. Chats that asked nothing,
    whose newest asking row does not parse, that are not the user's, or that
    are outside *scope* when it is given, are absent."""
    if not session_ids:
        return {}
    rows = await query_raw_with_schema(
        _ASKING_ROWS,
        sorted(set(session_ids)),
        user_id,
        *scope_params(scope),
        model=_AskingRow,
    )
    asked = {row.session_id: _questions_in(row.content or "") for row in rows}
    return {session_id: found for session_id, found in asked.items() if found}


def _questions_in(content: str) -> list[str]:
    """The questions a stored asking row holds, in order; none when it is
    neither an opening question card nor ``ask_question``'s, or does not
    parse."""
    try:
        card = ExpertOnboardingResponse.model_validate_json(content)
    except ValidationError:
        card = None
    if card is not None and card.type == ResponseType.EXPERT_ONBOARDING:
        return [step.question for step in card.steps if step.question.strip()]
    try:
        asked = ClarificationNeededResponse.model_validate_json(content)
    except ValidationError:
        return []
    if asked.type != ResponseType.AGENT_BUILDER_CLARIFICATION_NEEDED:
        return []
    return [item.question for item in asked.questions if item.question.strip()]
